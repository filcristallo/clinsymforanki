"""
TDD regression suite for Batch 1 Part 2 (ALTO) audit findings:
- AUD-009: card extraction memoization, skip duplicate sibling HTML parsing, cached QBankSession.get_pool_stats(), massive Browser selection cap
- AUD-010: shared thread-safe Gemini model/thinking caches, Flash-Lite fast vision default, *-latest thinking support, 404 fallback
- AUD-011: strict Gemini embedding model (no silent text-embedding-004 mix), strict dimensionality check, exponential backoff/jitter + Retry-After
- AUD-013: Open-Access Media single download (reuse Vision bytes), 429/503 Retry-After cooldown, no negative cache on transient errors, strict Vision fallback
- AUD-017: Qt focus QSS specificity/contrast & accessible names/buddies in Settings/Sources/History dialogs
- AUD-019: Sidebar context menu excludes suspended cards before cap, stratified sampling, and truncation warning
- AUD-021: Python 3.8 compatibility (zero .removeprefix() / .removesuffix() / .is_relative_to() calls)
- AUD-022: redacted rotating file logger, corrupt settings.json backup (.corrupt.bak), and critical exception logging
- AUD-023: security & structural test coverage for HttpSession.request(), _is_safe_external_url, _on_bridge_cmd, _ServiceRegistry, scripts/build_addon.py
"""

from __future__ import annotations

import atexit as _atexit
import gzip
import importlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _BATCH1_P2_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_BATCH1_P2_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _BATCH1_P2_TMP_DIR.name

from clinsym_for_anki.core import card_extractor, http_client, llm_client, open_access_media, rag_engine, storage
from clinsym_for_anki.core.card_extractor import ExtractedCard, build_question_seeds, extract_cards_from_anki_collection
from clinsym_for_anki.core.http_client import HttpConnectionError, HttpError, HttpResponse, HttpSession
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import OpenAccessMediaProvider
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot


def _patch_storage_dirs(tmp_path: Path):
    return patch.multiple(
        storage,
        USER_FILES_DIR=tmp_path,
        SETTINGS_FILE=tmp_path / "settings.json",
        SESSIONS_DIR=tmp_path / "sessions",
        HISTORY_FILE=tmp_path / "session_history.json",
        MEDIA_CACHE_DIR=tmp_path / "open_media_cache",
        RAG_CACHE_DIR=tmp_path / "rag_cache",
    )


def _make_aqt_stubs_with_real_pyqt6():
    """Build stub `aqt` modules backed by real PyQt6 widgets for headless offscreen testing."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtCore, QtGui, QtWidgets

    fake_aqt = types.ModuleType("aqt")
    fake_qt = types.ModuleType("aqt.qt")
    fake_hooks = types.ModuleType("aqt.gui_hooks")
    fake_utils = types.ModuleType("aqt.utils")
    fake_theme = types.ModuleType("aqt.theme")
    fake_webview = types.ModuleType("aqt.webview")

    for mod in (QtCore, QtGui, QtWidgets):
        for attr in dir(mod):
            if not attr.startswith("__"):
                setattr(fake_qt, attr, getattr(mod, attr))

    class _StubWebView(QtWidgets.QWidget):
        def __init__(self, parent=None, *args, **kwargs):
            super().__init__(parent)
            self.eval_calls = []

        def set_bridge_command(self, fn, ctx):
            self._bridge_fn = fn

        def stdHtml(self, *args, **kwargs):
            pass

        def eval(self, js):
            self.eval_calls.append(js)

        def cleanup(self):
            pass

    fake_webview.AnkiWebView = _StubWebView

    class _HookList(list):
        pass

    fake_hooks.browser_menus_did_init = _HookList()
    fake_hooks.browser_will_show_context_menu = _HookList()
    fake_hooks.browser_sidebar_will_show_context_menu = _HookList()
    fake_hooks.theme_did_change = _HookList()
    fake_hooks.profile_will_close = _HookList()

    fake_theme.theme_manager = MagicMock(night_mode=False)
    fake_utils.openLink = MagicMock()
    fake_utils.askUser = MagicMock(return_value=True)
    fake_utils.showInfo = MagicMock()
    fake_utils.showWarning = MagicMock()
    fake_utils.tooltip = MagicMock()

    fake_mw = MagicMock()
    fake_mw._clinsym_tools_menu_added = False
    fake_mw.col = None
    fake_aqt.mw = fake_mw
    fake_aqt.gui_hooks = fake_hooks
    fake_aqt.dialogs = MagicMock()
    fake_aqt.qt = fake_qt
    fake_aqt.utils = fake_utils
    fake_aqt.theme = fake_theme
    fake_aqt.webview = fake_webview

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


class _MockNote:
    def __init__(self, nid: int, mid: int, fields: list[str], tags: list[str], nt_counter: list[int]):
        self.id = nid
        self.mid = mid
        self.fields = fields
        self.tags = tags
        self._nt_counter = nt_counter

    def note_type(self):
        self._nt_counter[0] += 1
        return {"id": self.mid, "name": "Cloze", "flds": [{"name": "Text"}, {"name": "Back Extra"}]}


class _MockCard:
    def __init__(self, cid: int, did: int, note: _MockNote, ord_val: int = 0, queue: int = 2, ivl: int = 25, lapses: int = 0):
        self.id = cid
        self.did = did
        self._note = note
        self.ord = ord_val
        self.queue = queue
        self.type = 2 if queue == 2 else 0
        self.ivl = ivl
        self.lapses = lapses
        self.reps = 5

    def note(self):
        return self._note


class _MockDecks:
    def __init__(self):
        self.calls = 0

    def name(self, did: int) -> str:
        self.calls += 1
        return f"Medicina::Deck_{did}"


class _MockCollection:
    def __init__(self, cards_map: dict[int, _MockCard]):
        self._cards = cards_map
        self.decks = _MockDecks()

    def get_card(self, cid: int):
        return self._cards[cid]


class TestBatch1AuditFixesPart2(unittest.TestCase):
    def test_aud009_extractor_memoization_skip_sibling_html_cached_pool_stats_and_selection_cap(self):
        # 1. Memoize deck names & note types and skip HTML stripping on duplicate nid siblings
        nt_calls = [0]
        cards_map: dict[int, _MockCard] = {}
        cids: list[int] = []
        for i in range(10):
            nid = 100 + i
            did = 1 if i < 5 else 2
            note = _MockNote(
                nid=nid,
                mid=42,
                fields=[
                    f"<b>Paziente {i}</b> con {{{{c1::embolia polmonare}}}} e {{{{c2::D-dimero}}}} elevato",
                    "<i>Extra clinico</i> su terapia anticoagulante.",
                ],
                tags=["Cardio::EP"],
                nt_counter=nt_calls,
            )
            # Two siblings per note: first suspended, second active (verifies order-independent merge too)
            c1 = _MockCard(cid=nid * 10 + 1, did=did, note=note, ord_val=0, queue=-1, ivl=0, lapses=0)
            c2 = _MockCard(cid=nid * 10 + 2, did=did, note=note, ord_val=1, queue=2, ivl=30, lapses=2)
            cards_map[c1.id] = c1
            cards_map[c2.id] = c2
            cids.extend([c1.id, c2.id])

        col = _MockCollection(cards_map)
        orig_extract_fields = card_extractor._extract_fields_structured
        ef_calls = [0]

        def _counting_extract_fields(*args, **kwargs):
            ef_calls[0] += 1
            return orig_extract_fields(*args, **kwargs)

        with patch.object(card_extractor, "_extract_fields_structured", side_effect=_counting_extract_fields):
            extracted = extract_cards_from_anki_collection(col, card_ids=cids, deduplicate_notes=True)

        self.assertEqual(len(extracted), 10)
        # 2 unique decks across 20 cards -> at most 2 deck name lookups
        self.assertLessEqual(col.decks.calls, 2, f"AUD-009: expected <=2 deck lookups, got {col.decks.calls}")
        # 1 unique mid across 20 cards -> at most 1 note_type lookup
        self.assertLessEqual(nt_calls[0], 1, f"AUD-009: expected <=1 note_type lookup, got {nt_calls[0]}")
        # 10 unique notes -> _extract_fields_structured runs 10 times (NOT 20 for 20 sibling cards)
        self.assertEqual(ef_calls[0], 10, f"AUD-009: duplicate siblings re-ran full field HTML parsing ({ef_calls[0]} calls)")
        # Cloze targets merged from BOTH siblings + active sibling wins suspension/maturity
        self.assertIn("embolia polmonare", extracted[0].cloze_targets)
        self.assertIn("D-dimero", extracted[0].cloze_targets)
        self.assertFalse(extracted[0].is_suspended)
        self.assertEqual(extracted[0].card_state, "mature")
        self.assertEqual(extracted[0].lapses, 2)

        # 2. build_question_seeds with strategy="spread" still returns valid seeds
        seeds = build_question_seeds(extracted, num_questions=6, strategy="spread", seed=42)
        self.assertEqual(len(seeds), 6)

        # 3. QBankSession.get_pool_stats() caches ExtractedCard parsing & stats across repeated calls
        sess = QBankSession.create_from_cards(extracted, title="PoolPerf")
        from_dict_orig = ExtractedCard.from_dict
        from_dict_calls = [0]

        def _counting_from_dict(d):
            from_dict_calls[0] += 1
            return from_dict_orig(d)

        with patch.object(ExtractedCard, "from_dict", side_effect=_counting_from_dict):
            s1 = sess.get_pool_stats()
            s2 = sess.get_pool_stats()
            s3 = sess.get_pool_stats()
            sess.used_nids.append(extracted[0].nid)
            s4 = sess.get_pool_stats()
            sess.quiz_params["card_filter"] = "lapsed"
            s5 = sess.get_pool_stats()

        self.assertEqual(s1["total"], 10)
        self.assertEqual(s2["remaining"], 10)
        self.assertEqual(s3["mature"], 10)
        self.assertEqual(s4["remaining"], 9)
        self.assertEqual(s5["matching"], 10)
        # Parsed at most once per card (10), NOT 5×10 = 50!
        self.assertEqual(from_dict_calls[0], 10, f"AUD-009: get_pool_stats reconstructed cards repeatedly ({from_dict_calls[0]})")

        # 4. Massive browser selection cap + warning
        mods, fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            bi = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(bi)
            cap = getattr(bi, "MAX_BROWSER_SELECTION_CARDS", None)
            self.assertIsNotNone(cap, "AUD-009: MAX_BROWSER_SELECTION_CARDS must be defined")
            self.assertLessEqual(cap, 5000)

            fake_browser = MagicMock()
            fake_browser.selectedCards.return_value = list(range(1, cap + 500))
            fake_browser.selectedNotes.return_value = []
            fake_aqt.mw.col = MagicMock()

            captured_cids: list[int] = []

            def _fake_extract(col_arg, card_ids=None, note_ids=None, deduplicate_notes=True):
                captured_cids.extend(card_ids or [])
                return [extracted[0]]

            with (
                patch.object(bi, "extract_cards_from_anki_collection", side_effect=_fake_extract),
                patch.object(bi, "launch_session_from_cards") as mock_launch,
            ):
                bi._trigger_from_browser(fake_browser, auto_generate_first=False)

            self.assertEqual(len(captured_cids), cap, "AUD-009: massive browser selection was not capped")
            fake_utils.showWarning.assert_called_once()
            mock_launch.assert_called_once()

    def test_aud010_shared_llm_caches_flash_lite_default_and_latest_thinking(self):
        key_a = "AIzaSyAud010SharedKeyA1234567890"
        key_b = "AIzaSyAud010UncachedKeyB98765432"
        c1 = LLMClient(gemini_api_key=key_a)
        c1.invalidate_status_caches()

        models_payload = {
            "models": [
                {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"], "thinking": True},
                {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"], "thinking": True},
                {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"], "thinking": True},
            ]
        }
        with patch.object(c1._session, "get", return_value=HttpResponse(200, json.dumps(models_payload).encode("utf-8"))):
            st = c1.check_gemini_status(force_refresh=True)
        self.assertTrue(st["online"])

        # Fresh worker client with same key (skipping check_status) MUST share model & thinking caches
        c2 = LLMClient(gemini_api_key=key_a)
        self.assertEqual(c2.resolve_fast_vision_model("gemini::gemini-2.5-pro"), "gemini::gemini-2.5-flash-lite")
        self.assertTrue(c2.supports_thinking("gemini::gemini-flash-latest"))

        # Uncached client with different key MUST still prefer flash-lite (not 2.5-pro) & recognize *-latest thinking
        c3 = LLMClient(gemini_api_key=key_b)
        c3.invalidate_status_caches()
        self.assertEqual(
            c3.resolve_fast_vision_model("gemini::gemini-2.5-pro"),
            "gemini::gemini-2.5-flash-lite",
            "AUD-010: uncached client fell back to expensive 2.5-pro instead of 2.5-flash-lite",
        )
        self.assertTrue(c3.supports_thinking("gemini::gemini-flash-latest"))
        self.assertTrue(c3.supports_thinking("gemini::gemini-pro-latest"))
        self.assertFalse(c3.supports_thinking("gemini::gemini-2.0-flash"))
        self.assertFalse(c3.supports_thinking("gemini::gemini-2.0-flash-thinking-exp"))

        # invalidate_status_caches clears key_a shared cache without touching key_b
        c1.invalidate_status_caches()
        with patch.object(c2._session, "get", return_value=HttpResponse(200, json.dumps(models_payload).encode("utf-8"))) as m_get:
            c2.check_gemini_status(force_refresh=False)
            m_get.assert_called_once()

        # Vision reranker falls back to active llm_model on 404 from flash-lite
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2048)
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            vis_llm = MagicMock(spec=LLMClient)
            vis_llm.has_gemini_key = True
            vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            models_tried: list[str] = []

            def _vision_404_then_ok(**kw):
                models_tried.append(kw["model"])
                if kw["model"] == "gemini::gemini-2.5-flash-lite":
                    raise RuntimeError("Google Gemini API error (404): model not found")
                return {"selected": [{"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False}]}

            vis_llm.chat_vision_json.side_effect = _vision_404_then_ok
            scored = [(60.0, {"image_url": "https://upload.wikimedia.org/x.png", "title": "PA CXR", "meta_blob": "cxr"})]
            with patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)):
                v_used, v_picked, _v_rej = prov._vision_rerank_candidates(
                    vis_llm, "gemini::gemini-2.5-pro", scored, "xray", "RX Torace", "pneumonia", False, ("frontal",), "it"
                )
            self.assertTrue(v_used)
            self.assertEqual(len(v_picked), 1)
            self.assertEqual(models_tried, ["gemini::gemini-2.5-flash-lite", "gemini::gemini-2.5-pro"])

    def test_aud011_embeddings_no_silent_model_mix_strict_dim_and_backoff(self):
        client = LLMClient(gemini_api_key="AIzaSyAud011EmbedKey123456789")

        # 1. HTTP 404 MUST raise instead of silently falling back to text-embedding-004
        called_urls: list[str] = []

        def _post_404(url, **kw):
            called_urls.append(url)
            return HttpResponse(404, b'{"error": {"message": "not found"}}')

        with patch.object(client._session, "post", side_effect=_post_404):
            with self.assertRaises(RuntimeError):
                client.embed_texts(["test text"], batch_size=1, timeout=10.0)
        self.assertTrue(all("text-embedding-004" not in u for u in called_urls), f"AUD-011: silently fell back to text-embedding-004: {called_urls}")

        # 2. Dimension mismatch (512 != 768) MUST raise instead of silently zero-padding
        bad_dim_body = json.dumps({"embeddings": [{"values": [0.1] * 512}]}).encode("utf-8")
        with patch.object(client._session, "post", return_value=HttpResponse(200, bad_dim_body)):
            with self.assertRaises(RuntimeError):
                client.embed_texts(["test text"], batch_size=1, timeout=10.0)

        # 3. Retry with Retry-After + exponential backoff on 429, 500, HttpConnectionError -> success
        good_vec = [0.0] * 768
        good_vec[0] = 3.0
        good_vec[1] = 4.0
        good_body = json.dumps({"embeddings": [{"values": good_vec}]}).encode("utf-8")
        seq = [
            HttpResponse(429, b'{"error":"rate limit"}', headers={"Retry-After": "0.01"}),
            HttpResponse(500, b'{"error":"internal"}'),
            HttpConnectionError("temporary reset"),
            HttpResponse(200, good_body),
        ]
        attempts = [0]

        def _post_flaky(url, **kw):
            idx = attempts[0]
            attempts[0] += 1
            nxt = seq[idx]
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with (
            patch.object(client._session, "post", side_effect=_post_flaky),
            patch.object(client, "_sleep_interruptible") as mock_sleep,
        ):
            vecs = client.embed_texts(["clinical chunk"], batch_size=1, timeout=15.0)

        self.assertEqual(attempts[0], 4)
        self.assertEqual(mock_sleep.call_count, 3)
        # First sleep honored Retry-After: 0.01
        self.assertAlmostEqual(mock_sleep.call_args_list[0][0][0], 0.01, places=3)
        self.assertEqual(len(vecs), 1)
        self.assertEqual(len(vecs[0]), 768)
        self.assertAlmostEqual(vecs[0][0], 0.6, places=5)
        self.assertAlmostEqual(vecs[0][1], 0.8, places=5)

        # 4. Distinct embedding families prevent comparing incompatible spaces
        self.assertNotEqual(
            LocalRAGEngine._embed_family("gemini::gemini-embedding-001"),
            LocalRAGEngine._embed_family("text-embedding-004"),
        )

    def test_aud013_media_no_double_download_429_cooldown_no_neg_cache_and_vision_strict_fallback(self):
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x01" * 2048)

        # 1. Single download per URL when Vision reranking approves candidates (zero double-downloads)
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            vis_cands = [
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/img_frontal.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:F.png",
                    "license_name": "CC BY 4.0",
                    "author": "Dr A",
                    "title": "Pneumothorax PA chest radiograph.png",
                    "description": "Frontal PA chest x-ray pneumothorax.",
                    "meta_blob": "pneumothorax pa frontal chest radiograph x-ray",
                    "width": 900,
                    "height": 900,
                    "pmcid": "",
                },
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/img_lateral.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:L.png",
                    "license_name": "CC BY 4.0",
                    "author": "Dr B",
                    "title": "Pneumothorax lateral chest radiograph.png",
                    "description": "Lateral chest x-ray pneumothorax.",
                    "meta_blob": "pneumothorax lateral chest radiograph x-ray",
                    "width": 900,
                    "height": 900,
                    "pmcid": "",
                },
            ]
            vis_llm = MagicMock(spec=LLMClient)
            vis_llm.has_gemini_key = True
            vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            vis_llm.chat_vision_json.return_value = {
                "selected": [
                    {"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False},
                    {"index": 1, "view_tag": "lateral", "matches_pathology": True, "has_spoiler_or_arrows": False},
                ]
            }
            dl_counts: dict[str, int] = {}

            def _counting_get(url, **kw):
                dl_counts[url] = dl_counts.get(url, 0) + 1
                return HttpResponse(200, fake_png)

            rep = {
                "titolo_esame": "Radiografia del torace",
                "categoria": "Imaging",
                "media_modality": "xray",
                "media_query_en": "pneumothorax chest x-ray",
                "desired_views": ["frontal", "lateral"],
                "referto_descrittivo": "Falda aerea apico-laterale destra.",
            }
            with (
                patch.object(prov, "_search_wikipedia_images", return_value=[]),
                patch.object(prov, "_search_commons", return_value=vis_cands),
                patch.object(prov, "_search_openi", return_value=[]),
                patch.object(prov._session, "get", side_effect=_counting_get),
            ):
                picked = prov.fetch_all_for_report(rep, secret_diagnosis="Pneumotorace", lang="it", llm_client=vis_llm, llm_model="gemini::gemini-2.5-pro")

            self.assertEqual(len(picked), 2)
            self.assertTrue(all(Path(p["local_path"]).is_file() for p in picked))
            self.assertEqual(dl_counts.get("https://upload.wikimedia.org/img_frontal.png"), 1, f"AUD-013: frontal image downloaded twice: {dl_counts}")
            self.assertEqual(dl_counts.get("https://upload.wikimedia.org/img_lateral.png"), 1, f"AUD-013: lateral image downloaded twice: {dl_counts}")

        # 2. HTTP 429 sets Retry-After cooldown AND does NOT poison _neg_mem_cache for 30 min
        with tempfile.TemporaryDirectory() as td:
            prov2 = OpenAccessMediaProvider(cache_dir=Path(td))
            rep2 = {
                "titolo_esame": "ECG",
                "categoria": "ECG",
                "media_modality": "ecg",
                "media_query_en": "atrial fibrillation 12 lead ecg",
                "referto_descrittivo": "Ritmo irregolare privo di onde P.",
            }
            with patch.object(prov2._session, "get", return_value=HttpResponse(429, b"too many", headers={"Retry-After": "20"})):
                res_429 = prov2.fetch_all_for_report(rep2, secret_diagnosis="Fibrillazione atriale", lang="it")
            self.assertEqual(res_429, [])
            self.assertGreater(prov2._commons_cooldown_until, time.time() + 10.0, "AUD-013: 429 Retry-After did not set cooldown")
            self.assertEqual(len(prov2._neg_mem_cache), 0, "AUD-013: transient 429 error poisoned _neg_mem_cache!")

        # 3. Post-Vision fallback MUST NOT substitute Vision-uninspected candidates
        with tempfile.TemporaryDirectory() as td:
            prov3 = OpenAccessMediaProvider(cache_dir=Path(td))
            # 5 candidates: Vision only inspects first 4, candidate #5 is uninspected!
            five_cands = [
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": f"https://upload.wikimedia.org/c{i}.png",
                    "source_page_url": f"https://commons.wikimedia.org/wiki/File:C{i}.png",
                    "license_name": "CC BY 4.0",
                    "author": "Dr",
                    "title": f"Pneumothorax PA chest radiograph {i}.png",
                    "description": "Frontal PA chest x-ray pneumothorax.",
                    "meta_blob": "pneumothorax pa frontal chest radiograph x-ray",
                    "width": 900,
                    "height": 900,
                    "pmcid": "",
                }
                for i in range(5)
            ]
            vis_llm3 = MagicMock(spec=LLMClient)
            vis_llm3.has_gemini_key = True
            vis_llm3.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            vis_llm3.chat_vision_json.return_value = {
                "selected": [{"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False}]
            }
            plan3 = {
                "should_show_image": True,
                "modality": "xray",
                "search_query_en": "pneumothorax chest x-ray",
                "wiki_hint": "",
                "required_concepts": [["pneumo"]],
                "forbidden_terms": [],
                "clinical_subject_neutral": "RX Torace",
            }
            with (
                patch.object(prov3, "_search_wikipedia_images", return_value=[]),
                patch.object(prov3, "_search_commons", return_value=five_cands),
                patch.object(prov3, "_search_openi", return_value=[]),
                patch.object(prov3._session, "get", return_value=HttpResponse(200, fake_png)),
                patch.object(prov3, "_save_image_bytes", return_value=None),
                patch.object(prov3, "_download_image", return_value="/tmp/uninspected.png") as mock_dl_fallback,
            ):
                out3 = prov3._resolve_plan_multi(
                    plan3, secret_diagnosis="Pneumotorace", lang="it", llm_client=vis_llm3, llm_model="gemini::gemini-2.5-pro"
                )
            self.assertEqual(out3, [], "AUD-013: post-Vision fallback emitted an uninspected candidate!")
            mock_dl_fallback.assert_not_called()

    def test_aud017_qt_focus_qss_order_and_accessible_names(self):
        mods, fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
            importlib.reload(theme_mod)

            # 1. Browser pill :focus rule
            pill_light = theme_mod.get_browser_pill_stylesheet(False)
            pill_dark = theme_mod.get_browser_pill_stylesheet(True)
            self.assertIn("QPushButton#clinsymBrowserBtn:focus", pill_light)
            self.assertIn("#1B6F7B", pill_light)
            self.assertIn("QPushButton#clinsymBrowserBtn:focus", pill_dark)
            self.assertIn("#4ec0d0", pill_dark)

            # 2. Dialog QSS :focus rules placed AFTER primary/danger/support base rules + QTabBar::tab:focus
            for is_dark, expected_col in ((False, "#1B6F7B"), (True, "#4ec0d0")):
                qss = theme_mod.get_scoped_dialog_stylesheet(is_dark, ui_scale="normal")
                for variant in ('QPushButton[primary="true"]', 'QPushButton[danger="true"]', 'QPushButton[support="true"]'):
                    base_idx = qss.index(variant + " {")
                    focus_sel = variant + ":focus"
                    self.assertIn(focus_sel, qss, f"AUD-017: missing {focus_sel}")
                    focus_idx = qss.index(focus_sel)
                    self.assertGreater(focus_idx, base_idx, f"AUD-017: {focus_sel} must appear AFTER {variant}")
                self.assertIn("QTabBar::tab:focus", qss)
                self.assertIn(expected_col, qss[qss.index("QTabBar::tab:focus") : qss.index("QTabBar::tab:focus") + 120])

            # 3. Offscreen real PyQt6 dialogs: buddy + accessibleName checks
            from PyQt6.QtWidgets import QCheckBox, QLabel, QPushButton

            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                with _patch_storage_dirs(tp):
                    # SettingsDialog: _add_grid_row buddy + inp_gemini_key accessibleName
                    settings_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
                    importlib.reload(settings_mod)
                    with patch.object(settings_mod.SettingsDialog, "_run_verify", lambda self: None):
                        sd = settings_mod.SettingsDialog(parent=None)
                        try:
                            self.assertTrue(sd.inp_gemini_key.accessibleName().strip(), "AUD-017: inp_gemini_key missing accessibleName")
                            labels_with_buddy = [lbl for lbl in sd.findChildren(QLabel) if lbl.buddy() is not None]
                            self.assertGreaterEqual(len(labels_with_buddy), 5, "AUD-017: _add_grid_row labels missing setBuddy()")
                        finally:
                            sd.close()
                            sd.deleteLater()

                    # SourcesDialog: row checkbox, Chapters button, Delete button have document filename in accessibleName
                    sources_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
                    importlib.reload(sources_mod)
                    fake_svc = MagicMock()
                    fake_svc.rag.list_cached_documents.return_value = [
                        {
                            "doc_hash": "a" * 32,
                            "filename": "Harrison_Cardiologia.pdf",
                            "total_pages": 12,
                            "num_chunks": 24,
                            "chapters": [{"page": 1, "title": "Cap 1"}],
                            "embed_dim": 768,
                            "cache_size_human": "120 KB",
                        }
                    ]
                    with patch.object(sources_mod, "get_services", return_value=fake_svc):
                        src_dlg = sources_mod.SourcesDialog(parent=None)
                        try:
                            chks = [c for c in src_dlg.list_docs.findChildren(QCheckBox) if "Harrison_Cardiologia.pdf" in c.accessibleName()]
                            btns = [b for b in src_dlg.list_docs.findChildren(QPushButton) if "Harrison_Cardiologia.pdf" in b.accessibleName()]
                            self.assertEqual(len(chks), 1, "AUD-017: SourcesDialog checkbox missing contextual accessibleName")
                            self.assertEqual(len(btns), 2, "AUD-017: SourcesDialog Chapters/Delete buttons missing contextual accessibleName")
                        finally:
                            src_dlg.close()
                            src_dlg.deleteLater()

                    # HistoryDialog: row Resume/Review & Delete buttons have session title in accessibleName
                    hist_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
                    importlib.reload(hist_mod)
                    fake_entries = [
                        {
                            "session_id": "sess_hist_01",
                            "title": "Cardiologia Acuta",
                            "created_at": 1700000000.0,
                            "difficulty": "Intermedio",
                            "completed": False,
                            "correct_count": 3,
                            "wrong_count": 1,
                            "revealed_count": 0,
                            "total_questions": 4,
                        }
                    ]
                    with patch.object(hist_mod, "load_session_history", return_value=fake_entries):
                        hd = hist_mod.HistoryDialog(parent=None)
                        try:
                            btns = [b for b in hd.findChildren(QPushButton) if "Cardiologia Acuta" in b.accessibleName()]
                            self.assertEqual(len(btns), 2, "AUD-017: HistoryDialog Resume/Delete buttons missing contextual accessibleName")
                        finally:
                            hd.close()
                            hd.deleteLater()

    def test_aud019_sidebar_excludes_suspended_before_cap_and_warns_on_truncation(self):
        mods, fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            bi = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(bi)

            nt_calls = [0]
            all_cards_map: dict[int, _MockCard] = {}
            suspended_cids = list(range(1, 701))
            active_cids = list(range(701, 1501))  # 800 active cards (> 500 cap)

            for cid in suspended_cids:
                note = _MockNote(cid, 1, [f"Suspended card {cid} front", "Back text content"], ["Tag"], nt_calls)
                all_cards_map[cid] = _MockCard(cid, 1, note, queue=-1)
            for cid in active_cids:
                note = _MockNote(cid, 1, [f"Active clinical card {cid} front", "Back text content"], ["Tag"], nt_calls)
                all_cards_map[cid] = _MockCard(cid, 1, note, queue=2)

            class _SidebarCol(_MockCollection):
                def __init__(self, cmap):
                    super().__init__(cmap)
                    self.queries: list[str] = []

                def find_cards(self, query: str) -> list[int]:
                    self.queries.append(query)
                    if "-is:suspended" in query:
                        return list(active_cids)
                    return list(suspended_cids) + list(active_cids)

            col = _SidebarCol(all_cards_map)
            cards, total_matching, sampled = bi._collect_sidebar_cards(
                col, 'deck:"AnKing"', {"exclude_suspended": True}, max_cards=500
            )
            self.assertTrue(any("-is:suspended" in q for q in col.queries), "AUD-019: query did not include -is:suspended")
            self.assertEqual(total_matching, 800)
            self.assertEqual(sampled, 500)
            self.assertEqual(len(cards), 500)
            self.assertTrue(all(not c.is_suspended for c in cards))
            # Stratified sampling covers end of deck (not just first 500 IDs 701..1200)
            self.assertGreater(max(c.cid for c in cards), 1400, "AUD-019: sampling was not stratified across deck")

            # Fallback when ALL cards are suspended
            class _AllSuspendedCol(_MockCollection):
                def find_cards(self, query: str) -> list[int]:
                    if "-is:suspended" in query:
                        return []
                    return list(suspended_cids[:20])

            col_susp = _AllSuspendedCol(all_cards_map)
            cards_s, tot_s, samp_s = bi._collect_sidebar_cards(
                col_susp, 'deck:"AllSusp"', {"exclude_suspended": True}, max_cards=500
            )
            self.assertEqual(tot_s, 20)
            self.assertEqual(samp_s, 20)
            self.assertEqual(len(cards_s), 20)

            # End-to-end sidebar menu triggers warning on truncation
            fake_aqt.mw.col = col
            fake_menu = MagicMock()
            triggered_cb = []

            def _add_act(_txt):
                act = MagicMock()
                act.triggered.connect.side_effect = lambda cb: triggered_cb.append(cb)
                return act

            fake_menu.addAction.side_effect = _add_act
            fake_item = types.SimpleNamespace(item_type="DECK", full_name="AnKing")
            fake_sidebar = types.SimpleNamespace(browser=None)
            bi.on_browser_sidebar_context_menu(fake_sidebar, fake_menu, fake_item, None)
            self.assertEqual(len(triggered_cb), 1)
            with patch.object(bi, "launch_session_from_cards") as mock_launch:
                triggered_cb[0](False)
            fake_utils.showWarning.assert_called_once()
            mock_launch.assert_called_once()

    def test_aud021_no_python39_removeprefix_or_is_relative_to(self):
        py_files = list((ROOT / "clinsym_for_anki").rglob("*.py")) + [ROOT / "scripts" / "build_addon.py"]
        offenders: list[str] = []
        pattern = re.compile(r"\.(?:removeprefix|removesuffix|is_relative_to)\(")
        for p in py_files:
            txt = p.read_text(encoding="utf-8")
            for m in pattern.finditer(txt):
                line_no = txt.count("\n", 0, m.start()) + 1
                offenders.append(f"{p.relative_to(ROOT)}:{line_no}:{m.group(0)}")
        self.assertEqual(offenders, [], f"AUD-021: Python 3.9+ methods still present: {offenders}")

        # Functional checks on helpers (including sibling-prefix traversal safety)
        self.assertEqual(llm_client._humanize_bare_domain("www.escardio.org/"), "European Society of Cardiology (ESC)")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "cache"
            evil = Path(td) / "cache_evil"
            base.mkdir()
            evil.mkdir()
            evil_img = evil / "escape.png"
            evil_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 600)
            prov = OpenAccessMediaProvider(cache_dir=base)
            self.assertIsNone(prov._resolve_local_image_path(str(evil_img)))
            self.assertEqual(open_access_media.media_to_data_uri({"local_path": str(evil_img)}, allowed_dir=base / "images"), "")

    def test_aud022_redacted_rotating_logger_and_corrupt_settings_backup(self):
        from clinsym_for_anki.core import logging_utils

        secret = "AIzaSyAudit022SuperSecretKey987654321"
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            with _patch_storage_dirs(tp):
                try:
                    settings_file = tp / "settings.json"
                    corrupt_payload = f'{{"gemini_api_key": "{secret}", broken_json'
                    settings_file.write_text(corrupt_payload, encoding="utf-8")

                    loaded = storage.load_settings()
                    self.assertIsInstance(loaded, dict)
                    self.assertEqual(loaded["gemini_api_key"], "")

                    bak_file = tp / "settings.json.corrupt.bak"
                    self.assertTrue(bak_file.is_file(), "AUD-022: corrupt settings.json backup was not created")
                    self.assertEqual(bak_file.read_text(encoding="utf-8"), corrupt_payload)

                    log_file = tp / "clinsym.log"
                    self.assertTrue(log_file.is_file(), "AUD-022: clinsym.log was not created on error")
                    logging_utils.log_exception("test_ctx", RuntimeError(f"boom key={secret}"), secrets=(secret,))
                    log_txt = log_file.read_text(encoding="utf-8")
                    self.assertIn("storage.load_settings", log_txt)
                    self.assertIn("[REDACTED]", log_txt)
                    self.assertNotIn(secret, log_txt, "AUD-022: API secret leaked into clinsym.log!")
                finally:
                    logging_utils.close_log_handlers()

    def test_aud023_http_session_bridge_service_registry_and_build_addon_coverage(self):
        # 1. HttpSession.request() — urllib fallback (GET/POST, redirect stripping, loop, max_bytes, gzip & gzip bomb)
        sess = HttpSession(default_headers={"X-Default": "1"})

        class _FakeUrllibResp:
            def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None, url: str = "https://api.example.com/ok"):
                self._bio = io.BytesIO(body)
                self.status = status
                self.headers = headers or {}
                self._url = url

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def geturl(self) -> str:
                return self._url

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch.object(http_client, "_requests", None):
            # 1a. GET + params + gzip decompression
            gz_ok = gzip.compress(b'{"ok": true}')
            seen_reqs = []

            class _OpenerOk:
                def open(self, req, timeout=15.0):
                    seen_reqs.append(req)
                    return _FakeUrllibResp(gz_ok, 200, {"Content-Encoding": "gzip"}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerOk()):
                r = sess.get("https://api.example.com/v1/items", params={"q": "ecg"}, require_https=True, allowed_hosts=("api.example.com",))
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"ok": True})
            self.assertIn("q=ecg", seen_reqs[0].full_url)

            # 1b. Cross-origin redirect strips Authorization, x-goog-api-key, Cookie; same-origin preserves them
            captured_handlers = []

            def _capture_opener(*handlers):
                captured_handlers.extend(handlers)
                return _OpenerOk()

            with patch.object(http_client, "build_opener", side_effect=_capture_opener):
                sess.get("https://a.example.com/start", require_https=True, allowed_hosts=("a.example.com", "b.example.com"), allow_redirects=True)
            redir_h = captured_handlers[0]
            from urllib.request import Request as _UrlReq

            orig_req = _UrlReq(
                "https://a.example.com/start",
                headers={"x-goog-api-key": "SECRET1", "Authorization": "Bearer SECRET2", "Cookie": "sid=1", "Accept": "application/json"},
            )
            cross_req = redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://b.example.com/next")
            all_cross_hdrs = {k.lower() for k in list(cross_req.headers.keys()) + list(cross_req.unredirected_hdrs.keys())}
            self.assertNotIn("x-goog-api-key", all_cross_hdrs)
            self.assertNotIn("authorization", all_cross_hdrs)
            self.assertNotIn("cookie", all_cross_hdrs)

            same_req = redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://a.example.com/other")
            all_same_hdrs = {k.lower() for k in list(same_req.headers.keys()) + list(same_req.unredirected_hdrs.keys())}
            self.assertIn("x-goog-api-key", all_same_hdrs)

            # Redirect to disallowed host or HTTP downgrade raises ValueError
            with self.assertRaises(ValueError):
                redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.other.com/steal")
            with self.assertRaises(ValueError):
                redir_h.redirect_request(orig_req, None, 302, "Found", {}, "http://a.example.com/downgrade")

            # 1c. max_bytes limit enforced on stream and gzip bomb (200 & 500)
            class _OpenerBig:
                def open(self, req, timeout=15.0):
                    return _FakeUrllibResp(b"A" * 5000, 200, {}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerBig()):
                with self.assertRaises(HttpError):
                    sess.get("https://api.example.com/big", max_bytes=2048, require_https=True)

            gz_bomb = gzip.compress(b"B" * 200_000)

            class _OpenerBomb:
                def open(self, req, timeout=15.0):
                    return _FakeUrllibResp(gz_bomb, 200, {"Content-Encoding": "gzip"}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerBomb()):
                with self.assertRaises(HttpError):
                    sess.get("https://api.example.com/bomb", max_bytes=4096, require_https=True)

            class _OpenerErr500:
                def open(self, req, timeout=15.0):
                    raise HTTPError(req.full_url, 500, "Err", {"Content-Encoding": "gzip"}, io.BytesIO(gz_bomb))

            with patch.object(http_client, "build_opener", return_value=_OpenerErr500()):
                r_err = sess.get("https://api.example.com/err500", max_bytes=4096, require_https=True)
            self.assertEqual(r_err.status_code, 500)

        # 1d. requests.Session branch: cross-origin redirect strips secrets & >5 hops raises HttpError
        fake_requests_mod = types.SimpleNamespace(
            Session=MagicMock,
            exceptions=types.SimpleNamespace(ConnectionError=ConnectionError, Timeout=TimeoutError),
        )
        req_sess_calls: list[dict] = []

        class _FakeReqResp:
            def __init__(self, status_code: int, headers: dict[str, str], body: bytes = b"ok", url: str = ""):
                self.status_code = status_code
                self.headers = headers
                self._body = body
                self.url = url

            def iter_content(self, chunk_size: int = 65536):
                yield self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeReqSession:
            def __init__(self, responses):
                self._responses = list(responses)

            def request(self, **kw):
                req_sess_calls.append(kw)
                return self._responses.pop(0)

            def close(self):
                pass

        with patch.object(http_client, "_requests", fake_requests_mod):
            s_req = HttpSession()
            fake_rs = _FakeReqSession([
                _FakeReqResp(302, {"Location": "https://b.example.com/final"}, url="https://a.example.com/start"),
                _FakeReqResp(200, {}, b"done", url="https://b.example.com/final"),
            ])
            with patch.object(s_req, "_get_thread_session", return_value=fake_rs):
                res_r = s_req.get(
                    "https://a.example.com/start",
                    headers={"x-goog-api-key": "SEC1", "Authorization": "Bearer SEC2", "Cookie": "c=1"},
                    require_https=True,
                    allowed_hosts=("a.example.com", "b.example.com"),
                )
            self.assertEqual(res_r.text, "done")
            hop2_hdrs = {k.lower() for k in req_sess_calls[1]["headers"]}
            self.assertNotIn("x-goog-api-key", hop2_hdrs)
            self.assertNotIn("authorization", hop2_hdrs)
            self.assertNotIn("cookie", hop2_hdrs)

            # >5 redirects raises HttpError
            loop_resps = [_FakeReqResp(302, {"Location": "https://a.example.com/loop"}) for _ in range(7)]
            with patch.object(s_req, "_get_thread_session", return_value=_FakeReqSession(loop_resps)):
                with self.assertRaises(HttpError):
                    s_req.get("https://a.example.com/loop", require_https=True, allowed_hosts=("a.example.com",))

        # 2. _is_safe_external_url, _on_bridge_cmd, and _ServiceRegistry
        mods, fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)
            ui_pkg = importlib.import_module("clinsym_for_anki.ui")

            self.assertTrue(qw_mod._is_safe_external_url("https://www.escardio.org/Guidelines"))
            for unsafe in (
                "javascript:alert(1)",
                "file:///etc/passwd",
                "data:text/html,<h1>x</h1>",
                "http://127.0.0.1/",
                "https://169.254.169.254/latest/meta-data/",
                "https://[::1]/",
                "https://[::ffff:127.0.0.1]/",
                "https://2130706433/",
                "https://0x7f000001/",
                "https://user:pass@example.com/",
                "https://metadata/",
                "https://example.com/a\\b",
                "https://example.com/a\nb",
            ):
                self.assertFalse(qw_mod._is_safe_external_url(unsafe), f"AUD-023: unsafe URL allowed: {unsafe}")

            # Lightweight bridge command dispatch test
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                with _patch_storage_dirs(tp):
                    from clinsym_for_anki.core import logging_utils

                    try:
                        win = types.SimpleNamespace()
                        win._closing = False
                        win._web_ready = False
                        win._force_summary = False
                        win._gen_slot_index = None
                        win._gen_worker = None
                        win._chat_pending_keys = set()
                        win._chat_active_req_ids = {}
                        win._chat_req_id = 0
                        win.settings = storage.load_settings()
                        slot0 = SessionQuestionSlot(
                            index=0,
                            status="ready",
                            question={
                                "presentazione": "Paziente di 65 anni con dolore toracico tipico retrosternale.",
                                "opzioni": [
                                    {"lettera": "A", "testo": "SCA", "corretta": True, "spiegazione": "ok"},
                                    {"lettera": "B", "testo": "GERD", "corretta": False, "spiegazione": "no"},
                                ],
                            },
                        )
                        win.session = QBankSession(session_id="sess_bridge_01", slots=[slot0])
                        win._eval_web_patch = MagicMock()
                        win._push_state_to_web = MagicMock()
                        win._safe_save_session = MagicMock()
                        win._is_generating = lambda: False
                        win._handle_bridge_cmd = types.MethodType(qw_mod.ClinSymQBankWindow._handle_bridge_cmd, win)
                        win._on_bridge_cmd = types.MethodType(qw_mod.ClinSymQBankWindow._on_bridge_cmd, win)

                        win._on_bridge_cmd('select_option::{"index": 0, "letter": "A"}')
                        self.assertEqual(slot0.selected_letter, "A")
                        win._on_bridge_cmd('toggle_strike::{"index": 0, "letter": "B"}')
                        self.assertIn("B", slot0.strikethrough)
                        win._on_bridge_cmd('add_highlight::{"index": 0, "field": "pres", "start": 0, "end": 10, "text": "Paziente d"}')
                        self.assertEqual(len(slot0.user_highlights), 1)
                        win._on_bridge_cmd('clear_highlights::{"index": 0}')
                        self.assertEqual(len(slot0.user_highlights), 0)
                        win._on_bridge_cmd('open_url::{"url": "https://www.escardio.org/Guidelines"}')
                        win._on_bridge_cmd('open_url::{"url": "javascript:alert(1)"}')
                        fake_utils.openLink.assert_called_once_with("https://www.escardio.org/Guidelines")
                        win._on_bridge_cmd('submit_answer::{"index": 0}')
                        self.assertTrue(slot0.submitted)

                        # Exception inside handler is caught AND logged cleanly
                        with patch.object(win, "_handle_bridge_cmd", side_effect=RuntimeError("bridge_boom")):
                            self.assertIsNone(win._on_bridge_cmd("goto::{}"))
                        log_txt = (tp / "clinsym.log").read_text(encoding="utf-8")
                        self.assertIn("bridge_boom", log_txt)
                    finally:
                        logging_utils.close_log_handlers()

            # _ServiceRegistry lifecycle
            reg = ui_pkg._ServiceRegistry()
            reg.ensure_initialized(settings={"gemini_api_key": ""})
            self.assertIsNotNone(reg.llm)
            self.assertIsNotNone(reg.rag)
            self.assertIsNotNone(reg.media)

            fake_win = MagicMock()
            fake_win.session = types.SimpleNamespace(session_id="sess_reg_1")
            reg.register_window(fake_win)
            self.assertIs(reg.find_window_for_session("sess_reg_1"), fake_win)
            reg.notify_theme_changed()
            fake_win.refresh_theme.assert_called_once()

            finished_cbs = []
            fake_worker = MagicMock()
            fake_worker.finished.connect.side_effect = lambda cb: finished_cbs.append(cb)
            fake_worker.isRunning.return_value = False
            reg.track_background_thread(fake_worker)
            self.assertIn(fake_worker, reg._active_threads)
            finished_cbs[0]()
            self.assertNotIn(fake_worker, reg._active_threads)

            reg.track_background_thread(fake_worker)
            reg.close_all_windows()
            fake_win.close.assert_called_once()
            fake_worker.request_stop.assert_called_once()
            self.assertEqual(reg.open_windows, [])

        # 3. scripts/build_addon.py packaging & security guards in isolated temp dir
        spec = importlib.util.spec_from_file_location("build_addon_test_mod", str(ROOT / "scripts" / "build_addon.py"))
        assert spec and spec.loader
        build_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_mod)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            addon = tp / "clinsym_for_anki"
            (addon / "core").mkdir(parents=True)
            (addon / "__pycache__").mkdir()
            (addon / "user_files").mkdir()
            (addon / "__init__.py").write_text("# init\n", encoding="utf-8")
            (addon / "manifest.json").write_text('{"package":"clinsym_for_anki"}', encoding="utf-8")
            (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")
            (addon / "core" / "mod.py").write_text("X = 1\n", encoding="utf-8")
            # Excluded junk
            (addon / "__pycache__" / "mod.cpython-311.pyc").write_bytes(b"pyc")
            (addon / ".DS_Store").write_bytes(b"ds")
            (addon / "meta.json").write_text("{}", encoding="utf-8")
            (addon / "user_files" / "settings.json").write_text('{"gemini_api_key":"secret"}', encoding="utf-8")
            out_zip = tp / "out.ankiaddon"

            with patch.multiple(build_mod, ROOT=tp, ADDON_DIR=addon, OUTPUT_FILE=out_zip):
                built = build_mod.build_package()
                self.assertEqual(built, out_zip)
                with zipfile.ZipFile(out_zip) as zf:
                    names = set(zf.namelist())
                self.assertEqual(names, {"__init__.py", "manifest.json", "config.json", "core/mod.py"})

                # Non-empty gemini_api_key in config.json refused
                (addon / "config.json").write_text('{"gemini_api_key": "real_key"}', encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()
                (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")

                # Leaked AIza key in source refused + temp file cleaned up
                (addon / "core" / "leak.py").write_text('K = "AIzaSyLeakedTestKey1234567890123"\n', encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()
                (addon / "core" / "leak.py").unlink()
                self.assertEqual(list(tp.glob(".clinsym_build_*")), [])

                # Symlink inside addon refused
                link_p = addon / "core" / "bad_link.py"
                link_p.symlink_to(addon / "__init__.py")
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()
                link_p.unlink()


if __name__ == "__main__":
    unittest.main()
