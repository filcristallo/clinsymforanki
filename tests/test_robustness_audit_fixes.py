"""
Comprehensive regression test suite for the General Robustness Audit findings:
- CRIT-01: Profile switch resets SERVICES singletons + OpenAccessMediaProvider.close()
- MED-01:  Strict Gemini model ID validation in storage & llm_client (path/query injection)
- MED-02:  ssm_generator rejects 0 correct options instead of fabricating topic_query
- MED-03:  HttpSession urllib HTTPError.close(), bounded gzip streaming in requests, thread finalizers
- MED-04:  Thread-safe _bm25_token_cache and _fts_reset_gen in LocalRAGEngine
- MED-05:  stop_event propagation in OpenAccessMediaProvider & non-swallowed cancellation in ssm_generator
- MED-06:  stop_event in check_status, locked worker LLM attachment, responsive pdftotext cancel, pool ctx_stop
- MED-07:  SourcesDialog adds btn_upload exactly once across all ui_scale presets (incl. large/xlarge)
- MED-08:  SettingsDialog patch-based update_settings + OSError handling in SettingsDialog & SourcesDialog
- MED-09:  Windows DPAPI failure refuses plaintext fallback + QBankSession.save logs OSError
- LOW-01..LOW-11: Window WA_DeleteOnClose/disconnect, footer button in patchAiStatus, Browser shortcut refresh,
           _call_gemini Retry-After/last_finish_reason/fail-fast closed session, typed WinDLL DPAPI,
           DOCX MAX_EXTRACTED_CHARS & nested tables & PDF /Encrypt regex, deleting open sessions & ui_language sync,
           get_cache_stats lock/OSError & pa_sistolica > pa_diastolica, config.md, rotated log chmod 0600,
           and ancestor symlink validation in _resolve_user_files_dir().
"""

from __future__ import annotations

import atexit as _atexit
import ctypes
from email.utils import format_datetime
from datetime import datetime, timedelta, timezone
import gc
import gzip
import importlib
import io
import json
import os
from pathlib import Path
import stat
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
    _AUDIT_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_AUDIT_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _AUDIT_TMP_DIR.name

from clinsym_for_anki.core import document_parser, http_client, logging_utils, open_access_media, session_manager, ssm_generator, storage
from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.document_parser import ParsingCancelledError, parse_document
from clinsym_for_anki.core.http_client import HttpConnectionError, HttpError, HttpResponse, HttpSession
from clinsym_for_anki.core.llm_client import LLMClient, LLMRequestCancelledError, validate_gemini_model_id
from clinsym_for_anki.core.open_access_media import OpenAccessMediaProvider
from clinsym_for_anki.core.rag_engine import DocumentChunk, LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession
from clinsym_for_anki.core.ssm_generator import GenerationCancelledError, generate_ssm_question_from_cards
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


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
        loadFinished = QtCore.pyqtSignal(bool)

        def __init__(self, parent=None, *args, **kwargs):
            super().__init__(parent)
            self.eval_calls: list[str] = []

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
    fake_hooks.profile_did_open = _HookList()

    fake_theme.theme_manager = MagicMock(night_mode=False)
    fake_utils.openLink = MagicMock()
    fake_utils.askUser = MagicMock(return_value=True)
    fake_utils.showInfo = MagicMock()
    fake_utils.showWarning = MagicMock()
    fake_utils.tooltip = MagicMock()

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    fake_mw = QtWidgets.QMainWindow()
    fake_mw.form = types.SimpleNamespace(menuTools=fake_mw.menuBar().addMenu("Tools"))
    fake_mw._clinsym_tools_menu_added = False
    fake_mw.col = None
    fake_aqt.mw = fake_mw
    fake_aqt.gui_hooks = fake_hooks
    fake_aqt.dialogs = MagicMock()
    fake_aqt.qt = fake_qt
    fake_aqt.utils = fake_utils
    fake_aqt.theme = fake_theme
    fake_aqt.webview = fake_webview

    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


def _make_sample_card() -> ExtractedCard:
    return ExtractedCard(
        cid=101,
        nid=201,
        deck_name="Cardiologia::STEMI",
        model_name="Basic",
        tags=["cardio", "stemi"],
        front_text="Dolore toracico acuto con sopraslivellamento ST in V1-V4",
        back_text="Infarto miocardico acuto con sopraslivellamento ST (STEMI) anteriore: PCI primaria urgente.",
        extra_text="Troponina elevata, DAPT + anticoagulazione.",
        cloze_targets=["STEMI anteriore"],
        full_text="Dolore toracico acuto con sopraslivellamento ST in V1-V4 -> STEMI anteriore, PCI primaria.",
        topic_hint="STEMI anteriore",
    )


def _make_valid_ssm_payload(*, correct_count: int = 1, pa_sys: int = 128, pa_dia: int = 78) -> dict:
    opts = []
    for i, lbl in enumerate(["Opzione alfa", "Opzione beta", "Opzione gamma", "Opzione delta", "Opzione epsilon"]):
        opts.append(
            {
                "testo": lbl,
                "corretta": i < correct_count,
                "spiegazione": f"Spiegazione dettagliata per {lbl}.",
            }
        )
    return {
        "question_category": "therapy",
        "titolo_breve": "Gestione acuta",
        "specialita": "Cardiologia",
        "argomento": "Sindrome coronarica acuta",
        "paziente": {
            "eta": 62,
            "sesso": "M",
            "reparto": "Pronto Soccorso",
            "codice_triage": "Rosso",
            "motivo_ingresso": "Dolore toracico oppressivo da 45 minuti",
            "aspetto_generale": "Paziente sofferente e diaforetico",
            "postura_decubito": "Semiseduto",
            "stato_coscienza": "Vigile",
            "colorito_cute": "Pallido",
        },
        "parametri_vitali": {
            "pa_sistolica": pa_sys,
            "pa_diastolica": pa_dia,
            "fc": 102,
            "fr": 22,
            "spo2": 95,
            "tc": 36.7,
            "gcs": 15,
            "ritmo_polso": "Regolare",
            "ossigenoterapia_ingresso": "aria ambiente",
        },
        "presentazione_e_anamnesi": (
            "Uomo di 62 anni giunge in Pronto Soccorso per dolore toracico oppressivo retrosternale "
            "insorto a riposo da 45 minuti, irradiato al braccio sinistro, associato a sudorazione fredda."
        ),
        "esame_obiettivo": "Toni cardiaci ritmici, tachicardici; murmure vescicolare normotrasmesso.",
        "esami_effettuati": [],
        "domanda": "Qual e l'intervento terapeutico prioritario in questo paziente?",
        "opzioni": opts,
        "spiegazione_generale": "La riperfusione coronarica meccanica primaria e il trattamento di scelta.",
        "perle_cliniche": ["Valutare ECG entro 10 minuti"],
        "indizi_chiave": ["Sopraslivellamento ST anteriore"],
    }


def _count_widget_in_layout(layout, target_widget) -> int:
    total = 0
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is None:
            continue
        if item.widget() is target_widget:
            total += 1
        sub_layout = item.layout()
        if sub_layout is not None:
            total += _count_widget_in_layout(sub_layout, target_widget)
    return total


class TestRobustnessAuditFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # CRIT-01: Profile switch resets SERVICES singletons + media.close()
    # ------------------------------------------------------------------
    def test_crit01_profile_switch_resets_services_and_media_close(self):
        from clinsym_for_anki.ui import _ServiceRegistry

        reg = _ServiceRegistry()
        reg.ensure_initialized({"gemini_api_key": "AIzaSyCrit01TestKey123456789"})
        old_llm = reg.llm
        old_rag = reg.rag
        old_media = reg.media
        self.assertIsNotNone(old_llm)
        self.assertIsNotNone(old_rag)
        self.assertIsNotNone(old_media)
        self.assertTrue(hasattr(old_media, "close"))
        self.assertFalse(old_llm._session._closed)
        self.assertFalse(old_media._session._closed)

        reg.close_all_windows()
        self.assertTrue(old_llm._session._closed)
        self.assertTrue(old_media._session._closed)
        self.assertIsNone(reg.llm)
        self.assertIsNone(reg.rag)
        self.assertIsNone(reg.media)

        reg.ensure_initialized({"gemini_api_key": "AIzaSyCrit01TestKey123456789"})
        self.assertIsNotNone(reg.llm)
        self.assertIsNotNone(reg.rag)
        self.assertIsNotNone(reg.media)
        self.assertIsNot(reg.llm, old_llm)
        self.assertIsNot(reg.media, old_media)
        self.assertIs(reg.rag.llm, reg.llm)
        self.assertFalse(reg.llm._session._closed)
        self.assertFalse(reg.media._session._closed)
        reg.close_all_windows()

    # ------------------------------------------------------------------
    # MED-01: Strict Gemini model ID validation
    # ------------------------------------------------------------------
    def test_med01_strict_gemini_model_id_validation(self):
        bad_models = [
            "gemini::gemini-2.5-flash/../../v1/other?foo=bar#baz",
            "models/gemini-2.5-flash?key=injected",
            "gemini-2.5-flash#fragment",
            "gemini-2.5-flash/subpath",
            "gemini-2.5..flash",
            "gemini-2.5 flash",
            "gemini::../secrets",
        ]
        for bm in bad_models:
            clean = storage._sanitize_settings({"selected_model": bm})
            self.assertEqual(clean["selected_model"], "", f"Malicious selected_model not rejected: {bm!r}")
            with self.assertRaises(ValueError):
                validate_gemini_model_id(bm)

        self.assertEqual(
            storage._sanitize_settings({"selected_model": "gemini::gemini-2.5-flash"})["selected_model"],
            "gemini::gemini-2.5-flash",
        )
        self.assertEqual(
            storage._sanitize_settings({"selected_model": "models/gemini-2.5-pro"})["selected_model"],
            "gemini::gemini-2.5-pro",
        )
        self.assertEqual(validate_gemini_model_id("gemini::gemini-2.5-flash"), "gemini-2.5-flash")
        self.assertEqual(
            validate_gemini_model_id("gemini::gemini-embedding-001", allow_embedding=True),
            "gemini-embedding-001",
        )
        self.assertEqual(
            validate_gemini_model_id("text-embedding-004", allow_embedding=True),
            "text-embedding-004",
        )

        client = LLMClient(gemini_api_key="AIzaSyMed01TestKey123456789")
        try:
            with patch.object(client._session, "post") as mock_post:
                with self.assertRaises(ValueError):
                    client.chat("gemini::gemini-2.5-flash/../other?x=1", [{"role": "user", "content": "hi"}])
                with self.assertRaises(ValueError):
                    client.embed_texts(["hello"], model="gemini::gemini-embedding-001/../../bad")
                mock_post.assert_not_called()
        finally:
            client.close()

    # ------------------------------------------------------------------
    # MED-02: ssm_generator rejects 0 correct options
    # ------------------------------------------------------------------
    def test_med02_ssm_generator_rejects_zero_correct_options(self):
        llm = MagicMock(spec=LLMClient)
        llm.has_gemini_key = True
        llm.chat_json.return_value = _make_valid_ssm_payload(correct_count=0)
        card = _make_sample_card()
        settings = {
            "ui_language": "it",
            "question_language": "it",
            "gemini_web_search_enabled": False,
            "open_access_media_enabled": False,
            "active_doc_hashes": [],
        }
        with self.assertRaises(ValueError):
            generate_ssm_question_from_cards(
                llm=llm,
                model="gemini::gemini-2.5-flash",
                cards=[card],
                settings=settings,
                source_mode="cards_only",
                question_type="therapy",
                use_open_media=False,
            )

    # ------------------------------------------------------------------
    # MED-03: HttpSession HTTPError.close(), bounded gzip in requests, thread finalizers
    # ------------------------------------------------------------------
    def test_med03_http_client_httperror_close_bounded_gzip_and_thread_finalizer(self):
        # 1. urllib HTTPError always closed (normal error and disallowed redirect error)
        close_calls = {"n": 0}

        class _TrackedHTTPError(HTTPError):
            def read(self, amt=None):
                return b'{"error":"bad request"}'

            def close(self):
                close_calls["n"] += 1

        fake_opener = MagicMock()
        fake_opener.open.side_effect = _TrackedHTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models",
            400,
            "Bad Request",
            hdrs={"Content-Type": "application/json"},
            fp=None,
        )
        sess = HttpSession()
        with patch.object(http_client, "_requests", None), patch.object(
            http_client, "build_opener", return_value=fake_opener
        ):
            resp = sess.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                require_https=True,
                allowed_hosts=("generativelanguage.googleapis.com",),
            )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(close_calls["n"], 1, "urllib HTTPError.close() must be invoked in finally")

        # 2. requests branch bounded gzip decompression stops gzip bomb before exceeding max_bytes
        bomb_plain = b"A" * 200_000
        bomb_gz = gzip.compress(bomb_plain)
        small_plain = b'{"ok":true}'
        small_gz = gzip.compress(small_plain)

        class _FakeRawStream:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)
                self.decode_content_flags: list[bool] = []

            def read(self, amt: int = 65536, decode_content: bool = True) -> bytes:
                self.decode_content_flags.append(decode_content)
                return self._buf.read(amt)

        class _FakeReqResp:
            def __init__(self, gz_payload: bytes, status_code: int = 200):
                self.status_code = status_code
                self.headers = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
                self.url = "https://generativelanguage.googleapis.com/v1beta/models"
                self.raw = _FakeRawStream(gz_payload)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, chunk_size=65536):
                raise AssertionError("iter_content must not bypass bounded gzip decompression when raw is present")

        closed_sessions: list[int] = []

        class _FakeSession:
            def __init__(self):
                self.closed = False
                self._next_payload = bomb_gz

            def request(self, **kwargs):
                return _FakeReqResp(self._next_payload)

            def close(self):
                if not self.closed:
                    self.closed = True
                    closed_sessions.append(1)

        fake_requests_mod = types.SimpleNamespace(
            Session=_FakeSession,
            exceptions=types.SimpleNamespace(ConnectionError=ConnectionError, Timeout=TimeoutError),
        )
        with patch.object(http_client, "_requests", fake_requests_mod):
            req_http = HttpSession()
            with self.assertRaises(HttpError):
                req_http.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    max_bytes=4096,
                    require_https=True,
                )
            # Valid small gzip payload succeeds cleanly
            req_http._tls.session._next_payload = small_gz
            ok_resp = req_http.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                max_bytes=4096,
                require_https=True,
            )
            self.assertEqual(ok_resp.content, small_plain)

            # 3. Ephemeral worker thread session closed via weakref.finalize on thread GC
            before_closed = len(closed_sessions)

            def _worker():
                req_http._get_thread_session()

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=2.0)
            del t
            gc.collect()
            self.assertGreaterEqual(
                len(closed_sessions),
                before_closed + 1,
                "Thread-local requests.Session must be closed when worker thread is garbage-collected",
            )
            req_http.close()

    # ------------------------------------------------------------------
    # MED-04: Thread-safe _bm25_token_cache and _fts_reset_gen in LocalRAGEngine
    # ------------------------------------------------------------------
    def test_med04_rag_bm25_token_cache_and_fts_reset_gen_thread_safety(self):
        with tempfile.TemporaryDirectory() as td:
            llm = LLMClient(gemini_api_key="")
            rag = LocalRAGEngine(llm, cache_dir=Path(td))
            meta = rag.index_file(
                "cardio.txt",
                (
                    "STEMI anteriore richiede coronarografia e PCI primaria urgente entro 90 minuti.\n"
                    "Terapia antiaggregante doppia con aspirina e prasugrel o ticagrelor.\n"
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            dh = str(meta["doc_hash"])
            rag._fts_available = False  # Exercise pure-Python BM25 fallback path

            errors: list[BaseException] = []

            def _reader():
                try:
                    for _ in range(25):
                        rag.retrieve_matching_chunks([dh], "STEMI PCI primaria aspirina", embed_model="bm25_only", top_k=2)
                except BaseException as exc:
                    errors.append(exc)

            def _mutator():
                try:
                    for _ in range(15):
                        with rag._lock:
                            rag._bm25_token_cache.clear()
                            rag._fts_reset_gen += 1
                        time.sleep(0.001)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_reader), threading.Thread(target=_reader), threading.Thread(target=_mutator)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
            self.assertEqual(errors, [], f"Concurrent BM25/FTS reset raised errors: {errors!r}")
            llm.close()

    # ------------------------------------------------------------------
    # MED-05: OpenAccessMediaProvider stop_event + ssm_generator cancellation
    # ------------------------------------------------------------------
    def test_med05_media_stop_event_propagation_and_ssm_cancellation_not_swallowed(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            ev = threading.Event()
            seen_stop_events: list[object] = []

            def _fake_get(url, **kwargs):
                seen_stop_events.append(kwargs.get("stop_event"))
                return HttpResponse(200, json.dumps({"query": {"pages": []}}).encode("utf-8"))

            with patch.object(prov._session, "get", side_effect=_fake_get):
                prov._search_commons("pneumothorax xray", stop_event=ev)
                prov._search_wikipedia_images("Pneumothorax", stop_event=ev)
                prov._search_openi("pneumothorax", stop_event=ev)
            self.assertEqual(len(seen_stop_events), 3)
            self.assertTrue(all(x is ev for x in seen_stop_events))

            # Vision reranker exits promptly when stop_event is set during slow download
            slow_ev = threading.Event()
            release_dl = threading.Event()

            def _slow_dl(url, timeout=5.0, stop_event=None):
                release_dl.wait(timeout=3.0)
                return None

            vis_llm = MagicMock(spec=LLMClient)
            vis_llm.has_gemini_key = True
            scored = [(50.0, {"image_url": "https://upload.wikimedia.org/slow.png", "title": "PA CXR", "meta_blob": "cxr"})]

            def _trigger_stop():
                time.sleep(0.12)
                slow_ev.set()

            t0 = time.monotonic()
            th = threading.Thread(target=_trigger_stop)
            th.start()
            with patch.object(prov, "_download_image_bytes_for_vision", side_effect=_slow_dl):
                used, picked, _rej = prov._vision_rerank_candidates(
                    vis_llm, "gemini::gemini-2.5-pro", scored, "xray", "RX", "pneumonia", False, ("frontal",), "it", stop_event=slow_ev
                )
            elapsed = time.monotonic() - t0
            release_dl.set()
            th.join(timeout=2.0)
            self.assertFalse(used)
            self.assertEqual(picked, [])
            self.assertLess(elapsed, 1.0, "Vision reranker must abort promptly on stop_event instead of waiting on pool shutdown")
            prov.close()

        # ssm_generator must NOT swallow LLMRequestCancelledError in fetch_for_physical_exam
        llm = MagicMock(spec=LLMClient)
        llm.has_gemini_key = True
        llm.chat_json.return_value = _make_valid_ssm_payload(correct_count=1)
        media_mock = MagicMock(spec=OpenAccessMediaProvider)
        media_mock.fetch_all_for_report.return_value = []
        media_mock.fetch_for_physical_exam.side_effect = LLMRequestCancelledError("cancelled during PE media")
        settings = {
            "ui_language": "it",
            "question_language": "it",
            "gemini_web_search_enabled": False,
            "open_access_media_enabled": True,
            "active_doc_hashes": [],
        }
        with self.assertRaises((GenerationCancelledError, LLMRequestCancelledError)):
            generate_ssm_question_from_cards(
                llm=llm,
                model="gemini::gemini-2.5-flash",
                cards=[_make_sample_card()],
                settings=settings,
                media_provider=media_mock,
                source_mode="cards_only",
                use_open_media=True,
            )

    # ------------------------------------------------------------------
    # MED-06: check_status stop_event, worker LLM lock, pdftotext cancel, pool ctx_stop
    # ------------------------------------------------------------------
    def test_med06_check_status_stop_event_worker_locks_pdftotext_cancel_and_pool_ctx_stop(self):
        # 1. check_status respects stop_event immediately
        client = LLMClient(gemini_api_key="AIzaSyMed06TestKey123456789")
        try:
            pre_stop = threading.Event()
            pre_stop.set()
            with patch.object(client._session, "get") as mock_get:
                with self.assertRaises(LLMRequestCancelledError):
                    client.check_status(timeout=3.0, force_refresh=True, stop_event=pre_stop)
                mock_get.assert_not_called()
        finally:
            client.close()

        # 2. All UI workers attach LLM under lock and close it on request_stop
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(qw_mod)
            importlib.reload(sd_mod)
            importlib.reload(src_mod)

            workers = [
                qw_mod._AIProbeWorker(1, {}),
                sd_mod._VerifyWorker(1, {}),
                src_mod._IndexWorker([], MagicMock(), {}),
            ]
            for w in workers:
                fake_llm = MagicMock(spec=LLMClient)
                self.assertTrue(w._attach_llm(fake_llm))
                w.request_stop()
                fake_llm.close.assert_called_once()
                # Attaching after stop_event is set closes immediately and returns False
                fake_llm2 = MagicMock(spec=LLMClient)
                self.assertFalse(w._attach_llm(fake_llm2))
                fake_llm2.close.assert_called_once()

        # 3. pdftotext subprocess terminates promptly on stop_event instead of blocking 30 s
        kill_ev = threading.Event()

        class _BlockingStdout:
            def read(self, _n=65536):
                kill_ev.wait(timeout=5.0)
                return b""

            def close(self):
                pass

        class _DummyStdin:
            def write(self, _b):
                return len(_b)

            def flush(self):
                pass

            def close(self):
                pass

        class _FakeProc:
            def __init__(self):
                self.stdin = _DummyStdin()
                self.stdout = _BlockingStdout()

            def poll(self):
                return 0 if kill_ev.is_set() else None

            def kill(self):
                kill_ev.set()

            def wait(self, timeout=None):
                return 0

        pdf_stop = threading.Event()

        def _fire_pdf_stop():
            time.sleep(0.12)
            pdf_stop.set()

        th = threading.Thread(target=_fire_pdf_stop)
        th.start()
        t0 = time.monotonic()
        with patch.dict(sys.modules, {"fitz": None, "pypdf": None, "PyPDF2": None}), patch.object(
            document_parser, "_resolve_pdftotext_bin", return_value="/usr/bin/pdftotext"
        ), patch("subprocess.Popen", return_value=_FakeProc()):
            with self.assertRaises(ParsingCancelledError):
                parse_document("slow.pdf", b"%PDF-1.4\n%%EOF\n", stop_event=pdf_stop)
        elapsed = time.monotonic() - t0
        th.join(timeout=2.0)
        self.assertTrue(kill_ev.is_set(), "pdftotext watcher must kill stalled subprocess when stop_event fires")
        self.assertLess(elapsed, 1.5)

        # 4. ssm_generator parallel web+RAG pool cancels ctx_stop on exit
        captured_stops: list[threading.Event] = []
        outer_stop = threading.Event()

        def _fake_web(*args, **kwargs):
            st_ev = kwargs.get("stop_event")
            if st_ev is not None:
                captured_stops.append(st_ev)
            outer_stop.set()
            time.sleep(0.05)
            return ({"topic_query": "STEMI", "core_concept": "STEMI", "english_guideline_query": "STEMI"}, "", [])

        rag_mock = MagicMock()

        def _fake_rag(**kwargs):
            st_ev = kwargs.get("stop_event")
            if st_ev is not None:
                captured_stops.append(st_ev)
            time.sleep(0.1)
            return []

        rag_mock.retrieve_matching_chunks.side_effect = _fake_rag
        llm_mock = MagicMock(spec=LLMClient)
        llm_mock.has_gemini_key = True
        with patch.object(ssm_generator, "analyze_and_search_clinical_context", side_effect=_fake_web):
            with self.assertRaises(GenerationCancelledError):
                generate_ssm_question_from_cards(
                    llm=llm_mock,
                    model="gemini::gemini-2.5-flash",
                    cards=[_make_sample_card()],
                    settings={
                        "ui_language": "it",
                        "question_language": "it",
                        "gemini_web_search_enabled": True,
                        "open_access_media_enabled": False,
                        "active_doc_hashes": ["a" * 32],
                    },
                    rag_engine=rag_mock,
                    source_mode="hybrid",
                    stop_event=outer_stop,
                )
        self.assertTrue(captured_stops)
        self.assertTrue(all(ev.is_set() for ev in captured_stops), "ctx_stop must be set when parallel pool exits")

    # ------------------------------------------------------------------
    # MED-07: SourcesDialog adds btn_upload exactly once across all scales
    # ------------------------------------------------------------------
    def test_med07_sources_dialog_btn_upload_added_once_across_all_scales(self):
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, _patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(src_mod)

            for scale in ("normal", "large", "xlarge"):
                storage.save_settings({"ui_scale": scale, "ui_language": "it"})
                dlg = src_mod.SourcesDialog()
                try:
                    cnt = _count_widget_in_layout(dlg.layout(), dlg.btn_upload)
                    self.assertEqual(
                        cnt,
                        1,
                        f"MED-07: btn_upload must appear exactly once in layouts for ui_scale={scale!r}, got {cnt}",
                    )
                finally:
                    dlg.close()
                    dlg.deleteLater()

    # ------------------------------------------------------------------
    # MED-08: SettingsDialog patch save + OSError handling in UI dialogs
    # ------------------------------------------------------------------
    def test_med08_settings_and_sources_oserror_handling_and_patch_merge(self):
        mods, _fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, _patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(sd_mod)
            importlib.reload(src_mod)

            storage.save_settings({"ui_language": "it", "active_doc_hashes": []})
            dlg = sd_mod.SettingsDialog()
            try:
                # Simulate external update to active_doc_hashes while dialog is open
                doc_h = "a" * 32
                storage.update_settings({"active_doc_hashes": [doc_h]})
                dlg._on_save()
                after = storage.load_settings()
                self.assertEqual(
                    after["active_doc_hashes"],
                    [doc_h],
                    "MED-08: SettingsDialog._on_save must patch only its own fields via update_settings",
                )

                # OSError during save shows warning and does not raise
                fake_utils.showWarning.reset_mock()
                with patch.object(sd_mod, "update_settings", side_effect=OSError("disk full")):
                    dlg._on_save()
                fake_utils.showWarning.assert_called_once()
            finally:
                dlg.close()
                dlg.deleteLater()

            # SourcesDialog handles OSError cleanly in toggle handler
            src_dlg = src_mod.SourcesDialog()
            try:
                fake_utils.showWarning.reset_mock()
                with patch.object(src_mod, "update_settings", side_effect=OSError("read-only fs")):
                    src_dlg._on_doc_toggled("b" * 32, True)
                fake_utils.showWarning.assert_called_once()
            finally:
                src_dlg.close()
                src_dlg.deleteLater()

    # ------------------------------------------------------------------
    # MED-09: Windows DPAPI failure refuses plaintext + QBankSession.save logs OSError
    # ------------------------------------------------------------------
    def test_med09_windows_dpapi_failure_refuses_plaintext_and_session_save_logs_oserror(self):
        with tempfile.TemporaryDirectory() as td, _patch_storage_dirs(Path(td)):
            secret_key = "AIzaSyWindowsSecretKey1234567890"
            with patch.object(storage, "_is_windows", return_value=True), patch.object(
                storage, "_dpapi_protect", side_effect=OSError("CryptProtectData failed")
            ):
                with self.assertRaises(OSError):
                    storage.save_settings({"gemini_api_key": secret_key})
            if storage.SETTINGS_FILE.exists():
                self.assertNotIn(secret_key, storage.SETTINGS_FILE.read_text(encoding="utf-8"))

        sess = QBankSession.create_from_cards(
            [_make_sample_card()],
            title="Test",
            settings={"ui_language": "it"},
        )
        with patch.object(session_manager, "save_session_snapshot", side_effect=OSError("ENOSPC")), patch.object(
            session_manager, "log_exception"
        ) as mock_log:
            sess.save(raise_on_io_error=False)
            mock_log.assert_called_once()

    # ------------------------------------------------------------------
    # LOW-01..LOW-05: Window cleanup, footer JS patch, shortcut refresh, Retry-After & fail-fast closed session
    # ------------------------------------------------------------------
    def test_low01_to_low05_window_cleanup_js_footer_shortcut_retry_after_and_closed_session(self):
        # LOW-02: JS footer button id & patchAiStatus update
        self.assertIn('data-focus-id="btn-next-q-footer"', QBANK_SCRIPT_JS)
        self.assertIn("btn-next-q-footer", QBANK_SCRIPT_JS[QBANK_SCRIPT_JS.index("patchAiStatus") : QBANK_SCRIPT_JS.index("patchOptionState")])

        # LOW-04 & LOW-05: fail-fast on closed session, last_finish_reason on SAFETY, HTTP-date Retry-After
        c_closed = LLMClient(gemini_api_key="AIzaSyLow05TestKey1234567890")
        c_closed.close()
        t0 = time.monotonic()
        with self.assertRaises(HttpConnectionError):
            c_closed.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hi"}])
        self.assertLess(time.monotonic() - t0, 0.5, "LOW-05: Closed session must fail fast without retrying")

        c_safe = LLMClient(gemini_api_key="AIzaSyLow04TestKey1234567890")
        try:
            safety_body = json.dumps({"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}).encode("utf-8")
            with patch.object(c_safe._session, "post", return_value=HttpResponse(200, safety_body)):
                with self.assertRaises(RuntimeError):
                    c_safe.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}])
            self.assertEqual(c_safe.last_finish_reason, "SAFETY")

            future_dt = datetime.now(timezone.utc) + timedelta(seconds=2)
            ra_date = format_datetime(future_dt, usegmt=True)
            ok_body = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}]}).encode("utf-8")
            sleeps: list[float] = []
            with patch.object(
                c_safe._session,
                "post",
                side_effect=[
                    HttpResponse(429, b"rate limited", headers={"Retry-After": ra_date}),
                    HttpResponse(200, ok_body),
                ],
            ), patch.object(c_safe, "_sleep_interruptible", side_effect=lambda d, _s=None: sleeps.append(d)):
                out = c_safe.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hello"}])
            self.assertEqual(out, "OK")
            self.assertEqual(len(sleeps), 1)
            self.assertGreaterEqual(sleeps[0], 0.5)
            self.assertLessEqual(sleeps[0], 4.0)
        finally:
            c_safe.close()

        # LOW-01 & LOW-03: WA_DeleteOnClose + loadFinished disconnect + Browser shortcut live refresh
        mods, fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, _patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            from PyQt6 import QtWidgets

            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            bi_mod = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(qw_mod)
            importlib.reload(bi_mod)

            storage.save_settings({"ui_language": "it", "browser_shortcut": "Ctrl+Shift+K"})
            sess = QBankSession.create_from_cards([_make_sample_card()], title="Test", settings={"ui_language": "en"})
            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                win = qw_mod.ClinSymQBankWindow(sess)
                self.assertEqual(sess.ui_language, "it", "LOW-08: ClinSymQBankWindow must sync session.ui_language")
                wa = getattr(fake_aqt.qt.Qt, "WidgetAttribute", fake_aqt.qt.Qt)
                self.assertTrue(win.testAttribute(wa.WA_DeleteOnClose))
                win.close()

            # LOW-03: refresh_browser_buttons updates existing browser menu action shortcut
            browser = QtWidgets.QMainWindow()
            browser.form = types.SimpleNamespace(menubar=browser.menuBar())
            bi_mod.on_browser_menus_did_init(browser)
            storage.update_settings({"browser_shortcut": "Ctrl+Alt+Q"})
            bi_mod.refresh_browser_buttons()
            a_sess = bi_mod._BROWSER_MENU_ACTIONS[-1][0]()
            self.assertEqual(a_sess.shortcut().toString().lower(), "ctrl+alt+q")
            browser.close()
            browser.deleteLater()

    # ------------------------------------------------------------------
    # LOW-06..LOW-11: Typed WinDLL, DOCX caps/nested tables, /Encrypt regex, open session deletion,
    #                 vitals PA invariant, config.md, rotated log chmod, ancestor symlink rejection
    # ------------------------------------------------------------------
    def test_low06_to_low11_remaining_robustness_fixes(self):
        # LOW-06: _get_dpapi_dlls uses isolated ctypes.WinDLL with explicit argtypes/restype
        fake_crypt = MagicMock()
        fake_kernel = MagicMock()
        with patch.object(ctypes, "WinDLL", create=True, side_effect=[fake_crypt, fake_kernel]) as mock_windll:
            c32, k32 = storage._get_dpapi_dlls()
        self.assertIs(c32, fake_crypt)
        self.assertIs(k32, fake_kernel)
        self.assertEqual(mock_windll.call_count, 2)
        self.assertIs(fake_kernel.LocalFree.restype, ctypes.c_void_p)
        self.assertEqual(fake_kernel.LocalFree.argtypes, [ctypes.c_void_p])
        self.assertIs(fake_crypt.CryptProtectData.restype, ctypes.c_int)
        self.assertIs(fake_crypt.CryptUnprotectData.restype, ctypes.c_int)

        # LOW-07: DOCX nested table deduplication + MAX_EXTRACTED_CHARS cap + PDF /Encrypt regex
        docx_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>OuterCell</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>NestedCellUnique</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
            "</w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>" + ("X" * 1200) + "</w:t></w:r></w:p>"
            "</w:body></w:document>"
        )
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w") as zf:
            zf.writestr("word/document.xml", docx_xml.encode("utf-8"))
        docx_bytes = bio.getvalue()
        parsed_docx = parse_document("nested.docx", docx_bytes)
        joined = "\n".join(p.text for p in parsed_docx.pages)
        self.assertEqual(joined.count("NestedCellUnique"), 1, "LOW-07: Nested table text must not be duplicated")

        with patch.object(document_parser, "MAX_EXTRACTED_CHARS", 250):
            capped_docx = parse_document("capped.docx", docx_bytes)
        self.assertLessEqual(sum(len(p.text) for p in capped_docx.pages), 260)

        # PDF /Encrypt regex: ignores /EncryptMetadata false positive, rejects real /Encrypt 2 0 R
        false_pos_pdf = b"%PDF-1.4\n1 0 obj\n<< /EncryptMetadata false >>\nstream\nBT (Clinical text ok) Tj ET\nendstream\n%%EOF"
        pages_fp = document_parser._extract_pdf_text_pure_python(false_pos_pdf)
        self.assertIsInstance(pages_fp, list)
        with self.assertRaises(ValueError):
            document_parser._extract_pdf_text_pure_python(b"%PDF-1.5\n<< /Encrypt 2 0 R >>\n%%EOF")

        # LOW-08: Deleting open session marks _deleted_from_disk and prevents closeEvent from re-saving
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, _patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(qw_mod)
            importlib.reload(hd_mod)

            storage.save_settings({"ui_language": "fr"})
            sess = QBankSession.create_from_cards([_make_sample_card()], title="Cardio", settings={"ui_language": "fr"})
            sess.append_next_question_slot()
            sess.save()
            loaded_sess = QBankSession.load(sess.session_id)
            self.assertIsNotNone(loaded_sess)
            self.assertEqual(loaded_sess.ui_language, "fr")

            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                win = qw_mod.ClinSymQBankWindow(loaded_sess)
                dlg = hd_mod.HistoryDialog()
                dlg._delete_session(loaded_sess.session_id, "Cardio")
                self.assertTrue(win._deleted_from_disk)
                self.assertFalse(storage.session_snapshot_exists(loaded_sess.session_id))
                dlg.close()
                dlg.deleteLater()

                # Also verify SettingsDialog._clear_sessions() closes open QBank window without re-saving
                sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
                importlib.reload(sd_mod)
                sess2 = QBankSession.create_from_cards([_make_sample_card()], title="Neuro", settings={"ui_language": "fr"})
                sess2.append_next_question_slot()
                sess2.save()
                win2 = qw_mod.ClinSymQBankWindow(sess2)
                sdlg = sd_mod.SettingsDialog()
                sdlg._clear_sessions()
                self.assertTrue(win2._deleted_from_disk)
                self.assertFalse(storage.session_snapshot_exists(sess2.session_id))
                sdlg.close()
                sdlg.deleteLater()
                ui_mod.SERVICES.close_all_windows()

        # LOW-09: get_cache_stats tolerates OSError + pa_sistolica > pa_diastolica invariant
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            with patch.object(Path, "iterdir", side_effect=OSError("evicted")):
                stats = prov.get_cache_stats()
            self.assertEqual(stats["cached_images"], 0)
            prov.close()

        llm_inv = MagicMock(spec=LLMClient)
        llm_inv.has_gemini_key = True
        llm_inv.chat_json.return_value = _make_valid_ssm_payload(correct_count=1, pa_sys=75, pa_dia=115)
        q_out = generate_ssm_question_from_cards(
            llm=llm_inv,
            model="gemini::gemini-2.5-flash",
            cards=[_make_sample_card()],
            settings={
                "ui_language": "it",
                "question_language": "it",
                "gemini_web_search_enabled": False,
                "open_access_media_enabled": False,
                "active_doc_hashes": [],
            },
            source_mode="cards_only",
            use_open_media=False,
        )
        self.assertGreater(q_out["parametri_vitali"]["pa_sistolica"], q_out["parametri_vitali"]["pa_diastolica"])

        # LOW-11: config.md documents single_key_shortcuts
        cfg_md = (ROOT / "clinsym_for_anki" / "config.md").read_text(encoding="utf-8")
        self.assertIn("single_key_shortcuts", cfg_md)

        # LOW-11: rotated log file restricted to 0600 on POSIX
        if os.name == "posix":
            with tempfile.TemporaryDirectory() as td:
                log_f = Path(td) / "test.log"
                handler = logging_utils._PrivateRotatingFileHandler(str(log_f), maxBytes=64, backupCount=2, encoding="utf-8")
                try:
                    log_f.write_text("x" * 100, encoding="utf-8")
                    os.chmod(log_f, 0o644)
                    handler.doRollover()
                    rotated = Path(f"{log_f}.1")
                    self.assertTrue(rotated.is_file())
                    self.assertEqual(stat.S_IMODE(rotated.stat().st_mode), 0o600)
                    self.assertEqual(stat.S_IMODE(log_f.stat().st_mode), 0o600)
                finally:
                    handler.close()

        # LOW-11: _resolve_user_files_dir rejects user-created ancestor symlinks while allowing real temp dir
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            real_sub = td_path / "real_dir"
            real_sub.mkdir()
            link_dir = td_path / "link_dir"
            link_dir.symlink_to(real_sub)
            with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(link_dir / "nested")}):
                self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")
            with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_sub / "nested")}):
                self.assertEqual(storage._resolve_user_files_dir(), real_sub / "nested")


if __name__ == "__main__":
    unittest.main()
