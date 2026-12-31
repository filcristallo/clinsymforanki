"""
TDD regression suite for Batch 2 Session 2 (MEDIO) audit findings:
- AUD-031: RAG medical tokenization (IL-6, K+, Hepatitis B/C, Vitamin D, Type 1/2), cloze priority & n_uq alignment
- AUD-032: RAG flat array('f') + memoryview embeddings, fast dot product, and BM25 token counter cache
- AUD-033: Open-Access Media short-stem word boundaries, _DATA_URI_MEM_CACHE LRU byte cap & cleanup, _ABANDONED_THREADS discard
- AUD-034: SSM spoiler guard across all question categories (therapy/workup/mechanism) & strict >=4 options / <=1 correct validation
- AUD-035: LLMClient finishReason=MAX_TOKENS notice, readable promptFeedback.blockReason, bounded chat_json repair, safe extract_json_safely
- AUD-036: Guideline prompt precedence by source_mode (cards_rag / cards_only) & web_grounding_status metadata + UI notice
- AUD-037: RAG chunking per-line chapters, clinical abbreviations, DOCX table header repeat, .txt/.md MAX_EXTRACTED_CHARS, per-font PDF CMap
- AUD-038: Unified clinical vitals thresholds (visuals/patient_svg/qbank_template), EGA no-fabrication & kPa->mmHg, physiological clamping
- AUD-039: SERVICES.notify_settings_changed(ai_changed=False) skips unnecessary _probe_ai_status() calls
- AUD-040: pick_next_card_seed() avoids unrelated same-deck pairing and selects related companions via rng
"""

from __future__ import annotations

import atexit as _atexit
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tracemalloc
import types
import unittest
from unittest.mock import MagicMock, patch
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _BATCH2_P2_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_BATCH2_P2_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _BATCH2_P2_TMP_DIR.name

from clinsym_for_anki.core import (
    card_extractor,
    clinical_guidelines,
    document_parser,
    i18n,
    llm_client,
    open_access_media,
    patient_svg,
    rag_engine,
    ssm_generator,
    storage,
    visuals,
)
from clinsym_for_anki.core.card_extractor import ExtractedCard, pick_next_card_seed
from clinsym_for_anki.core.http_client import HttpResponse
from clinsym_for_anki.core.llm_client import LLMClient, extract_json_safely
from clinsym_for_anki.core.open_access_media import OpenAccessMediaProvider, media_to_data_uri
from clinsym_for_anki.core.rag_engine import (
    DocumentChunk,
    LocalRAGEngine,
    _dot,
    _load_embeddings_bin,
    _save_embeddings_bin,
    _tokenize_medical,
    chunk_parsed_document,
)
from clinsym_for_anki.core.visuals import compute_stability_label, render_ega_svg
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


def _make_valid_png(min_size: int = 1200, seed_byte: int = 0x41) -> bytes:
    """Create a valid PNG byte payload >= 500 bytes for media_to_data_uri()."""
    header = b"\x89PNG\r\n\x1a\n"
    pad = bytes([seed_byte & 0xFF]) * max(min_size - len(header), 512)
    return header + pad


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
    fake_aqt.dialogs = MagicMock()
    fake_aqt.gui_hooks = fake_hooks
    fake_aqt.utils = fake_utils
    fake_aqt.theme = fake_theme
    fake_aqt.qt = fake_qt
    fake_aqt.webview = fake_webview

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


def _base_valid_mcq_payload(
    *,
    question_category: str = "diagnosis",
    options: list[dict] | None = None,
    attending_tip: str = "Valuta i parametri clinici chiave.",
    key_clues: list[str] | None = None,
    referto: str = "Quadro obiettivo compatibile con la presentazione.",
    vitals: dict | None = None,
) -> dict:
    return {
        "titolo_catalogo": "Quadro clinico acuto in valutazione",
        "specialita": "Medicina Interna",
        "question_category": question_category,
        "paziente": {
            "iniziali": "Sig. A.B.",
            "eta": 62,
            "sesso": "M",
            "peso_kg": 78,
            "altezza_cm": 175,
            "reparto": "Pronto Soccorso",
            "codice_triage": "Giallo",
            "motivo_ingresso": "Dispnea acuta ingravescente",
            "aspetto_generale": "Paziente vigile ma tachipnoico.",
            "postura_decubito": "Semiseduto",
            "stato_coscienza": "Vigile e orientato",
            "colorito_cute": "Pallido",
        },
        "parametri_vitali": vitals
        or {
            "pa_sistolica": 135,
            "pa_diastolica": 84,
            "fc": 102,
            "ritmo_polso": "Regolare",
            "fr": 22,
            "spo2": 93,
            "ossigenoterapia_ingresso": "aria ambiente",
            "tc": 37.0,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": "Uomo di 62 anni giunge in Pronto Soccorso per dispnea ingravescente e ortopnea da 24 ore.",
        "esame_obiettivo": "Rantoli crepitanti bibasali ed edemi declivi bilaterali.",
        "key_clues": key_clues if key_clues is not None else ["dispnea ingravescente", "rantoli crepitanti bibasali"],
        "attending_tip": attending_tip,
        "esami_effettuati": [
            {
                "titolo_esame": "Valutazione clinico-strumentale",
                "unita_operativa": "Medicina d'Urgenza",
                "categoria": "Laboratorio",
                "valori_tabella": [],
                "referto_descrittivo": referto,
                "tipo_grafico": "none",
                "media_modality": "none",
                "media_query_en": "",
                "desired_views": [],
                "dati_grafico": {},
            }
        ],
        "domanda": "Qual e l'intervento piu appropriato?",
        "opzioni": options
        if options is not None
        else [
            {"testo": "Furosemide 40 mg EV", "corretta": True, "spiegazione": "Diuretico dell'ansa di prima linea."},
            {"testo": "Propranololo ad alte dosi", "corretta": False, "spiegazione": "Controindicato in congestione acuta."},
            {"testo": "Amoxicillina orale", "corretta": False, "spiegazione": "Non indicata senza evidenza infettiva."},
            {"testo": "Atropina endovenosa", "corretta": False, "spiegazione": "Il paziente e tachicardico."},
            {"testo": "Salbutamolo nebulizzato", "corretta": False, "spiegazione": "Non risolve il sovraccarico volemico."},
        ],
        "sintesi_diagnostico_terapeutica": "Gestione guidata dal profilo clinico e dalle linee guida.",
        "perla_clinica": "Monitorare diuresi ed elettroliti.",
        "collegamento_flashcard": "Riprende il concetto chiave della flashcard.",
        "spiegazione_fonti_integrata": "",
    }


def _build_two_font_cmap_pdf() -> bytes:
    """Build a minimal valid PDF with two fonts (/F1, /F2) mapping <0001> to 'A' and 'B' respectively."""
    cmap_f1 = (
        b"begincmap\n"
        b"1 beginbfchar\n"
        b"<0001> <0041>\n"
        b"<0002> <0043>\n"
        b"endbfchar\n"
        b"endcmap\n"
    )
    cmap_f2 = (
        b"begincmap\n"
        b"1 beginbfchar\n"
        b"<0001> <0042>\n"
        b"<0002> <0044>\n"
        b"endbfchar\n"
        b"endcmap\n"
    )
    content = b"BT\n/F1 12 Tf\n<00010002> Tj\n/F2 12 Tf\n<00010002> Tj\nET\n"

    c1_z = zlib.compress(cmap_f1)
    c2_z = zlib.compress(cmap_f2)
    ct_z = zlib.compress(content)

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 8 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /FontOne /ToUnicode 6 0 R >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /FontTwo /ToUnicode 7 0 R >>\nendobj\n",
        b"6 0 obj\n<< /Length " + str(len(c1_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + c1_z + b"\nendstream\nendobj\n",
        b"7 0 obj\n<< /Length " + str(len(c2_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + c2_z + b"\nendstream\nendobj\n",
        b"8 0 obj\n<< /Length " + str(len(ct_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + ct_z + b"\nendstream\nendobj\n",
    ]
    return b"%PDF-1.4\n" + b"".join(objs) + b"%%EOF\n"


def _build_large_table_docx_bytes(num_rows: int = 35) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    header = (
        "<w:tr>"
        "<w:tc><w:p><w:r><w:t>Farmaco</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Meccanismo</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Indicazione Clinica</w:t></w:r></w:p></w:tc>"
        "</w:tr>"
    )
    rows = [header]
    for i in range(1, num_rows + 1):
        rows.append(
            "<w:tr>"
            f"<w:tc><w:p><w:r><w:t>AgenteClinico{i:02d}</w:t></w:r></w:p></w:tc>"
            f"<w:tc><w:p><w:r><w:t>Inibizione selettiva recettoriale pathway {i:02d} con emivita prolungata</w:t></w:r></w:p></w:tc>"
            f"<w:tc><w:p><w:r><w:t>Trattamento mirato della sindrome metabolica stadio {i:02d}</w:t></w:r></w:p></w:tc>"
            "</w:tr>"
        )
    xml_doc = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>'
        f"<w:tbl>{''.join(rows)}</w:tbl>"
        f"</w:body></w:document>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_doc)
    return buf.getvalue()


class TestBatch2AuditFixesPart2(unittest.TestCase):
    # ------------------------------------------------------------------
    # AUD-031: RAG medical tokenization, cloze priority & n_uq alignment
    # ------------------------------------------------------------------
    def test_aud031_rag_medical_tokenization_cloze_priority_and_query_alignment(self):
        # 1. Medical symbols & discriminants must survive tokenization
        toks_il6 = _tokenize_medical("IL-6")
        self.assertTrue(any("il-6" in t for t in toks_il6), f"AUD-031: IL-6 lost in tokenization: {toks_il6}")

        toks_k = _tokenize_medical("K+")
        self.assertTrue(any("k+" in t for t in toks_k), f"AUD-031: K+ lost in tokenization: {toks_k}")

        toks_hepb = _tokenize_medical("Epatite B")
        toks_hepc = _tokenize_medical("Epatite C")
        self.assertNotEqual(toks_hepb, toks_hepc, "AUD-031: Epatite B and Epatite C collapsed to identical tokens")

        toks_vitd = _tokenize_medical("Vitamina D")
        toks_vitk = _tokenize_medical("Vitamina K")
        self.assertNotEqual(toks_vitd, toks_vitk, "AUD-031: Vitamina D and Vitamina K collapsed to identical tokens")

        toks_dm1 = _tokenize_medical("Diabete tipo 1")
        toks_dm2 = _tokenize_medical("Diabete tipo 2")
        self.assertNotEqual(toks_dm1, toks_dm2, "AUD-031: Diabete tipo 1 and tipo 2 collapsed to identical tokens")

        # 2. End-to-end FTS5 retrieval for IL-6, K+, Epatite B vs C, and >22-token query with tail target
        with tempfile.TemporaryDirectory() as td:
            llm = MagicMock(spec=LLMClient)
            llm.has_gemini_key = False
            rag = LocalRAGEngine(llm_client=llm, cache_dir=Path(td) / "rag")

            m_il6 = rag.index_file(
                "cytokines.md",
                (
                    "# Citochine\n\n"
                    "La tempesta citochinica comporta un marcato incremento di IL-6 sierica con attivazione "
                    "della proteina C reattiva epatica e risposta infiammatoria sistemica grave."
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            m_k = rag.index_file(
                "electrolytes.md",
                (
                    "# Elettroliti\n\n"
                    "Nell'iperkaliemia grave con K+ 6.5 mEq/L compaiono onde T appuntite a tenda all'ECG "
                    "e risulta indicato gluconato di calcio endovenoso per stabilizzare la membrana."
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            m_hepb = rag.index_file(
                "hep_b.md",
                (
                    "# Epatologia B\n\n"
                    "Epatite B cronica attiva con HBsAg positivo, HBV-DNA elevato e indicazione a terapia "
                    "antivirale con entecavir o tenofovir secondo le linee guida EASL."
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            m_hepc = rag.index_file(
                "hep_c.md",
                (
                    "# Epatologia C\n\n"
                    "Epatite C cronica con HCV-RNA rilevabile trattata con antivirali ad azione diretta "
                    "pangenotipici quali sofosbuvir e velpatasvir per dodici settimane."
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            m_pheo = rag.index_file(
                "endocrino.md",
                (
                    "# Surrene\n\n"
                    "Il feocromocitoma viene diagnosticato tramite il dosaggio delle metanefrine libere "
                    "plasmatiche o urinarie delle 24 ore prima del blocco alfa-adrenergico."
                ).encode("utf-8"),
                embed_model="bm25_only",
            )
            all_hashes = [m_il6["doc_hash"], m_k["doc_hash"], m_hepb["doc_hash"], m_hepc["doc_hash"], m_pheo["doc_hash"]]

            hits_il6 = rag.retrieve_matching_chunks(all_hashes, "IL-6", embed_model="bm25_only", strict_threshold=True)
            self.assertEqual(len(hits_il6), 1, "AUD-031: IL-6 must match under strict_threshold=True")
            self.assertEqual(hits_il6[0].source_file, "cytokines.md")

            hits_k = rag.retrieve_matching_chunks(all_hashes, "K+", embed_model="bm25_only", strict_threshold=True)
            self.assertEqual(len(hits_k), 1, "AUD-031: K+ must match under strict_threshold=True")
            self.assertEqual(hits_k[0].source_file, "electrolytes.md")

            hits_hepb = rag.retrieve_matching_chunks(
                [m_hepb["doc_hash"], m_hepc["doc_hash"]],
                "Epatite B",
                embed_model="bm25_only",
                top_k=1,
                strict_threshold=True,
            )
            self.assertEqual(len(hits_hepb), 1)
            self.assertEqual(hits_hepb[0].source_file, "hep_b.md", "AUD-031: Epatite B must rank above Epatite C")

            long_filler = " ".join(f"sintomo{i:02d}" for i in range(1, 23))
            long_query = f"{long_filler} feocromocitoma metanefrine"
            hits_long = rag.retrieve_matching_chunks(all_hashes, long_query, embed_model="bm25_only", strict_threshold=True)
            self.assertTrue(
                any(h.source_file == "endocrino.md" for h in hits_long),
                "AUD-031: long query (>18 tokens) with clinical target at tail must still hit under strict_threshold=True",
            )

        # 3. ssm_generator puts cloze_targets FIRST in initial_rag_query
        captured_queries: list[str] = []
        fake_rag = MagicMock(spec=LocalRAGEngine)
        fake_rag.retrieve_matching_chunks.side_effect = lambda **kw: (captured_queries.append(kw["query"]) or [])
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = False
        fake_llm.chat_json.return_value = _base_valid_mcq_payload()
        card = ExtractedCard(
            cid=1,
            nid=10,
            deck_name="Endocrino",
            model_name="Cloze",
            tags=["Endocrino::Surrene"],
            front_text="Crisi ipertensive parossistiche con cefalea e sudorazione",
            back_text="Dosare metanefrine plasmatiche",
            full_text="Crisi ipertensive parossistiche",
            cloze_targets=["feocromocitoma", "metanefrine"],
            topic_hint="Ipertensione secondaria parossistica",
        )
        ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu", "active_doc_hashes": ["a" * 32]},
            rag_engine=fake_rag,
            source_mode="cards_rag",
            use_open_media=False,
        )
        self.assertTrue(captured_queries)
        self.assertTrue(
            captured_queries[0].lower().startswith("feocromocitoma"),
            f"AUD-031: cloze_targets must be prepended to RAG query, got: {captured_queries[0]!r}",
        )

    # ------------------------------------------------------------------
    # AUD-032: RAG flat array('f') + memoryview, fast dot, BM25 token cache
    # ------------------------------------------------------------------
    def test_aud032_rag_flat_embeddings_memory_dot_and_bm25_cache(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "embeddings.bin"
            count, dim = 200, 768
            vectors = [[float(((i + j) % 17) - 8) / 10.0 for j in range(dim)] for i in range(count)]
            saved_dim = _save_embeddings_bin(bin_path, vectors)
            self.assertEqual(saved_dim, dim)
            disk_bytes = bin_path.stat().st_size

            tracemalloc.start()
            try:
                snap_before = tracemalloc.take_snapshot()
                loaded = _load_embeddings_bin(bin_path, count, dim)
                snap_after = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()

            self.assertNotIsInstance(loaded, list, "AUD-032: _load_embeddings_bin should return compact flat container, not list[list[float]]")
            self.assertEqual(len(loaded), count)
            self.assertTrue(bool(loaded))
            self.assertEqual(len(loaded[0]), dim)
            self.assertIsInstance(loaded[0], memoryview)

            diff_bytes = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno") if s.size_diff > 0)
            self.assertLess(
                diff_bytes,
                disk_bytes * 3,
                f"AUD-032: RAM usage {diff_bytes}B too high vs {disk_bytes}B binary (expected < 3x)",
            )

            qv = [float((j % 5) - 2) / 10.0 for j in range(dim)]
            expected_dot = sum(float(a) * float(b) for a, b in zip(vectors[7], qv))
            self.assertAlmostEqual(_dot(loaded[7], qv), expected_dot, places=4)

            # BM25 token cache avoids re-tokenizing chunks across queries
            chunks = [
                DocumentChunk(
                    chunk_id=f"c_{i}",
                    doc_hash="a" * 32,
                    source_file="doc.md",
                    page_start=1,
                    page_end=1,
                    chapter_hint="Cardiologia",
                    text=f"Troponina elevata e sopraslivellamento ST nel caso clinico numero {i}.",
                )
                for i in range(10)
            ]
            cache: dict = {}
            orig_tok = rag_engine._tokenize_medical
            with patch.object(rag_engine, "_tokenize_medical", wraps=orig_tok) as spy_tok:
                LocalRAGEngine._compute_bm25_details("troponina", chunks, token_cache=cache)
                first_calls = spy_tok.call_count
                LocalRAGEngine._compute_bm25_details("sopraslivellamento", chunks, token_cache=cache)
                second_delta = spy_tok.call_count - first_calls

            self.assertGreaterEqual(first_calls, 11)
            self.assertEqual(
                second_delta,
                1,
                f"AUD-032: BM25 token cache should tokenize only the query on 2nd call (got {second_delta} calls)",
            )

    # ------------------------------------------------------------------
    # AUD-033: Media short-stem boundary, _DATA_URI_MEM_CACHE LRU + clear, _ABANDONED_THREADS discard
    # ------------------------------------------------------------------
    def test_aud033_media_short_stem_boundary_data_uri_lru_and_abandoned_threads(self):
        # 1. Word boundary for <= 3 char stems
        cand_false = {
            "title": "Chest x-ray type radiograph",
            "description": "Routine examination films",
            "meta_blob": "chest x-ray type radiograph routine examination films",
        }
        cand_true = {
            "title": "Acute PE chest radiograph",
            "description": "Westermark sign on chest x-ray",
            "meta_blob": "acute pe chest radiograph westermark sign on chest x-ray",
        }
        self.assertEqual(
            OpenAccessMediaProvider.score_candidate(cand_false, [["pe"]], [], "xray"),
            -1.0,
            "AUD-033: 2-char stem 'pe' must NOT match substring inside 'type'",
        )
        self.assertGreater(
            OpenAccessMediaProvider.score_candidate(cand_true, [["pe"]], [], "xray"),
            0.0,
            "AUD-033: 2-char stem 'pe' must match whole word 'pe'",
        )

        # 2. _DATA_URI_MEM_CACHE LRU byte cap & clear_local_cache()
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "media_cache"
            img_dir = cache_dir / "images"
            img_dir.mkdir(parents=True)
            p1 = img_dir / "img1.png"
            p2 = img_dir / "img2.png"
            p3 = img_dir / "img3.png"
            p1.write_bytes(_make_valid_png(1200, 0x11))
            p2.write_bytes(_make_valid_png(1200, 0x22))
            p3.write_bytes(_make_valid_png(1200, 0x33))

            prov = OpenAccessMediaProvider(cache_dir=cache_dir)
            open_access_media.clear_data_uri_mem_cache()
            # Each 1200B PNG produces ~1622 char data URI -> 3600B cap holds at most 2 entries
            with patch.object(open_access_media, "_DATA_URI_MAX_CACHE_BYTES", 3600):
                u1 = media_to_data_uri({"local_path": str(p1)}, allowed_dir=img_dir)
                u2 = media_to_data_uri({"local_path": str(p2)}, allowed_dir=img_dir)
                self.assertTrue(u1.startswith("data:image/png;base64,"))
                self.assertTrue(u2.startswith("data:image/png;base64,"))
                # Touch p1 so p2 becomes LRU
                media_to_data_uri({"local_path": str(p1)}, allowed_dir=img_dir)
                u3 = media_to_data_uri({"local_path": str(p3)}, allowed_dir=img_dir)
                self.assertTrue(u3.startswith("data:image/png;base64,"))

                cached_paths = {k[0] for k in open_access_media._DATA_URI_MEM_CACHE.keys()}
                self.assertEqual(len(cached_paths), 2, "AUD-033: LRU byte cap must evict oldest entry")
                self.assertIn(str(p1.resolve()), cached_paths, "AUD-033: recently accessed entry must stay in LRU")
                self.assertIn(str(p3.resolve()), cached_paths)
                self.assertNotIn(str(p2.resolve()), cached_paths, "AUD-033: least recently used entry must be evicted")

            prov.clear_local_cache()
            self.assertEqual(
                len(open_access_media._DATA_URI_MEM_CACHE),
                0,
                "AUD-033: OpenAccessMediaProvider.clear_local_cache() must clear _DATA_URI_MEM_CACHE",
            )

        # 3. _ABANDONED_THREADS discard on finished + SERVICES.close_all_windows() clears _DATA_URI_MEM_CACHE
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            reg = ui_mod._ServiceRegistry()

            class _FakeSignal:
                def __init__(self):
                    self.cbs = []

                def connect(self, cb):
                    self.cbs.append(cb)

                def emit(self):
                    for cb in list(self.cbs):
                        cb()

            class _FakeWorker:
                def __init__(self):
                    self.finished = _FakeSignal()
                    self.running = True

                def isRunning(self):
                    return self.running

                def request_stop(self):
                    pass

                def wait(self, _ms):
                    pass

                def deleteLater(self):
                    pass

            w = _FakeWorker()
            reg.track_background_thread(w)
            with tempfile.TemporaryDirectory() as td2:
                img_dir2 = Path(td2) / "images"
                img_dir2.mkdir()
                px = img_dir2 / "x.png"
                px.write_bytes(_make_valid_png(1000, 0x55))
                media_to_data_uri({"local_path": str(px)}, allowed_dir=img_dir2)
                self.assertGreater(len(open_access_media._DATA_URI_MEM_CACHE), 0)

                reg.close_all_windows()
                self.assertEqual(
                    len(open_access_media._DATA_URI_MEM_CACHE),
                    0,
                    "AUD-033: SERVICES.close_all_windows() must clear _DATA_URI_MEM_CACHE",
                )
            self.assertIn(w, ui_mod._ABANDONED_THREADS)
            w.running = False
            w.finished.emit()
            self.assertNotIn(
                w,
                ui_mod._ABANDONED_THREADS,
                "AUD-033: completed worker must be discarded from _ABANDONED_THREADS",
            )

    # ------------------------------------------------------------------
    # AUD-034: SSM spoiler guard across all categories & strict option validation
    # ------------------------------------------------------------------
    def test_aud034_ssm_spoiler_guard_all_categories_and_strict_option_validation(self):
        card = ExtractedCard(
            cid=11,
            nid=110,
            deck_name="Cardio",
            model_name="Basic",
            tags=["Cardio::Scompenso"],
            front_text="Edema polmonare acuto: prima terapia EV?",
            back_text="Furosemide 40 mg EV",
            full_text="Edema polmonare acuto: Furosemide 40 mg EV",
            topic_hint="Edema polmonare acuto",
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True

        # 1. Therapy question must sanitize spoiler in attending_tip, key_clues & reports
        fake_llm.chat_json.return_value = _base_valid_mcq_payload(
            question_category="therapy",
            attending_tip="Somministrare furosemide per ridurre rapidamente il sovraccarico volemico.",
            key_clues=["dispnea ingravescente", "risposta attesa a furosemide"],
            referto="Quadro congestizio con indicazione a furosemide 40 mg EV.",
        )
        q = ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="therapy",
            use_open_media=False,
        )
        self.assertNotIn("furosemide", q["attending_tip"].lower(), "AUD-034: therapy spoiler leaked in attending_tip")
        self.assertFalse(
            any("furosemide" in c.lower() for c in q["key_clues"]),
            f"AUD-034: therapy spoiler leaked in key_clues: {q['key_clues']}",
        )
        self.assertNotIn(
            "furosemide",
            q["esami_effettuati"][0]["referto_descrittivo"].lower(),
            "AUD-034: therapy spoiler leaked in report",
        )

        # 2. Fewer than 4 valid options must raise ValueError (never silently pad with diagnoses)
        fake_llm.chat_json.return_value = _base_valid_mcq_payload(
            question_category="therapy",
            options=[
                {"testo": "Furosemide 40 mg EV", "corretta": True, "spiegazione": "Prima scelta."},
                {"testo": "Propranololo EV", "corretta": False, "spiegazione": "Controindicato."},
                {"testo": "Atropina EV", "corretta": False, "spiegazione": "Errato."},
            ],
        )
        with self.assertRaises(ValueError, msg="AUD-034: <4 options must raise ValueError"):
            ssm_generator.generate_ssm_question_from_cards(
                llm=fake_llm,
                model="gemini::gemini-2.5-flash",
                cards=[card],
                settings={"ui_language": "it", "guideline_profile": "it_eu"},
                source_mode="cards_only",
                question_type="therapy",
                use_open_media=False,
            )

        # 3. More than 1 correct option must raise ValueError (never flip flag leaving contradictory rationale)
        fake_llm.chat_json.return_value = _base_valid_mcq_payload(
            question_category="therapy",
            options=[
                {"testo": "Furosemide 40 mg EV", "corretta": True, "spiegazione": "Prima scelta."},
                {"testo": "Torasemide 20 mg EV", "corretta": True, "spiegazione": "Anche questa corretta."},
                {"testo": "Propranololo EV", "corretta": False, "spiegazione": "Controindicato."},
                {"testo": "Atropina EV", "corretta": False, "spiegazione": "Errato."},
                {"testo": "Amoxicillina", "corretta": False, "spiegazione": "Non indicata."},
            ],
        )
        with self.assertRaises(ValueError, msg="AUD-034: >1 correct option must raise ValueError"):
            ssm_generator.generate_ssm_question_from_cards(
                llm=fake_llm,
                model="gemini::gemini-2.5-flash",
                cards=[card],
                settings={"ui_language": "it", "guideline_profile": "it_eu"},
                source_mode="cards_only",
                question_type="therapy",
                use_open_media=False,
            )

    # ------------------------------------------------------------------
    # AUD-035: LLM MAX_TOKENS notice, readable promptFeedback, bounded repair, extract_json_safely
    # ------------------------------------------------------------------
    def test_aud035_llm_max_tokens_prompt_feedback_bounded_repair_and_json_parser(self):
        client = LLMClient(gemini_api_key="AIzaSyBatch2Part2TestKey12345")

        # 1. promptFeedback.blockReason produces readable message without raw JSON dump
        blocked_payload = {
            "promptFeedback": {"blockReason": "SAFETY", "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT"}]}
        }
        with patch.object(
            client._session,
            "post",
            return_value=HttpResponse(200, json.dumps(blocked_payload).encode("utf-8"), {}),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}])
        msg = str(ctx.exception)
        self.assertIn("SAFETY", msg)
        self.assertNotIn("safetyRatings", msg, f"AUD-035: raw promptFeedback dict leaked in error: {msg}")

        # 2. finishReason == MAX_TOKENS with partial non-JSON text exposes last_finish_reason and truncation notice
        trunc_payload = {
            "candidates": [
                {
                    "finishReason": "MAX_TOKENS",
                    "content": {"parts": [{"text": "Spiegazione parziale interrotta a meta"}]},
                }
            ]
        }
        with patch.object(
            client._session,
            "post",
            return_value=HttpResponse(200, json.dumps(trunc_payload).encode("utf-8"), {}),
        ):
            out = client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}], json_mode=False)
        self.assertEqual(getattr(client, "last_finish_reason", ""), "MAX_TOKENS")
        self.assertNotEqual(
            out.strip(),
            "Spiegazione parziale interrotta a meta",
            "AUD-035: MAX_TOKENS partial response must include a truncation notice",
        )

        # 3. chat_json() repair retry bounds assistant raw content length
        huge_broken_raw = '{"a": "' + ("x" * 10000)
        seen_repair_msgs: list[list[dict]] = []

        def _fake_chat(**kw):
            seen_repair_msgs.append(kw["messages"])
            if len(seen_repair_msgs) == 1:
                return huge_broken_raw
            return '{"ok": true}'

        with patch.object(client, "chat", side_effect=_fake_chat):
            res = client.chat_json("gemini::gemini-2.5-flash", [{"role": "user", "content": "give json"}])
        self.assertEqual(res, {"ok": True})
        self.assertEqual(len(seen_repair_msgs), 2)
        assistant_msg = [m for m in seen_repair_msgs[1] if m["role"] == "assistant"][0]["content"]
        self.assertLessEqual(
            len(assistant_msg),
            2000,
            f"AUD-035: repair retry resent full {len(assistant_msg)}-char raw payload",
        )

        # 4. extract_json_safely: invalid first fenced block must not wipe later valid JSON
        tricky = 'Intro:\n```json\n{not valid json}\n```\nActual response:\n{"ok": true, "value": 7}'
        parsed = extract_json_safely(tricky)
        self.assertEqual(parsed, {"ok": True, "value": 7})

        # 5. extract_json_safely: trailing-comma cleaner must NOT mutate commas inside strings
        with_str_commas = 'Here is JSON: {"note": "range [a, ] and {b, }", "x": 1,}'
        parsed2 = extract_json_safely(with_str_commas)
        self.assertEqual(parsed2["note"], "range [a, ] and {b, }")
        self.assertEqual(parsed2["x"], 1)

    # ------------------------------------------------------------------
    # AUD-036: Guideline precedence by source_mode & web_grounding_status
    # ------------------------------------------------------------------
    def test_aud036_guideline_precedence_by_source_mode_and_web_grounding_status(self):
        # 1. Guideline prompt adapts to cards_rag and cards_only
        rag_block = clinical_guidelines.build_guideline_policy_prompt_block(
            "it_eu", "local_priority", lang="en", source_mode="cards_rag"
        )
        self.assertIn("local", rag_block.lower(), "AUD-036: cards_rag prompt must prioritize local RAG documents")
        self.assertNotIn("take precedence over older", rag_block.lower())

        cards_only_block = clinical_guidelines.build_guideline_policy_prompt_block(
            "it_eu", "local_priority", lang="en", source_mode="cards_only"
        )
        self.assertIn("flashcard", cards_only_block.lower(), "AUD-036: cards_only prompt must anchor to the flashcard")

        # 2. web_grounding_status across disabled / verified / unavailable
        card = ExtractedCard(
            cid=20,
            nid=200,
            deck_name="Cardio",
            model_name="Basic",
            tags=["Cardio::HF"],
            front_text="Scompenso acuto",
            back_text="Furosemide EV",
            full_text="Scompenso acuto: Furosemide EV",
            topic_hint="Scompenso cardiaco acuto",
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _base_valid_mcq_payload()

        q_disabled = ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            use_open_media=False,
        )
        self.assertEqual(q_disabled.get("web_grounding_status"), "disabled")

        fake_llm.chat_with_search.return_value = (
            "TOPIC: Scompenso acuto\nENGLISH_TOPIC: Acute heart failure\nSPECIALTY: Cardiologia\n"
            "CORE_CONCEPT: Diuretico EV\nBRIEF:\nLinee guida ESC.",
            [{"title": "ESC HF", "url": "https://www.escardio.org/hf", "domain": "escardio.org"}],
        )
        q_verified = ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu", "gemini_web_search_enabled": True},
            source_mode="hybrid",
            use_open_media=False,
        )
        self.assertEqual(q_verified.get("web_grounding_status"), "verified")

        fake_llm.chat_with_search.side_effect = RuntimeError("Temporary search error")
        q_unavail = ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu", "gemini_web_search_enabled": True},
            source_mode="hybrid",
            use_open_media=False,
        )
        self.assertEqual(q_unavail.get("web_grounding_status"), "unavailable")

        # 3. Localized UI string exists in all 5 languages & rendered in JS debrief
        for lang_code in i18n.SUPPORTED_LANGUAGES:
            ui_strs = i18n.get_qbank_ui_strings(lang_code)
            self.assertTrue(
                str(ui_strs.get("web_grounding_unavailable") or "").strip(),
                f"AUD-036: missing web_grounding_unavailable in i18n for {lang_code}",
            )
        self.assertIn("web_grounding_status", QBANK_SCRIPT_JS)
        self.assertIn("web_grounding_unavailable", QBANK_SCRIPT_JS)

    # ------------------------------------------------------------------
    # AUD-037: RAG chunking chapters/abbreviations/DOCX table header, .txt cap, per-font PDF CMap
    # ------------------------------------------------------------------
    def test_aud037_rag_chunking_chapters_abbreviations_docx_tables_txt_cap_and_per_font_cmap(self):
        # 1. Per-line/per-paragraph chapter_hint updates when page has 2 headings
        md_two_headings = (
            "# Capitolo 1 Cardiologia\n\n"
            + ("Lo scompenso cardiaco acuto richiede diuretici dell'ansa e ossigenoterapia mirata. " * 14)
            + "\n\n# Capitolo 2 Nefrologia\n\n"
            + ("La glomerulonefrite post-streptococcica presenta ipocomplementemia C3 ed ematuria glomerulare. " * 14)
        ).encode("utf-8")
        parsed_md = document_parser.parse_document("dual.md", md_two_headings)
        md_chunks = chunk_parsed_document(parsed_md, chunk_size=1250, chunk_overlap=100)
        nefro_chunks = [c for c in md_chunks if "glomerulonefrite" in c.text.lower()]
        self.assertTrue(nefro_chunks)
        self.assertEqual(
            nefro_chunks[0].chapter_hint,
            "Capitolo 2 Nefrologia",
            f"AUD-037: 2nd heading on page lost; got chapter_hint={nefro_chunks[0].chapter_hint!r}",
        )

        # 2. Clinical abbreviations are NOT split mid-sentence
        long_para = (
            "Come riportato a pag. 42 e in Fig. 3 (es. terapia e.v. vs. terapia orale secondo il Dr. Rossi), "
            + ("il monitoraggio clinico deve proseguire in reparto con controlli seriati degli elettroliti. " * 16)
        )
        parsed_abbr = document_parser.ParsedDocument(
            filename="abbr.md",
            file_hash="b" * 32,
            total_pages=1,
            pages=[document_parser.ParsedPage(page_num=1, text=long_para, headings=["Terapia"])],
            chapters=[{"title": "Terapia", "page": 1}],
        )
        abbr_chunks = chunk_parsed_document(parsed_abbr, chunk_size=260, chunk_overlap=0)
        self.assertFalse(
            any(c.text.rstrip().endswith(("pag.", "Fig.", "es.", "e.v.", "vs.", "Dr.")) for c in abbr_chunks),
            f"AUD-037: clinical abbreviation split across chunk boundary: {[c.text[-20:] for c in abbr_chunks]}",
        )

        # 3. DOCX table continuation chunks repeat header row
        docx_bytes = _build_large_table_docx_bytes(num_rows=35)
        parsed_docx = document_parser.parse_document("tables.docx", docx_bytes)
        tbl_chunks = chunk_parsed_document(parsed_docx, chunk_size=800, chunk_overlap=0)
        self.assertGreaterEqual(len(tbl_chunks), 3)
        for idx_c, ch in enumerate(tbl_chunks):
            self.assertTrue(
                ch.text.startswith("Farmaco | Meccanismo | Indicazione Clinica"),
                f"AUD-037: DOCX table chunk #{idx_c} missing repeated header row: {ch.text[:80]!r}",
            )

        # 4. _parse_text_or_markdown enforces MAX_EXTRACTED_CHARS
        big_txt = ("Paragrafo clinico lungo di prova per limite estrazione.\n\n" * 60).encode("utf-8")
        with patch.object(document_parser, "MAX_EXTRACTED_CHARS", 500):
            parsed_txt = document_parser.parse_document("big.txt", big_txt)
        total_len = sum(len(p.text) for p in parsed_txt.pages)
        self.assertLessEqual(total_len, 500, f"AUD-037: .txt extracted {total_len} chars exceeding MAX_EXTRACTED_CHARS=500")

        # 5. Pure-Python PDF fallback isolates CMaps per font (/F1 vs /F2)
        two_font_pdf = _build_two_font_cmap_pdf()
        pages_out = document_parser._extract_pdf_text_pure_python(two_font_pdf)
        joined = " ".join(pages_out)
        self.assertIn("AC", joined, f"AUD-037: /F1 CMap glyphs missing in {joined!r}")
        self.assertIn("BD", joined, f"AUD-037: /F2 CMap glyphs collided with /F1 in {joined!r}")

    # ------------------------------------------------------------------
    # AUD-038: Unified vitals thresholds, EGA no-fabrication & kPa, physiological clamping
    # ------------------------------------------------------------------
    def test_aud038_unified_vitals_thresholds_ega_no_fabrication_kpa_and_clamping(self):
        # 1. Stability label includes hypothermia, hyperpyrexia, bradypnea & diastolic crisis
        self.assertEqual(compute_stability_label({"tc": 34.0})[1], "red")
        self.assertEqual(compute_stability_label({"tc": 40.8})[1], "red")
        self.assertEqual(compute_stability_label({"tc": 35.4})[1], "amber")
        self.assertEqual(compute_stability_label({"fr": 7})[1], "red")
        self.assertEqual(compute_stability_label({"fr": 11})[1], "amber")
        self.assertEqual(compute_stability_label({"pa_sistolica": 130, "pa_diastolica": 120})[1], "red")
        self.assertEqual(compute_stability_label({"pa_sistolica": 130, "pa_diastolica": 102})[1], "amber")

        # 2. Central VITAL_THRESHOLDS exported and matched by JS vitalSeverity()
        self.assertTrue(hasattr(visuals, "VITAL_THRESHOLDS"), "AUD-038: visuals.VITAL_THRESHOLDS missing")
        if shutil.which("node"):
            js_start = QBANK_SCRIPT_JS.index("var VITAL_THRESHOLDS")
            js_end = QBANK_SCRIPT_JS.index("function renderReports(")
            # Extract VITAL_THRESHOLDS + vitalSeverity cleanly from QBANK_SCRIPT_JS
            t_stub = "function T(_k, fb){ return fb; }\n"
            vt_decl = QBANK_SCRIPT_JS[js_start : QBANK_SCRIPT_JS.index(";", js_start) + 1]
            vs_start = QBANK_SCRIPT_JS.index("function vitalSeverity(")
            vs_end = QBANK_SCRIPT_JS.index("\n  }", vs_start) + 4
            vs_fn = QBANK_SCRIPT_JS[vs_start:vs_end]
            probe = (
                t_stub
                + vt_decl
                + "\n"
                + vs_fn
                + "\n"
                + "console.log(JSON.stringify({\n"
                + '  bp_crit: vitalSeverity("pas", 130, 120)[0],\n'
                + '  bp_warn: vitalSeverity("pas", 130, 102)[0],\n'
                + '  fr_low: vitalSeverity("fr", 7)[0],\n'
                + '  tc_hypo: vitalSeverity("tc", 34.0)[0],\n'
                + '  tc_hyper: vitalSeverity("tc", 40.8)[0],\n'
                + '  tc_mild: vitalSeverity("tc", 35.4)[0],\n'
                + '  fc_ok: vitalSeverity("fc", 104)[0],\n'
                + '  fc_warn: vitalSeverity("fc", 108)[0]\n'
                + "}));\n"
            )
            res = subprocess.run(["node", "-"], input=probe, capture_output=True, text=True, timeout=5, check=True)
            data = json.loads(res.stdout)
            self.assertEqual(data["bp_crit"], "crit")
            self.assertEqual(data["bp_warn"], "warn")
            self.assertEqual(data["fr_low"], "crit")
            self.assertEqual(data["tc_hypo"], "crit")
            self.assertEqual(data["tc_hyper"], "crit")
            self.assertEqual(data["tc_mild"], "warn")
            self.assertEqual(data["fc_ok"], "ok")
            self.assertEqual(data["fc_warn"], "warn")

        # 3. EGA SVG omits missing None values (no fabricated 40.0/92.0/24.0/1.2) and converts kPa->mmHg in dati_grafico
        svg_ph_only = render_ega_svg({"ega_ph": 7.21}, is_dark=False, lang="en")
        self.assertIn("7.21", svg_ph_only)
        self.assertNotIn("40.0", svg_ph_only, "AUD-038: EGA fabricated default PaCO2 40.0")
        self.assertNotIn("92.0", svg_ph_only, "AUD-038: EGA fabricated default PaO2 92.0")
        self.assertNotIn("24.0", svg_ph_only, "AUD-038: EGA fabricated default HCO3 24.0")
        self.assertNotIn("1.2 mmol/L", svg_ph_only, "AUD-038: EGA fabricated default Lactate 1.2")
        self.assertNotIn("Base Excess", svg_ph_only, "AUD-038: EGA must not compute BE without HCO3")

        svg_kpa = render_ega_svg({"ega_paco2": "5.3 kPa", "ega_pao2": "12.0 kPa"}, is_dark=False, lang="en")
        self.assertIn("39.8", svg_kpa, "AUD-038: dati_grafico PaCO2 kPa must convert to mmHg")
        self.assertIn("90.0", svg_kpa, "AUD-038: dati_grafico PaO2 kPa must convert to mmHg")

        # 4. Physiological clamping in ssm_generator
        card = ExtractedCard(
            cid=30,
            nid=300,
            deck_name="Cardio",
            model_name="Basic",
            tags=["Cardio::HF"],
            front_text="Scompenso",
            back_text="Furosemide",
            full_text="Scompenso: Furosemide",
            topic_hint="Scompenso",
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _base_valid_mcq_payload(
            vitals={
                "pa_sistolica": 900,
                "pa_diastolica": 5,
                "fc": -5,
                "fr": 200,
                "spo2": 999,
                "tc": 370.0,
                "gcs": 25,
                "ritmo_polso": "Regolare",
                "ossigenoterapia_ingresso": "aria ambiente",
            }
        )
        q = ssm_generator.generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            use_open_media=False,
        )
        v = q["parametri_vitali"]
        self.assertEqual(v["pa_sistolica"], 300)
        self.assertEqual(v["pa_diastolica"], 15)
        self.assertEqual(v["fc"], 20)
        self.assertEqual(v["fr"], 70)
        self.assertEqual(v["spo2"], 100)
        self.assertEqual(v["tc"], 44.0)
        self.assertEqual(v["gcs"], 15)

    # ------------------------------------------------------------------
    # AUD-039: notify_settings_changed(ai_changed=False) skips AI probe
    # ------------------------------------------------------------------
    def test_aud039_notify_settings_changed_skips_ai_probe_unless_ai_changed(self):
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            win = qw_mod.ClinSymQBankWindow.__new__(qw_mod.ClinSymQBankWindow)
            win._closing = False
            win.settings = {"gemini_api_key": "AIzaSySameKey1234567890123", "selected_model": "gemini::gemini-2.5-flash", "theme_mode": "light"}
            win.is_dark = False
            win._apply_webview_bg_color = MagicMock()
            win._probe_ai_status = MagicMock()
            win._push_state_to_web = MagicMock()

            reg = ui_mod._ServiceRegistry()
            reg.register_window(win)

            same_cfg = dict(win.settings, active_doc_hashes=["a" * 32])
            with patch.object(qw_mod, "load_settings", return_value=same_cfg), patch.object(
                ui_mod, "load_settings", return_value=same_cfg
            ):
                reg.notify_settings_changed()
                self.assertEqual(
                    win._probe_ai_status.call_count,
                    0,
                    "AUD-039: notify_settings_changed(ai_changed=False) must NOT trigger _probe_ai_status()",
                )
                self.assertEqual(win._push_state_to_web.call_count, 1)

                # Explicit ai_changed=True triggers probe
                reg.notify_settings_changed(ai_changed=True)
                self.assertEqual(win._probe_ai_status.call_count, 1)

            # Actual key/model change triggers probe even when ai_changed=False
            changed_cfg = dict(win.settings, selected_model="gemini::gemini-2.5-pro")
            with patch.object(qw_mod, "load_settings", return_value=changed_cfg), patch.object(
                ui_mod, "load_settings", return_value=changed_cfg
            ):
                reg.notify_settings_changed(ai_changed=False)
                self.assertEqual(win._probe_ai_status.call_count, 2)

    # ------------------------------------------------------------------
    # AUD-040: pick_next_card_seed no unrelated deck pairing & random companion
    # ------------------------------------------------------------------
    def test_aud040_pick_next_card_seed_no_unrelated_deck_pairing_and_random_companion(self):
        # 1. Single deck with unrelated topics/tags must NOT fuse unrelated cards
        unrelated = [
            ExtractedCard(
                cid=i,
                nid=i,
                deck_name="MedicinaGenerale",
                model_name="Basic",
                tags=[f"Topic{i}::Sub{i}"],
                front_text=f"Domanda clinica distinta {i}",
                back_text=f"Risposta {i}",
                full_text=f"Domanda {i}",
                topic_hint=f"Patologia specifica {i}",
            )
            for i in range(1, 7)
        ]
        for sd in range(10):
            grp, _ = pick_next_card_seed(
                unrelated,
                filter_mode="all",
                strategy="random",
                used_nids=[],
                combine_related=True,
                seed=sd,
            )
            self.assertEqual(
                len(grp),
                1,
                f"AUD-040: single-deck unrelated cards must NOT be paired on deck_name alone (seed={sd})",
            )

        # 2. Cards sharing a specific leaf tag pair using rng (not always companions[0])
        related = [
            ExtractedCard(
                cid=100 + i,
                nid=100 + i,
                deck_name="Cardiologia",
                model_name="Basic",
                tags=["Cardio::STEMI"],
                front_text=f"Aspetto STEMI {i}",
                back_text=f"Dettaglio {i}",
                full_text=f"STEMI {i}",
                topic_hint=f"Aspetto diverso {i}",
            )
            for i in range(1, 7)
        ]
        second_nids_for_same_primary: set[int] = set()
        # Use strategy="order" so primary is fixed (nid=101) while companion must vary by rng seed!
        for sd in range(30):
            grp, _ = pick_next_card_seed(
                related,
                filter_mode="all",
                strategy="order",
                used_nids=[],
                combine_related=True,
                seed=sd,
            )
            self.assertEqual(len(grp), 2, "AUD-040: cards sharing specific leaf tag should still pair")
            second_nids_for_same_primary.add(grp[1].nid)
        self.assertGreater(
            len(second_nids_for_same_primary),
            1,
            f"AUD-040: companion selection was deterministic (always {second_nids_for_same_primary})",
        )


if __name__ == "__main__":
    unittest.main()
