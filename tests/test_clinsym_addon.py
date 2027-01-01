"""
Comprehensive automated test & functional benchmark suite for ClinSym for Anki.
Validates:
- Zero external dependencies across all core modules
- Smart Anki flashcard extraction (Basic, Cloze, sibling dedup, independent exclude_suspended filter, on-demand card picking)
- Document parsers (MD, TXT, native pure-Python DOCX, native pure-Python PDF)
- Hybrid Local RAG engine (Gemini semantic embeddings + BM25 offline fallback + path-traversal safety)
- Google Gemini API client + native Google Search Grounding (zero Ollama, zero web scraping)
- Split add-on `ui_language` & live `question_language` + legacy config migration
- Session cache strictly capped to the last 10 sessions (`MAX_STORED_SESSIONS = 10`)
- Onigiri `theme.txt` Light/Dark palette + zero deck name next to "ClinSym" + 4 UI scale presets
- Reusable canonical pattern Open-Access media cache + multi-projection pairing (PA/AP + LL) + LRU bound
- Continuous QBankSession state machine + direct Reveal Solution (`reveal_solution`) + persistence
- Strict removal of unwanted features & strict PyQt 6.11 scoped-enum / Onigiri safety
"""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Isolate user_files during tests (cleanly released on exit — zero ResourceWarning)
import atexit as _atexit
_TEST_TMP_DIR = tempfile.TemporaryDirectory()
_atexit.register(_TEST_TMP_DIR.cleanup)
os.environ["CLINSYM_ANKI_USER_DIR"] = _TEST_TMP_DIR.name

from clinsym_for_anki.core.card_extractor import (
    ExtractedCard,
    build_question_seeds,
    extract_cards_from_anki_collection,
    extract_cloze_targets,
    filter_extracted_cards,
    pick_next_card_seed,
    strip_anki_html,
)
from clinsym_for_anki.core.clinical_guidelines import (
    GUIDELINE_PROFILES,
    build_guideline_policy_prompt_block,
    get_guideline_profile_label,
)
from clinsym_for_anki.core.document_parser import parse_document
from clinsym_for_anki.core.http_client import HttpResponse, redact_secrets, validate_http_url
from clinsym_for_anki.core.i18n import (
    get_qbank_ui_strings,
    resolve_question_language,
)
from clinsym_for_anki.core.llm_client import LLMClient, extract_json_safely, format_model_display_name
from clinsym_for_anki.core.open_access_media import (
    OpenAccessMediaProvider,
    media_to_data_uri,
)
from clinsym_for_anki.core.patient_svg import render_patient_svg
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession
from clinsym_for_anki.core.ssm_generator import (
    _sanitize_spoiler,
    _split_inline_rationale,
    answer_ssm_tutor_chat,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.core.storage import (
    HISTORY_FILE,
    MAX_STORED_SESSIONS,
    MEDIA_CACHE_DIR,
    RAG_CACHE_DIR,
    SESSIONS_DIR,
    SETTINGS_FILE,
    clear_all_sessions,
    load_session_history,
    load_settings,
    save_session_snapshot,
    save_settings,
    session_snapshot_exists,
)
from clinsym_for_anki.core.visuals import compute_stability_label, get_report_ega_svg
from clinsym_for_anki.ui.qbank_template import (
    QBANK_BODY_HTML,
    QBANK_HEAD_CSS,
    QBANK_SCRIPT_JS,
    build_initial_qbank_bootstrap_js,
    encode_safe_js_json,
)


class FakeNote:
    def __init__(self, nid: int, fields: list[str], tags: list[str], field_names: list[str], model_name: str = "Cloze"):
        self.id = nid
        self.fields = fields
        self.tags = list(tags)
        self._model = {"name": model_name, "flds": [{"name": n} for n in field_names]}

    def note_type(self):
        return self._model


class FakeCard:
    def __init__(self, cid: int, note: FakeNote, did: int, ord_: int = 0, lapses: int = 0, ivl: int = 30, queue: int = 2, ctype: int = 2):
        self.id = cid
        self._note = note
        self.did = did
        self.ord = ord_
        self.lapses = lapses
        self.reps = 5
        self.ivl = ivl
        self.queue = queue
        self.type = ctype

    def note(self):
        return self._note


class FakeCollection:
    def __init__(self):
        self.notes: dict[int, FakeNote] = {}
        self.cards: dict[int, FakeCard] = {}
        self.decks_map = {1: "Cardiologia::SCA", 2: "Nefrologia::Glomerulonefriti"}
        self.decks = MagicMock()
        self.decks.name.side_effect = lambda did: self.decks_map.get(did, "Default")

    def add(self, card: FakeCard):
        self.cards[card.id] = card
        self.notes[card._note.id] = card._note

    def get_card(self, cid: int):
        return self.cards[cid]

    def get_note(self, nid: int):
        return self.notes[nid]


class TestClinSymForAnki(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        for fp in (SETTINGS_FILE, HISTORY_FILE):
            if fp.exists():
                fp.unlink(missing_ok=True)
        for dp in (SESSIONS_DIR, RAG_CACHE_DIR, MEDIA_CACHE_DIR):
            if dp.exists():
                shutil.rmtree(dp, ignore_errors=True)
            dp.mkdir(parents=True, exist_ok=True)

    def test_strip_html_and_cloze(self):
        raw = "<div>La <b>{{c1::Sindrome di Wiskott-Aldrich::X-linked}}</b> si manifesta con {{c2::piastrinopenia microcitica}}.[sound:clip.mp3]</div>"
        clean = strip_anki_html(raw)
        self.assertIn("Sindrome di Wiskott-Aldrich", clean)
        self.assertIn("piastrinopenia microcitica", clean)
        self.assertNotIn("sound:", clean)
        self.assertNotIn("<b>", clean)

        ineq = strip_anki_html("Se K+ < 3.3 mEq/L e pH > 7.35, correggi il potassio")
        self.assertIn("K+ < 3.3", ineq)
        self.assertIn("pH > 7.35", ineq)

        targets_c1 = extract_cloze_targets({"Text": raw}, active_ord=0)
        self.assertEqual(targets_c1, ["Sindrome di Wiskott-Aldrich"])
        targets_c2 = extract_cloze_targets({"Text": raw}, active_ord=1)
        self.assertEqual(targets_c2, ["piastrinopenia microcitica"])

    def test_card_extractor_dedup_independent_exclude_suspended_and_picker(self):
        col = FakeCollection()
        n1 = FakeNote(101, ["{{c1::STEMI inferiore}} mostra sopraslivellamento ST in {{c2::DII, DIII, aVF}}.", "Angioplastica primaria entro 120 min"], ["Cardiologia::STEMI"], ["Text", "Back Extra"])
        n2 = FakeNote(102, ["Glomerulonefrite post-streptococcica", "C3 ridotto, cilindri ematici, TAS elevato"], ["Nefrologia::GN"], ["Front", "Back"], model_name="Basic")
        n3 = FakeNote(103, ["Dissezione aortica tipo A", "Terapia chirurgica d'urgenza + controllo PA/FC"], ["Cardiologia::Aorta"], ["Front", "Back"], model_name="Basic")
        # Suspended card WITH lapses (queue=-1) — must be excluded by default even when filtering "lapsed"!
        n4 = FakeNote(104, ["Carta sospesa con errori", "Non deve apparire se escludi sospese è attivo"], ["Cardiologia::Old"], ["Front", "Back"], model_name="Basic")

        col.add(FakeCard(1001, n1, did=1, ord_=0, lapses=3, ivl=5, queue=2, ctype=2))
        col.add(FakeCard(1002, n1, did=1, ord_=1, lapses=1, ivl=10, queue=2, ctype=2))
        col.add(FakeCard(1003, n2, did=2, ord_=0, lapses=0, ivl=45, queue=2, ctype=2))
        col.add(FakeCard(1004, n3, did=1, ord_=0, lapses=0, ivl=0, queue=0, ctype=0))
        col.add(FakeCard(1005, n4, did=1, ord_=0, lapses=5, ivl=2, queue=-1, ctype=2))

        cards = extract_cards_from_anki_collection(col, card_ids=[1001, 1002, 1003, 1004, 1005], deduplicate_notes=True)
        self.assertEqual(len(cards), 4)

        # Independent `exclude_suspended` combined with `lapsed`!
        lapsed_excl = filter_extracted_cards(cards, "lapsed", exclude_suspended=True)
        self.assertEqual([c.nid for c in lapsed_excl], [101])
        lapsed_incl = filter_extracted_cards(cards, "lapsed", exclude_suspended=False)
        self.assertEqual({c.nid for c in lapsed_incl}, {101, 104})

        # Default exclude_suspended=True excludes card 104 from "all" too
        all_excl = filter_extracted_cards(cards, "all", exclude_suspended=True)
        self.assertEqual(len(all_excl), 3)
        self.assertNotIn(104, {c.nid for c in all_excl})

        # On-demand picker respects exclude_suspended=True
        g1, cyc1 = pick_next_card_seed(cards, filter_mode="lapsed", strategy="lapses_first", used_nids=[], combine_related=False, exclude_suspended=True)
        self.assertFalse(cyc1)
        self.assertEqual(g1[0].nid, 101)

        # With exclude_suspended=False, lapsed card 104 (5 lapses) comes first!
        g_incl, _ = pick_next_card_seed(cards, filter_mode="lapsed", strategy="lapses_first", used_nids=[], combine_related=False, exclude_suspended=False)
        self.assertEqual(g_incl[0].nid, 104)

        seeds = build_question_seeds(all_excl, num_questions=2, strategy="lapses_first", combine_related=True, seed=42)
        self.assertEqual(len(seeds), 2)
        self.assertEqual(seeds[0][0].nid, 101)

    def test_session_cache_strictly_capped_to_last_10_sessions(self):
        clear_all_sessions()
        self.assertEqual(MAX_STORED_SESSIONS, 10)
        for i in range(15):
            sid = f"sess_cap_test_{i:02d}"
            save_session_snapshot(
                sid,
                {
                    "session_id": sid,
                    "title": f"Sessione {i}",
                    "created_at": 1700000000.0 + i,
                    "total_questions": 1,
                    "items": [],
                },
            )
        hist = load_session_history()
        self.assertEqual(len(hist), 10)
        kept_ids = [h["session_id"] for h in hist]
        # Most recent 10 (05..14) kept; oldest 5 (00..04) pruned from BOTH history AND disk!
        self.assertIn("sess_cap_test_14", kept_ids)
        self.assertIn("sess_cap_test_05", kept_ids)
        self.assertNotIn("sess_cap_test_04", kept_ids)
        self.assertNotIn("sess_cap_test_00", kept_ids)
        disk_files = list(SESSIONS_DIR.glob("*.json"))
        self.assertEqual(len(disk_files), 10)
        self.assertFalse(session_snapshot_exists("sess_cap_test_00"))
        self.assertTrue(session_snapshot_exists("sess_cap_test_14"))

    def test_gemini_native_web_search_grounding_and_fallback(self):
        client = LLMClient(gemini_api_key="AIzaSySecretKey1234567890")
        captured_bodies: list[dict] = []

        def _fake_post(url, headers=None, json=None, timeout=120, **kw):
            captured_bodies.append({"url": url, "headers": headers, "body": json})
            payload = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Secondo le linee guida ESC 2023 la PCI primaria va eseguita entro 120 minuti."}]},
                        "groundingMetadata": {
                            "groundingChunks": [
                                {"web": {"uri": "https://www.escardio.org/Guidelines/STEMI", "title": "ESC 2023 ACS Guidelines"}},
                                {"web": {"uri": "https://www.msdmanuals.com/it/professionale/stemi", "title": "Manuale MSD — IMA"}},
                                {"web": {"uri": "javascript:alert(1)", "title": "XSS"}},
                            ]
                        },
                    }
                ]
            }
            return HttpResponse(200, __import__("json").dumps(payload).encode("utf-8"))

        with patch.object(client._session, "post", side_effect=_fake_post):
            text, sources = client.chat_with_search(
                model="gemini::gemini-2.5-flash",
                messages=[{"role": "user", "content": "Linee guida STEMI"}],
            )
        self.assertIn("ESC 2023", text)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["url"], "https://www.escardio.org/Guidelines/STEMI")
        self.assertEqual(captured_bodies[0]["body"]["tools"], [{"google_search": {}}])
        self.assertNotIn("responseMimeType", captured_bodies[0]["body"]["generationConfig"])
        self.assertEqual(captured_bodies[0]["headers"]["x-goog-api-key"], "AIzaSySecretKey1234567890")

        # Verify regional guideline policy helper works cleanly without scraping
        self.assertIn("it_eu", GUIDELINE_PROFILES)
        self.assertIn("ESC", get_guideline_profile_label("it_eu", "it"))
        pol = build_guideline_policy_prompt_block("it_eu", "local_priority", "it")
        self.assertIn("SNLG-ISS", pol)

    def test_document_parsers_md_docx_pdf(self):
        md_bytes = b"# CAPITOLO 1 - Pancreatite Acuta\n\nLa pancreatite acuta si manifesta con dolore epigastrico a barra irradiato al dorso e lipasi > 3 volte il limite superiore della norma.\n\n## Terapia\nIdratazione con Ringer lattato e analgesia."
        doc_md = parse_document("dispensa.md", md_bytes)
        self.assertGreaterEqual(len(doc_md.pages), 1)
        self.assertIn("pancreatite acuta", doc_md.pages[0].text.lower())

        buf = io.BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>CAPITOLO 2 - Endocardite Infettiva</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>I criteri di Duke includono emocolture positive e vegetazioni valvolari all ecocardiogramma.</w:t></w:r></w:p>'
            '</w:body></w:document>'
        )
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
        doc_docx = parse_document("sbobina.docx", buf.getvalue())
        self.assertIn("Endocardite Infettiva", doc_docx.pages[0].text)
        self.assertIn("Duke", doc_docx.pages[0].text)

        pdf_stream = zlib.compress(b"BT /F1 12 Tf (Sindrome nefrosica proteinuria maggiore di 3.5 g nelle 24 ore) Tj ET")
        fake_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length " + str(len(pdf_stream)).encode() + b" /Filter /FlateDecode >>\nstream\n" + pdf_stream + b"\nendstream\nendobj\n%%EOF"
        doc_pdf = parse_document("nefro.pdf", fake_pdf)
        self.assertIn("proteinuria", doc_pdf.pages[0].text.lower())

    def test_rag_engine_pure_python_bm25(self):
        llm = LLMClient(gemini_api_key="")
        rag = LocalRAGEngine(llm_client=llm, cache_dir=Path(_TEST_TMP_DIR.name) / "rag_test")
        sample = (
            "# CAPITOLO 1 - Feocromocitoma\n\n"
            "Il feocromocitoma è un tumore neuroendocrino secernente catecolamine della midollare del surrene. "
            "La triade classica comprende cefalea parossistica, sudorazione profusa e cardiopalmo con crisi ipertensive. "
            "Il test di screening gold standard è il dosaggio delle metanefrine libere plasmatiche o urinarie delle 24 ore. "
            "Prima dell'intervento chirurgico è mandatorio eseguire blocco alfa-adrenergico."
        ).encode("utf-8")
        meta = rag.index_file("endocrino.md", sample, embed_model="bm25_only")
        self.assertEqual(meta["filename"], "endocrino.md")
        hits = rag.retrieve_matching_chunks([meta["doc_hash"]], "feocromocitoma metanefrine alfa-blocco", embed_model="bm25_only")
        self.assertEqual(len(hits), 1)
        self.assertIn("metanefrine", hits[0].text.lower())

    def test_llm_json_extraction_and_ega_visuals(self):
        messy = "<think>ragionamento interno</think>\n```json\n{\"ok\": true, \"val\": 42,}\n```"
        parsed = extract_json_safely(messy)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["val"], 42)
        self.assertEqual(format_model_display_name("gemini::gemini-2.5-flash"), "Gemini • gemini-2.5-flash")

        ega_svg = get_report_ega_svg(
            {"titolo_esame": "Emogasanalisi Arteriosa (EGA)", "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.21, "ega_paco2": 28, "ega_hco3": 11, "ega_lattati": 4.2}},
            is_dark=True,
        )
        self.assertIn("<svg", ega_svg)
        self.assertIn("7.21", ega_svg)
        self.assertIn("#33AEBF", ega_svg)  # Harmonized with theme.txt!
        _lbl, tone = compute_stability_label({"pa_sistolica": 82, "fc": 132, "spo2": 88, "fr": 30, "gcs": 14})
        self.assertEqual(tone, "red")

    def test_on_demand_generation_web_search_reveal_solution_and_multi_deck_title(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.check_status.return_value = {"online": True, "embed_model_name": "gemini::gemini-embedding-001"}

        q_resp = {
            "titolo_catalogo": "Poliuria, dolore addominale e respiro profondo in giovane adulto",
            "specialita": "Endocrinologia",
            "question_category": "therapy",
            "paziente": {"iniziali": "Sig. M.C.", "eta": 24, "sesso": "M", "reparto": "Pronto Soccorso", "codice_triage": "Arancione", "motivo_ingresso": "Vomito e dispnea"},
            "parametri_vitali": {"pa_sistolica": 96, "pa_diastolica": 60, "fc": 118, "fr": 28, "spo2": 98, "tc": 37.1, "gcs": 14},
            "presentazione_e_anamnesi": "Giovane di 24 anni giunge in PS per vomito, poliuria da 3 giorni e dolore addominale diffuso.",
            "esame_obiettivo": "Mucose asciutte, alito acetonemico, respiro di Kussmaul.",
            "key_clues": ["alito acetonemico", "respiro di Kussmaul"],
            "attending_tip": "Controlla attentamente la potassiemia prima di avviare l'infusione insulinica.",
            "esami_effettuati": [
                {
                    "titolo_esame": "Emogasanalisi Arteriosa (EGA)",
                    "categoria": "Emogasanalisi",
                    "tipo_grafico": "ega",
                    "valori_tabella": [
                        {"parametro": "pH", "valore": "7.18", "unita": "", "range_rif": "7.35-7.45", "flag": "CRIT"},
                        {"parametro": "Potassio (K+)", "valore": "3.0", "unita": "mEq/L", "range_rif": "3.5-5.0", "flag": "L"},
                    ],
                    "referto_descrittivo": "Acidosi metabolica a gap anionico elevato con ipokaliemia.",
                    "dati_grafico": {"ega_ph": 7.18, "ega_paco2": 22.0, "ega_hco3": 9.0, "ega_lattati": 2.4},
                }
            ],
            "domanda": "Qual è il primo provvedimento terapeutico prioritario prima di avviare l'insulina EV?",
            "opzioni": [
                {"testo": "Idratazione EV con cristalloidi e reintegro di potassio (KCl)", "corretta": True, "spiegazione": "Con K+ < 3.3 mEq/L l'insulina è controindicata fino a correzione del potassio."},
                {"testo": "Bolo immediato di insulina rapida 0.2 U/kg EV", "corretta": False, "spiegazione": "Rischio di arresto aritmico da ipokaliemia severa."},
                {"testo": "Bicarbonato di sodio EV in bolo rapido", "corretta": False, "spiegazione": "Non indicato con pH > 6.9."},
                {"testo": "Furosemide 40 mg EV", "corretta": False, "spiegazione": "Peggiora la severa disidratazione."},
                {"testo": "Glucosata 10% in bolo", "corretta": False, "spiegazione": "Non indicata come primo provvedimento in iperglicemia severa."},
            ],
            "sintesi_diagnostico_terapeutica": "Fluidi NaCl 0.9% + KCl se K+ < 3.3 mEq/L, poi insulina 0.1 U/kg/h.",
            "perla_clinica": "Mai somministrare insulina in DKA se K+ < 3.3 mEq/L!",
            "collegamento_flashcard": "Testa direttamente la soglia di potassio nella DKA presente nella flashcard.",
            "spiegazione_fonti_integrata": "Allineato a linee guida ADA/EASD e Manuale MSD.",
        }
        fake_llm.chat_json.side_effect = [q_resp]
        fake_llm.chat_with_search.side_effect = [
            (
                "TOPIC: Chetoacidosi diabetica\n"
                "ENGLISH_TOPIC: Diabetic ketoacidosis\n"
                "SPECIALTY: Endocrinologia\n"
                "CORE_CONCEPT: Gestione iniziale della chetoacidosi diabetica (fluidi e potassio prima dell'insulina)\n"
                "BRIEF:\nLinee guida ADA/EASD: se K+ < 3.3 mEq/L rimandare l'insulina e infondere cristalloidi + KCl.",
                [{"title": "ADA/EASD DKA Consensus", "url": "https://diabetesjournals.org/care/dka"}],
            ),
            ("L'insulina sposta K+ nello spazio intracellulare tramite pompa Na+/K+ ATPasi.", []),
        ]

        card1 = ExtractedCard(
            cid=501, nid=50, deck_name="Endocrino", model_name="Basic",
            tags=["DKA"], front_text="DKA: quando ritardare l'insulina?",
            back_text="Se K+ < 3.3 mEq/L, prima idratazione e KCl EV.",
            full_text="Fronte: DKA: quando ritardare l'insulina?\nRetro: Se K+ < 3.3 mEq/L, prima idratazione e KCl EV.",
            topic_hint="Chetoacidosi diabetica", lapses=2, card_state="mature",
        )
        card2 = ExtractedCard(
            cid=502, nid=51, deck_name="Cardio", model_name="Basic",
            tags=["SCA"], front_text="STEMI: tempo porta-palloncino?",
            back_text="Angioplastica primaria entro 120 minuti.",
            full_text="Fronte: STEMI\nRetro: PCI entro 120 min",
            topic_hint="STEMI", lapses=0, card_state="mature",
        )
        card3_susp = ExtractedCard(
            cid=503, nid=52, deck_name="Cardio", model_name="Basic",
            tags=["SCA"], front_text="Sospesa", back_text="Sospesa",
            full_text="Sospesa", topic_hint="Sospesa", lapses=4, card_state="suspended",
        )

        settings = load_settings()
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card1],
            settings=settings,
            source_mode="hybrid",
            difficulty="Esperto",
            question_type="therapy",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(len(q["opzioni"]), 5)
        self.assertEqual(sum(1 for o in q["opzioni"] if o["corretta"]), 1)
        self.assertEqual(q["sources"][0]["source_type"], "web_search")
        self.assertEqual(q["sources"][0]["url"], "https://diabetesjournals.org/care/dka")
        # Fused Step 1+2 verification: only 1 chat_with_search + 1 Structured Output chat_json call!
        self.assertEqual(fake_llm.chat_json.call_count, 1)
        self.assertIn("response_schema", fake_llm.chat_json.call_args.kwargs)

        reply = answer_ssm_tutor_chat(fake_llm, "gemini::gemini-2.5-flash", q, None, [], "Perché il potassio scende?", use_web_search=True)
        self.assertIn("Na+/K+", reply)

        # Multi-deck session title does NOT show only 1 deck name and respects ui_language!
        sess = QBankSession.create_from_cards([card1, card2, card3_susp], settings=settings)
        self.assertIn("2 decks", sess.title)
        sess_it = QBankSession.create_from_cards([card1, card2, card3_susp], settings={**settings, "ui_language": "it"})
        self.assertIn("2 mazzi", sess_it.title)
        self.assertTrue(sess.quiz_params["exclude_suspended"])
        self.assertEqual(sess.get_pool_stats()["suspended_count"], 1)
        self.assertEqual(sess.get_pool_stats()["total"], 2)  # Excludes suspended by default!

        # Combined filter: lapsed + exclude_suspended=True -> only card1 (nid 50), NOT suspended card3 (nid 52)!
        sess.update_quiz_params({"card_filter": "lapsed", "question_language": "en"})
        self.assertEqual(sess.quiz_params["question_language"], "en")
        self.assertEqual(sess.get_pool_stats()["matching"], 1)

        s0 = sess.append_next_question_slot(seed=1)
        self.assertIsNotNone(s0)
        assert s0 is not None
        self.assertEqual(s0.seed_cards[0]["nid"], 50)
        s0.status = "ready"
        s0.question = q

        corr_ltr = q["correct_letter"]
        wrong_ltr = next(o["letter"] for o in q["opzioni"] if not o["corretta"])
        sess.select_option(0, corr_ltr)
        self.assertTrue(sess.submit_answer(0))

        # Generate Q2 and directly Reveal Solution without answering!
        sess.update_quiz_params({"card_filter": "all"})
        s1 = sess.append_next_question_slot(seed=2)
        self.assertIsNotNone(s1)
        assert s1 is not None
        s1.status = "ready"
        s1.question = q
        # Even if user clicked an option before deciding to reveal solution directly, reveal_solution clears selected_letter
        sess.select_option(1, wrong_ltr)
        self.assertTrue(sess.reveal_solution(1))
        self.assertTrue(sess.slots[1].submitted)
        self.assertTrue(sess.slots[1].revealed_without_answer)
        self.assertIsNone(sess.slots[1].selected_letter)
        self.assertIsNone(sess.slots[1].is_correct)
        self.assertFalse(sess.reveal_solution(1))

        summ = sess.compute_summary()
        self.assertEqual(summ["answered_count"], 1)
        self.assertEqual(summ["correct_count"], 1)
        self.assertEqual(summ["revealed_count"], 1)
        self.assertAlmostEqual(summ["accuracy_pct"], 100.0)

        reloaded = QBankSession.load(sess.session_id)
        self.assertIsNotNone(reloaded)
        assert reloaded is not None
        self.assertTrue(reloaded.slots[1].revealed_without_answer)
        self.assertEqual(reloaded.compute_summary()["revealed_count"], 1)

    def test_reusable_media_cache_and_multi_projection_pairing(self):
        cache_dir = Path(_TEST_TMP_DIR.name) / "media_multi_test"
        prov = OpenAccessMediaProvider(cache_dir=cache_dir)

        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2048)
        fake_cands = [
            {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/pneumonia_pa.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:Pneumonia_PA.png",
                "license_name": "CC BY-SA 4.0",
                "author": "Dr. Radiologist",
                "title": "Right lower lobe pneumonia PA chest x-ray.png",
                "description": "Posteroanterior (PA) chest radiograph showing right lower lobe pneumonia consolidation.",
                "meta_blob": "right lower lobe pneumonia pa chest x-ray posteroanterior chest radiograph consolidation",
                "width": 1200,
                "height": 1200,
                "pmcid": "",
            },
            {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/pneumonia_lat.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:Pneumonia_Lat.png",
                "license_name": "CC BY-SA 4.0",
                "author": "Dr. Radiologist",
                "title": "Right lower lobe pneumonia lateral chest x-ray.png",
                "description": "Lateral view chest radiograph confirming right lower lobe pneumonia consolidation.",
                "meta_blob": "right lower lobe pneumonia lateral view chest x-ray radiograph consolidation",
                "width": 1200,
                "height": 1200,
                "pmcid": "",
            },
        ]

        rep_case_1 = {
            "titolo_esame": "RX Torace in 2 proiezioni (PA e LL)",
            "categoria": "Imaging",
            "referto_descrittivo": "Addensamento parenchimale basale destro compatibile con polmonite in paziente di 68 anni.",
        }
        rep_case_2 = {
            "titolo_esame": "Chest X-ray PA + Lateral",
            "categoria": "Imaging",
            "referto_descrittivo": "Consolidamento polmonare lobare inferiore sinistro (polmonite) in donna di 41 anni.",
        }

        with (
            patch.object(prov, "_search_wikipedia_images", return_value=[]) as m_wiki,
            patch.object(prov, "_search_commons", return_value=fake_cands) as m_comm,
            patch.object(prov, "_search_openi", return_value=[]) as m_openi,
            patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)),
        ):
            imgs1 = prov.fetch_all_for_report(rep_case_1, secret_diagnosis="Polmonite", lang="it")
            self.assertEqual(len(imgs1), 2)
            labels1 = {im["view_label"] for im in imgs1}
            self.assertIn("Proiezione frontale (PA/AP)", labels1)
            self.assertIn("Proiezione latero-laterale (LL)", labels1)
            self.assertTrue(all(media_to_data_uri(im, allowed_dir=cache_dir / "images").startswith("data:image/png;base64,") for im in imgs1))

            calls_after_first = m_comm.call_count
            # Second differently worded report in English hits canonical cache (0 network calls) AND re-localizes view_label!
            imgs2 = prov.fetch_all_for_report(rep_case_2, secret_diagnosis="Pneumonia", lang="en")
            self.assertEqual(len(imgs2), 2)
            self.assertEqual(m_comm.call_count, calls_after_first)
            self.assertEqual(m_wiki.call_count, 1)
            self.assertEqual(m_openi.call_count, 1)
            labels2 = {im["view_label"] for im in imgs2}
            self.assertIn("Frontal view (PA/AP)", labels2)
            self.assertIn("Lateral view", labels2)
            self.assertEqual(prov.get_cache_stats()["cached_patterns"], 1)

        # Negative misses MUST NOT write disk JSON bloat
        with (
            patch.object(prov, "_search_wikipedia_images", return_value=[]),
            patch.object(prov, "_search_commons", return_value=[]),
            patch.object(prov, "_search_openi", return_value=[]),
        ):
            miss = prov.fetch_all_for_report(
                {"titolo_esame": "RX Torace", "categoria": "Imaging", "referto_descrittivo": "Pneumotorace massivo destro."},
                lang="it",
            )
            self.assertEqual(miss, [])
            self.assertEqual(prov.get_cache_stats()["cached_patterns"], 1)

    def test_languages_ui_scale_theme_txt_and_no_deck_name_in_topbar(self):
        s = load_settings()
        s["ui_language"] = "en"
        s["question_language"] = "auto"
        s["ui_scale"] = "xlarge"
        saved = save_settings(s)
        self.assertEqual(saved["ui_language"], "en")
        self.assertEqual(resolve_question_language(saved["question_language"], saved["ui_language"]), "en")
        self.assertEqual(resolve_question_language("fr", "en"), "fr")
        self.assertEqual(saved["ui_scale"], "xlarge")

        # UI strings localize live across languages (clean executive copy without emoji clutter)
        self.assertEqual(get_qbank_ui_strings("en")["btn_reveal"], "Show solution")
        self.assertEqual(get_qbank_ui_strings("it")["btn_reveal"], "Mostra soluzione")

        # Exact theme.txt colors in QBank CSS + uniform button heights + Patient SVG grid + no deck name
        for token in ("#33AEBF", "#00C49A", "#008E72", "#171717", "#202020", "#45464b", "#f1f2f4", "#202124", "#e3e4e7"):
            self.assertIn(token, QBANK_HEAD_CSS)
        self.assertIn("height: 2.15rem;", QBANK_HEAD_CSS)
        self.assertIn("border: 1px solid transparent;", QBANK_HEAD_CSS)
        self.assertIn(".clinical-grid", QBANK_HEAD_CSS)
        self.assertIn("html.scale-xlarge", QBANK_HEAD_CSS)
        self.assertIn("media-gallery", QBANK_HEAD_CSS)
        self.assertIn('<div class="brand-title">ClinSym</div>', QBANK_SCRIPT_JS)
        self.assertNotIn("ClinSym <span", QBANK_SCRIPT_JS)
        self.assertNotIn("show_patient_svg", QBANK_SCRIPT_JS)
        self.assertIn("_patient_svg_uri", QBANK_SCRIPT_JS)
        self.assertIn("source-title-link", QBANK_SCRIPT_JS)
        self.assertIn("exclude_suspended", QBANK_SCRIPT_JS)
        self.assertIn("question_language", QBANK_SCRIPT_JS)
        self.assertIn("revealSolution", QBANK_SCRIPT_JS)

    def test_removed_features_no_ollama_no_scraping_enforced(self):
        """Ensure Ollama, web scraping modules, and all removed legacy features/copy are absent."""
        self.assertFalse((ROOT / "clinsym_for_anki" / "core" / "msd_source.py").exists())
        self.assertFalse((ROOT / "clinsym_for_anki" / "core" / "guidelines_source.py").exists())
        self.assertTrue((ROOT / "clinsym_for_anki" / "core" / "patient_svg.py").exists())

        all_addon_files = list((ROOT / "clinsym_for_anki").rglob("*.py")) + [
            ROOT / "clinsym_for_anki" / "config.json",
            ROOT / "clinsym_for_anki" / "config.md",
            ROOT / "clinsym_for_anki" / "assets" / "logo_universal.svg",
        ]
        forbidden_tokens = [
            "ClinSym SSM",
            "Esame SSM",
            "Punteggio SSM",
            "labModal",
            "timerText",
            "toggleFlag",
            "hammers_difficulty",
            "🔨",
            "created_cards_deck",
            "missed_card_tag",
            "tag_missed_cards",
            "ssm_scoring_enabled",
            "build_remediation_flashcard",
            "LAB_REFERENCE_VALUES",
            "ollama_url",
            "ollama_enabled",
            "show_patient_svg",
            "Illustrazione clinica del paziente",
            "msd_source",
            "guidelines_source",
            "Onigiri",
            "onigiri",
            "(incluse doppie proiezioni)",
            "chk_excl_susp_def",
            "brand-sub",
            "btn_hide",
        ]
        for fp in all_addon_files:
            content = fp.read_text(encoding="utf-8")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, content, f"Forbidden token {tok!r} found in {fp.name}")

    def test_audit_security_resilience_and_regressions(self):
        client = LLMClient(gemini_api_key="AIzaSySecretKey1234567890")
        captured: dict[str, object] = {}

        def _fake_get(url, params=None, headers=None, timeout=4.5, **kw):
            captured["params"] = params
            captured["headers"] = headers
            return HttpResponse(200, json.dumps({"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]}).encode())

        with patch.object(client._session, "get", side_effect=_fake_get):
            st = client.check_gemini_status(force_refresh=True)
            self.assertTrue(st["online"])
            self.assertEqual((captured["headers"] or {}).get("x-goog-api-key"), "AIzaSySecretKey1234567890")
            self.assertNotIn("key", captured["params"] or {})

        redacted = redact_secrets("GET https://api.example?key=AIzaSySecretKey1234567890 failed", ("AIzaSySecretKey1234567890",))
        self.assertNotIn("AIzaSySecretKey1234567890", redacted)
        self.assertIn("[REDACTED]", redacted)

        with self.assertRaises(ValueError):
            validate_http_url("file:///etc/passwd")
        s = load_settings()
        s["active_doc_hashes"] = ["../sessions", "a" * 32]
        s["gemini_api_key"] = "AIzaSyPrivateKey987654"
        s["selected_model"] = "gemma4:latest"  # Stale Ollama model MUST be dropped!
        saved = save_settings(s)
        self.assertEqual(saved["selected_model"], "")
        self.assertEqual(saved["active_doc_hashes"], ["a" * 32])
        if os.name == "posix":
            self.assertEqual(SETTINGS_FILE.stat().st_mode & 0o777, 0o600)

        rag = LocalRAGEngine(llm_client=LLMClient(gemini_api_key=""), cache_dir=Path(_TEST_TMP_DIR.name) / "rag_sec")
        self.assertFalse(rag.is_cached("../sessions"))
        with self.assertRaises(ValueError):
            rag._doc_folder("../sessions")
        rag.delete_cached_document("../sessions")

        self.assertEqual(media_to_data_uri({"local_path": str(SETTINGS_FILE)}), "")

        buf_xxe = io.BytesIO()
        with zipfile.ZipFile(buf_xxe, "w") as zf:
            zf.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><w:document/>')
        with self.assertRaises(ValueError):
            parse_document("evil.docx", buf_xxe.getvalue())

        lbl, _tone = compute_stability_label({"pa_sistolica": "85 mmHg", "fc": "N/D", "spo2": "96%", "fr": "16", "gcs": "15"})
        self.assertIn("CRITICO", lbl)

        ega_no_false = get_report_ega_svg(
            {
                "titolo_esame": "Emogasanalisi Arteriosa",
                "tipo_grafico": "ega",
                "dati_grafico": {},
                "valori_tabella": [
                    {"parametro": "SpO2", "valore": "99", "unita": "%"},
                    {"parametro": "Phosphorus", "valore": "4.2", "unita": "mg/dL"},
                    {"parametro": "pH", "valore": "7.31", "unita": ""},
                ],
            }
        )
        self.assertIn("7.31", ega_no_false)
        self.assertNotIn("99.0 mmHg", ega_no_false)

        enc = encode_safe_js_json({"txt": "</script><!--\u2028\u2029&>"})
        self.assertNotIn("</script>", enc)
        self.assertNotIn("<!--", enc)
        self.assertNotIn("\u2028", enc)
        self.assertNotIn("\u2029", enc)

        ec = ExtractedCard.from_dict({"front_text": "Solo testo"})
        self.assertEqual(ec.nid, 0)
        self.assertEqual(ec.front_text, "Solo testo")

    def test_qbank_template_bootstrap_and_config(self):
        boot = build_initial_qbank_bootstrap_js({"title": "Test </script> Safe", "is_dark": True})
        self.assertNotIn("</script> Safe", boot)
        self.assertIn("ClinSymApp.updateState", boot)
        self.assertIn("body.dark", QBANK_HEAD_CSS)
        self.assertIn("imgLightbox", QBANK_BODY_HTML)

        manifest = json.loads((ROOT / "clinsym_for_anki" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "ClinSym for Anki")
        cfg = json.loads((ROOT / "clinsym_for_anki" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["ui_language"], "auto")
        self.assertEqual(cfg["question_language"], "auto")
        self.assertEqual(cfg["guideline_profile"], "auto")
        self.assertTrue(cfg["exclude_suspended"])
        self.assertTrue(cfg["gemini_web_search_enabled"])
        self.assertNotIn("ollama_enabled", cfg)
        self.assertNotIn("show_patient_svg", cfg)

    def test_embedded_qbank_js_valid_and_no_global_onigiri_patches(self):
        forbidden_attrs = {
            "top_toolbar_did_init_links",
            "deck_browser_will_render_content",
            "_showBottom",
        }
        for py_file in (ROOT / "clinsym_for_anki").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden_attrs, f"Forbidden attr {node.attr} in {py_file}")
                    if node.attr == "setStyleSheet" and isinstance(node.value, ast.Name) and node.value.id in ("QApplication", "app"):
                        self.fail(f"Forbidden global QApplication.setStyleSheet in {py_file}")

    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_embedded_qbank_js_syntax_node(self):
        js = re.sub(r"</?script[^>]*>", "", QBANK_SCRIPT_JS).strip()
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
            tf.write(js)
            tf.flush()
            proc = subprocess.run(["node", "--check", tf.name], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"JS syntax error: {proc.stderr}")

    def test_mocked_anki_hooks_and_strict_pyqt6_enums(self):
        import enum
        import importlib
        import types

        fake_aqt = types.ModuleType("aqt")
        fake_qt = types.ModuleType("aqt.qt")
        fake_hooks = types.ModuleType("aqt.gui_hooks")
        fake_utils = types.ModuleType("aqt.utils")
        fake_theme = types.ModuleType("aqt.theme")
        fake_webview = types.ModuleType("aqt.webview")

        class _HookList(list):
            pass

        class _DummyWidget:
            def __init__(self, *args, **kwargs):
                self.triggered = MagicMock()
                self.clicked = MagicMock()
                self.actions_added = []

            def addAction(self, act):
                self.actions_added.append(act)
                return MagicMock()

            def addSeparator(self):
                pass

            def setIcon(self, _ic):
                pass

            def setShortcut(self, _sc):
                pass

            def setObjectName(self, _n):
                pass

            def setToolTip(self, _t):
                pass

            def setStyleSheet(self, _s):
                pass

        fake_hooks.browser_menus_did_init = _HookList()
        fake_hooks.browser_will_show_context_menu = _HookList()
        fake_hooks.browser_sidebar_will_show_context_menu = _HookList()
        fake_hooks.theme_did_change = _HookList()
        fake_hooks.profile_will_close = _HookList()

        for name in (
            "QAction", "QApplication", "QCheckBox", "QComboBox", "QDialog", "QFileDialog",
            "QFormLayout", "QFrame", "QGridLayout", "QGroupBox", "QHBoxLayout", "QIcon",
            "QKeySequence", "QLabel", "QLineEdit", "QListWidget", "QListWidgetItem",
            "QMainWindow", "QMenu", "QPalette", "QProgressBar", "QPushButton",
            "QScrollArea", "QSize", "QSizePolicy", "QSpinBox", "QTabWidget", "QThread",
            "QTimer", "Qt", "QVBoxLayout", "QWidget",
        ):
            setattr(fake_qt, name, type(name, (_DummyWidget,), {}))
        fake_qt.pyqtSignal = lambda *a, **kw: MagicMock()
        fake_webview.AnkiWebView = type("AnkiWebView", (_DummyWidget,), {})
        fake_theme.theme_manager = MagicMock(night_mode=True)
        fake_utils.openLink = MagicMock()
        fake_utils.askUser = MagicMock(return_value=True)
        fake_utils.showInfo = MagicMock()
        fake_utils.showWarning = MagicMock()
        fake_utils.tooltip = MagicMock()

        fake_mw = MagicMock()
        fake_mw._clinsym_tools_menu_added = False
        fake_aqt.mw = fake_mw
        fake_aqt.gui_hooks = fake_hooks
        fake_aqt.dialogs = MagicMock()
        fake_aqt.qt = fake_qt
        fake_aqt.utils = fake_utils
        fake_aqt.theme = fake_theme
        fake_aqt.webview = fake_webview

        with patch.dict(
            sys.modules,
            {
                "aqt": fake_aqt,
                "aqt.qt": fake_qt,
                "aqt.gui_hooks": fake_hooks,
                "aqt.utils": fake_utils,
                "aqt.theme": fake_theme,
                "aqt.webview": fake_webview,
            },
        ):
            bi = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(bi)
            bi._HOOKS_REGISTERED = False
            bi.register_hooks()
            self.assertEqual(len(fake_hooks.browser_menus_did_init), 1)
            self.assertEqual(len(fake_hooks.browser_will_show_context_menu), 1)
            self.assertEqual(len(fake_hooks.browser_sidebar_will_show_context_menu), 1)
            self.assertEqual(len(fake_hooks.theme_did_change), 1)
            self.assertEqual(len(fake_hooks.profile_will_close), 1)
            fake_mw.form.menuTools.addMenu.assert_called_once()

            class _FakeItem:
                def __init__(self, t, fn):
                    self.item_type = t
                    self.full_name = fn

            self.assertEqual(bi._resolve_sidebar_search(_FakeItem("DECK", "Cardio::SCA"))[0], 'deck:"Cardio::SCA"')
            self.assertEqual(bi._resolve_sidebar_search(_FakeItem("TAG", "Medicina"))[0], 'tag:"Medicina"')
            self.assertEqual(bi._resolve_sidebar_search(_FakeItem("DECK_ROOT", ""))[0], "")
            self.assertEqual(bi._resolve_sidebar_search(_FakeItem("TAG_NONE", ""))[0], "")

            fake_browser = MagicMock()
            fake_browser._clinsym_btn_injected = False
            fake_browser.selectedCards.return_value = [1, 2, 3]
            bi.on_browser_menus_did_init(fake_browser)
            fake_browser.form.menubar.addMenu.assert_called_once()

            ctx_menu = _DummyWidget()
            bi.on_browser_will_show_context_menu(fake_browser, ctx_menu)
            self.assertEqual(len(ctx_menu.actions_added), 2)

            class _EchoMode(enum.Enum):
                Password = 2

            class _ColorRole(enum.Enum):
                Window = 10

            class _DialogCode(enum.Enum):
                Accepted = 1

            fake_qt.QLineEdit.EchoMode = _EchoMode
            fake_qt.QPalette.ColorRole = _ColorRole
            fake_qt.QDialog.DialogCode = _DialogCode
            self.assertFalse(hasattr(fake_qt.QLineEdit, "Password"))
            self.assertFalse(hasattr(fake_qt.QPalette, "Window"))

            theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
            self.assertEqual(theme_mod.qt_dialog_accepted(), 1)
            fake_theme.theme_manager.night_mode = False
            fake_col = MagicMock()
            fake_col.isValid.return_value = True
            fake_col.lightness.return_value = 30
            fake_pal = MagicMock()
            fake_pal.color.return_value = fake_col
            fake_app = MagicMock()
            fake_app.palette.return_value = fake_pal
            fake_qt.QApplication.instance = staticmethod(lambda: fake_app)
            self.assertFalse(theme_mod.is_dark_mode({"theme_mode": "auto"}))
            fake_theme.theme_manager = object()
            self.assertTrue(theme_mod.is_dark_mode({"theme_mode": "auto"}))
            fake_pal.color.assert_called_once_with(_ColorRole.Window)

            qss_dark = theme_mod.get_scoped_dialog_stylesheet(True, ui_scale="xlarge")
            qss_light = theme_mod.get_scoped_dialog_stylesheet(False, ui_scale="compact")
            self.assertIn("#171717", qss_dark)
            self.assertIn("#202020", qss_dark)
            self.assertIn("#33AEBF", qss_dark)
            self.assertIn("#00C49A", qss_dark)
            self.assertIn("font-size: 17px;", qss_dark)
            self.assertIn("#ffffff", qss_light)
            self.assertIn("font-size: 12px;", qss_light)

    def test_audit_fixes_regression_suite(self):
        # 1. Corrupt session_history.json MUST recover from disk instead of wiping valid sessions!
        clear_all_sessions()
        for i in range(4):
            sid = f"sess_recover_{i:02d}"
            save_session_snapshot(
                sid,
                {"session_id": sid, "title": f"Rec {i}", "created_at": 1700001000.0 + i, "total_questions": 1, "items": []},
            )
        HISTORY_FILE.write_text("{corrupt-json!!!", encoding="utf-8")
        rebuilt = load_session_history()
        self.assertEqual(len(rebuilt), 4)
        save_session_snapshot(
            "sess_recover_04",
            {"session_id": "sess_recover_04", "title": "Rec 4", "created_at": 1700001004.0, "total_questions": 1, "items": []},
        )
        self.assertEqual(len(load_session_history()), 5)
        self.assertTrue(session_snapshot_exists("sess_recover_00"))

        # 2. Orthogonal is_suspended with mature & new_learning + order-independent sibling merge
        col = FakeCollection()
        n_mat_susp = FakeNote(201, ["Carta matura sospesa", "Dettaglio clinico"], ["Cardio"], ["Front", "Back"], model_name="Basic")
        n_new_susp = FakeNote(202, ["Carta nuova sospesa", "Dettaglio clinico"], ["Cardio"], ["Front", "Back"], model_name="Basic")
        n_sib = FakeNote(203, ["{{c1::Scompenso}} con {{c2::edemi}}", "Terapia"], ["Cardio"], ["Text", "Back Extra"])
        col.add(FakeCard(2001, n_mat_susp, did=1, lapses=0, ivl=40, queue=-1, ctype=2))  # mature & suspended
        col.add(FakeCard(2002, n_new_susp, did=1, lapses=0, ivl=0, queue=-1, ctype=0))   # new & suspended
        col.add(FakeCard(2003, n_sib, did=1, ord_=0, lapses=0, ivl=30, queue=-1, ctype=2))  # suspended sibling
        col.add(FakeCard(2004, n_sib, did=1, ord_=1, lapses=0, ivl=30, queue=2, ctype=2))   # active sibling

        # Order A: suspended sibling first, active second -> merged note MUST stay active (is_suspended=False)
        cards_a = extract_cards_from_anki_collection(col, card_ids=[2001, 2002, 2003, 2004], deduplicate_notes=True)
        # Order B: active sibling first, suspended second -> identical result!
        cards_b = extract_cards_from_anki_collection(col, card_ids=[2001, 2002, 2004, 2003], deduplicate_notes=True)
        sib_a = next(c for c in cards_a if c.nid == 203)
        sib_b = next(c for c in cards_b if c.nid == 203)
        self.assertFalse(sib_a.is_suspended)
        self.assertFalse(sib_b.is_suspended)

        mat_excl = filter_extracted_cards(cards_a, "mature", exclude_suspended=True)
        mat_incl = filter_extracted_cards(cards_a, "mature", exclude_suspended=False)
        self.assertEqual({c.nid for c in mat_excl}, {203})
        self.assertEqual({c.nid for c in mat_incl}, {201, 203})
        new_excl = filter_extracted_cards(cards_a, "new_learning", exclude_suspended=True)
        new_incl = filter_extracted_cards(cards_a, "new_learning", exclude_suspended=False)
        self.assertEqual(new_excl, [])
        self.assertEqual([c.nid for c in new_incl], [202])

        # 3. _split_inline_rationale preserves clinical subtypes like (Stanford tipo A) vs (Stanford tipo B)
        t_a, e_a = _split_inline_rationale("Dissezione aortica (Stanford tipo A)")
        t_b, e_b = _split_inline_rationale("Dissezione aortica (Stanford tipo B)")
        self.assertEqual(t_a, "Dissezione aortica (Stanford tipo A)")
        self.assertEqual(t_b, "Dissezione aortica (Stanford tipo B)")
        self.assertNotEqual(t_a, t_b)
        self.assertEqual(e_a, "")
        self.assertEqual(e_b, "")
        # Actual parenthetical leaked rationale IS stripped!
        t_leak, e_leak = _split_inline_rationale("Dissezione aortica (corretta perché il paziente presenta dolore toracico lacerante e polsi asimmetrici)")
        self.assertEqual(t_leak, "Dissezione aortica")
        self.assertIn("corretta perché", e_leak)

        # 4. Localized spoiler sanitizer & 4-char acronym redaction
        redacted_en = _sanitize_spoiler("Patient presents with obvious STEMI pattern on ECG.", "Inferior myocardial infarction (STEMI)", lang="en")
        self.assertIn("suspected clinical condition", redacted_en)
        self.assertNotIn("STEMI", redacted_en)

        # 5. Gemini 3.x thinkingLevel vs Gemini 2.5 thinkingBudget + thought-only retry
        client = LLMClient(gemini_api_key="AIzaSyTestKey1234567890")
        seen_bodies: list[dict] = []

        def _fake_gemini3_post(url, headers=None, json=None, timeout=120, **kw):
            seen_bodies.append(__import__("copy").deepcopy(json))
            if len(seen_bodies) == 1:
                # Thought-only first response triggers clean retry without thinking
                return HttpResponse(200, __import__("json").dumps({
                    "candidates": [{"content": {"parts": [{"text": "internal thought", "thought": True}]}}]
                }).encode("utf-8"))
            return HttpResponse(200, __import__("json").dumps({
                "candidates": [{"content": {"parts": [{"text": "Risposta clinica definitiva."}]}}]
            }).encode("utf-8"))

        with patch.object(client._session, "post", side_effect=_fake_gemini3_post):
            txt = client.chat("gemini::gemini-3-flash-preview", [{"role": "user", "content": "Caso"}], think=True, thinking_level="high")
        self.assertEqual(txt, "Risposta clinica definitiva.")
        self.assertEqual(seen_bodies[0]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "high"})
        self.assertEqual(seen_bodies[1]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "minimal"})

        # 6. Tutor AI includes vitals, workup & guidelines and surfaces web citations
        fake_tutor_llm = MagicMock(spec=LLMClient)
        fake_tutor_llm.chat_with_search.return_value = (
            "L'angio-TC conferma la dissezione.",
            [{"title": "ESC 2024 Aortic Guidelines", "url": "https://www.escardio.org/aorta"}],
        )
        tutor_q = {
            "titolo_catalogo": "Dolore toracico lacerante",
            "vignetta_clinica": {"presentazione_e_anamnesi": "Uomo 64 anni.", "esame_obiettivo": "Polso radiale asimmetrico."},
            "parametri_vitali": {"pa_sistolica": 195, "pa_diastolica": 105, "fc": 104, "spo2": 97, "fr": 20, "tc": 36.6, "gcs": 15},
            "esami_effettuati": [{"titolo_esame": "Angio-TC torace", "referto_descrittivo": "Flap intimale in aorta ascendente."}],
            "domanda": "Gestione?",
            "opzioni": [{"letter": "A", "testo": "Chirurgia urgente", "corretta": True, "spiegazione": "Tipo A è emergenza chirurgica."}],
            "sintesi_diagnostico_terapeutica": "Controllo PA/FC e cardiochirurgia.",
        }
        tutor_ans = answer_ssm_tutor_chat(
            fake_tutor_llm,
            "gemini::gemini-2.5-flash",
            tutor_q,
            "A",
            [],
            "Quale target pressorio?",
            lang="it",
            use_web_search=True,
            guideline_profile="it_eu",
        )
        self.assertIn("Fonti web consultate:", tutor_ans)
        self.assertIn("ESC 2024 Aortic Guidelines", tutor_ans)
        sent_msgs = fake_tutor_llm.chat_with_search.call_args.kwargs["messages"]
        self.assertIn("SNLG-ISS", sent_msgs[0]["content"])
        self.assertIn("195/105", sent_msgs[1]["content"])
        self.assertIn("Flap intimale", sent_msgs[1]["content"])

        # 7. Mixed BM25 + semantic RAG docs still use dense retrieval for semantic docs
        rag_llm = MagicMock(spec=LLMClient)
        rag_llm.embed_texts.side_effect = lambda texts, model="", **kw: [[1.0, 0.0] if "troponina" in t.lower() else [0.0, 1.0] for t in texts]
        rag = LocalRAGEngine(llm_client=rag_llm, cache_dir=Path(_TEST_TMP_DIR.name) / "rag_mixed")
        m_bm25 = rag.index_file("doc_bm25.md", b"# Nefro\n\nGlomerulonefrite con ematuria e cilindri ematici.", embed_model="bm25_only")
        m_sem = rag.index_file("doc_sem.md", b"# Cardio\n\nElevazione della troponina ad alta sensibilita nell'infarto miocardico acuto.", embed_model="gemini::gemini-embedding-001")
        self.assertEqual(m_sem["embed_dim"], 2)
        hits = rag.retrieve_matching_chunks(
            [m_bm25["doc_hash"], m_sem["doc_hash"]],
            "troponina infarto",
            embed_model="gemini::gemini-embedding-001",
            top_k=2,
        )
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].source_file, "doc_sem.md")
        # Confirm query embedding actually ran (was NOT downgraded to pure BM25 by the co-active bm25_only doc)
        self.assertGreaterEqual(rag_llm.embed_texts.call_count, 2)

        # 8. Localized English stability badge & EGA SVG
        lbl_en, tone_en = compute_stability_label({"pa_sistolica": 80, "fc": 135, "spo2": 86, "fr": 30, "gcs": 13}, lang="en")
        self.assertIn("CRITICAL", lbl_en)
        self.assertEqual(tone_en, "red")
        ega_en = get_report_ega_svg(
            {"titolo_esame": "Arterial Blood Gas", "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.22, "ega_paco2": 26, "ega_hco3": 10, "ega_lattati": 4.5}},
            is_dark=False,
            lang="en",
        )
        self.assertIn("ARTERIAL BLOOD GAS (ABG)", ega_en)
        self.assertIn("Reference", ega_en)
        self.assertIn("Lactate", ega_en)

        # 9. discard_error_slot releases unused_nids AND deletes empty snapshot
        sess = QBankSession.create_from_cards(cards_a[:2], settings=load_settings())
        sess.update_quiz_params({"exclude_suspended": False})
        s0 = sess.append_next_question_slot(seed=1)
        assert s0 is not None
        used_nid = s0.seed_cards[0]["nid"]
        s0.status = "error"
        sess.save()
        self.assertTrue(session_snapshot_exists(sess.session_id))
        self.assertTrue(sess.discard_error_slot(0))
        self.assertEqual(len(sess.slots), 0)
        self.assertNotIn(used_nid, sess.used_nids)
        self.assertFalse(session_snapshot_exists(sess.session_id))

    def test_v2_structured_outputs_vision_fts5_rrf_pdf_cmap_and_incremental_dom(self):
        # 1. Gemini Structured Outputs responseSchema + 400 fallback
        client = LLMClient(gemini_api_key="AIzaSySchemaTestKey123456")
        req_bodies: list[dict] = []

        def _fake_schema_post(url, headers=None, json=None, timeout=90, **kw):
            req_bodies.append(__import__("copy").deepcopy(json))
            if len(req_bodies) == 1:
                return HttpResponse(400, b'{"error": {"message": "Invalid responseSchema nesting"}}')
            return HttpResponse(200, __import__("json").dumps({
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
            }).encode("utf-8"))

        with patch.object(client._session, "post", side_effect=_fake_schema_post):
            out = client.chat_json(
                "gemini::gemini-2.5-flash",
                [{"role": "user", "content": "Test"}],
                response_schema={"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}},
            )
        self.assertTrue(out["ok"])
        self.assertIn("responseSchema", req_bodies[0]["generationConfig"])
        self.assertNotIn("responseSchema", req_bodies[1]["generationConfig"])
        self.assertEqual(req_bodies[1]["generationConfig"]["responseMimeType"], "application/json")

        # 2. AI media_query_en + Flash-Lite Vision Reranking (rejects spoiler, confirms 2 complementary views)
        prov = OpenAccessMediaProvider(cache_dir=Path(_TEST_TMP_DIR.name) / "media_vision_test")
        fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 2048)
        vis_cands = [
            {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/spoiler_arrow_cxr.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:Spoiler.png",
                "license_name": "CC BY-SA 4.0", "author": "Dr A",
                "title": "Pneumothorax chest x-ray labeled.png",
                "description": "Chest x-ray showing pneumothorax.",
                "meta_blob": "pneumothorax chest x-ray radiograph frontal",
                "width": 900, "height": 900, "pmcid": "",
            },
            {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/clean_pa_cxr.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:CleanPA.png",
                "license_name": "CC BY-SA 4.0", "author": "Dr B",
                "title": "Pneumothorax chest radiograph PA.png",
                "description": "Posteroanterior chest radiograph pneumothorax.",
                "meta_blob": "pneumothorax chest radiograph x-ray pa frontal",
                "width": 900, "height": 900, "pmcid": "",
            },
            {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/clean_lat_cxr.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:CleanLat.png",
                "license_name": "CC BY-SA 4.0", "author": "Dr B",
                "title": "Pneumothorax chest radiograph lateral.png",
                "description": "Lateral chest radiograph pneumothorax.",
                "meta_blob": "pneumothorax chest radiograph x-ray lateral",
                "width": 900, "height": 900, "pmcid": "",
            },
        ]
        fake_vis_llm = MagicMock(spec=LLMClient)
        fake_vis_llm.has_gemini_key = True
        fake_vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
        # Reject whichever candidate is the spoiler ("labeled"), pick clean PA (frontal) + lateral
        def _mock_vision_select(**kw):
            u_prompt = str(kw.get("user_prompt") or "")
            out_sel = []
            for line in u_prompt.splitlines():
                m_idx = re.match(r"^#(\d+):\s*title=(.+?)\s*\|\s*hint=(\S+)", line.strip())
                if not m_idx:
                    continue
                idx_n = int(m_idx.group(1))
                ttl_l = m_idx.group(2).lower()
                hint_v = m_idx.group(3).lower()
                is_spoiler = "labeled" in ttl_l
                vt = "lateral" if "lateral" in ttl_l or hint_v == "lateral" else "frontal"
                out_sel.append({"index": idx_n, "view_tag": vt, "matches_pathology": True, "has_spoiler_or_arrows": is_spoiler})
            return {"selected": out_sel}

        fake_vis_llm.chat_vision_json.side_effect = _mock_vision_select
        ai_rep = {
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
            patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)),
        ):
            picked = prov.fetch_all_for_report(ai_rep, secret_diagnosis="Pneumotorace", lang="it", llm_client=fake_vis_llm, llm_model="gemini::gemini-2.5-pro")
        self.assertEqual(len(picked), 2)
        self.assertTrue(all("spoiler_arrow" not in p["image_url"] for p in picked))
        self.assertEqual({p["view_tag"] for p in picked}, {"frontal", "lateral"})
        fake_vis_llm.resolve_fast_vision_model.assert_called_once()
        fake_vis_llm.chat_vision_json.assert_called_once()

        # 3. SQLite FTS5 + RRF + Query Embedding Cache
        fts_dir = Path(_TEST_TMP_DIR.name) / "rag_fts5_rrf"
        fts_llm = MagicMock(spec=LLMClient)
        fts_llm.embed_texts.side_effect = lambda texts, model="", **kw: [[1.0, 0.0] if "ipertension" in t.lower() else [0.0, 1.0] for t in texts]
        rag_fts = LocalRAGEngine(llm_client=fts_llm, cache_dir=fts_dir)
        m1 = rag_fts.index_file("cardio_fts.md", "# Ipertensióne Polmonare\n\nL'ipertensione polmonare precapillare presenta PAPm > 20 mmHg e RVP > 2 WU.".encode("utf-8"), embed_model="gemini::gemini-embedding-001")
        self.assertTrue((fts_dir / "rag_fts5.sqlite3").is_file())
        # Query without accent matches accented text via unicode61 remove_diacritics 2!
        h1 = rag_fts.retrieve_matching_chunks([m1["doc_hash"]], "ipertensione polmonare PAPm", embed_model="gemini::gemini-embedding-001", top_k=2)
        self.assertEqual(len(h1), 1)
        calls_after_q1 = fts_llm.embed_texts.call_count
        # Repeated query hits query embedding cache -> 0 additional embed_texts calls!
        h2 = rag_fts.retrieve_matching_chunks([m1["doc_hash"]], "ipertensione polmonare PAPm", embed_model="gemini::gemini-embedding-001", top_k=2)
        self.assertEqual(len(h2), 1)
        self.assertEqual(fts_llm.embed_texts.call_count, calls_after_q1)

        # 4. Cross-platform PDF ToUnicode CMap + Hex string + TJ kerning decoding
        cmap_stream = zlib.compress(
            b"/CIDInit /ProcSet findresource begin\nbegincmap\n"
            b"3 beginbfchar\n<0001> <0045>\n<0002> <0043>\n<0003> <0047>\nendbfchar\n"
            b"endcmap\n"
        )
        text_stream = zlib.compress(
            b"BT /F1 12 Tf [<000100020003> -250 (sopraslivellamento) -200 (ST)] TJ ET"
        )
        fake_cmap_pdf = (
            b"%PDF-1.5\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + cmap_stream + b"\nendstream\nendobj\n"
            b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + text_stream + b"\nendstream\nendobj\n%%EOF"
        )
        doc_cmap = parse_document("ecg_cmap.pdf", fake_cmap_pdf)
        self.assertIn("ECG sopraslivellamento ST", doc_cmap.pages[0].text)

        # 5. Incremental DOM patching, cancelGeneration, and offset highlight persistence
        for token in ("patchSelection", "patchStrike", "patchTutorChat", "cancelGeneration", "data-hl-field"):
            self.assertIn(token, QBANK_SCRIPT_JS)
        c_hl = ExtractedCard(cid=901, nid=901, deck_name="Cardio", model_name="Basic", front_text="Test", back_text="Test", full_text="Test")
        s_hl = QBankSession.create_from_cards([c_hl])
        sl = s_hl.append_next_question_slot(seed=1)
        assert sl is not None
        sl.status = "ready"
        sl.question = {"titolo_catalogo": "T", "opzioni": [{"letter": "A", "testo": "X", "corretta": True, "spiegazione": "Y"}]}
        sl.user_highlights.append({"field": "pres", "start": 10, "end": 22, "text": "dolore acuto"})
        s_hl.save()
        re_hl = QBankSession.load(s_hl.session_id)
        self.assertIsNotNone(re_hl)
        assert re_hl is not None
        self.assertEqual(re_hl.slots[0].user_highlights, [{"field": "pres", "start": 10, "end": 22, "text": "dolore acuto"}])
        self.assertEqual(re_hl.slots[0].status, "ready")

        # 6. Hyper-realistic Patient SVG rendering (demographics, clinical signs, oxygen, zero footer text, zero red aura)
        svg_crit = render_patient_svg(
            {"eta": 71, "sesso": "M", "peso_kg": 88, "altezza_cm": 172, "reparto": "Pronto Soccorso", "colorito_cute": "Itterico e diaforetico", "postura_decubito": "Semiseduto", "motivo_ingresso": "Dolore toracico"},
            {"pa_sistolica": 88, "pa_diastolica": 54, "fc": 124, "fr": 28, "spo2": 89, "tc": 38.7, "gcs": 14, "ossigenoterapia_ingresso": "maschera Venturi 40%"},
            {"esame_obiettivo": "Turgore giugulare destro, miosi bilaterale, ptosi palpebrale destra."},
            is_dark=True,
            lang="it",
        )
        self.assertTrue(svg_crit.startswith("<svg"))
        self.assertIn('viewBox="0 0 280 436"', svg_crit)
        self.assertIn('width="560" height="872"', svg_crit)
        self.assertIn("skinFace", svg_crit)
        self.assertIn("sheetGrad", svg_crit)  # Foreground draped bed sheet
        self.assertNotIn("painGlow", svg_crit)  # Zero confusing red chest aura!
        self.assertIn("#F2E285", svg_crit)  # Icteric sclera!
        self.assertNotIn("BMI", svg_crit)  # Zero footer caption text inside SVG!

        svg_fem = render_patient_svg(
            {"eta": 29, "sesso": "F", "peso_kg": 56, "altezza_cm": 168, "reparto": "Ambulatorio", "colorito_cute": "Roseo"},
            {"pa_sistolica": 118, "pa_diastolica": 74, "fc": 76, "fr": 15, "spo2": 99, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Eritema a farfalla malare."},
            is_dark=False,
            lang="en",
        )
        self.assertNotIn("F • 29 y", svg_fem)  # Zero footer caption text inside SVG!
        self.assertNotIn("painGlow", svg_fem)
        self.assertIn("#C9464A", svg_fem)  # Malar butterfly rash!

        # 7. ZERO synthetic/fake online reference links in cards_only mode!
        fake_co_llm = MagicMock(spec=LLMClient)
        fake_co_llm.has_gemini_key = True
        fake_co_llm.chat_json.return_value = {
            "titolo_catalogo": "Dispnea acuta",
            "specialita": "Pneumologia",
            "question_category": "diagnosis",
            "paziente": {"iniziali": "Sig. R.B.", "eta": 52, "sesso": "M", "reparto": "PS", "motivo_ingresso": "Dispnea"},
            "parametri_vitali": {"pa_sistolica": 110, "pa_diastolica": 70, "fc": 112, "fr": 24, "spo2": 91, "tc": 37.0, "gcs": 15},
            "presentazione_e_anamnesi": "Dispnea improvvisa dopo viaggio aereo.",
            "esame_obiettivo": "Tachicardia sinusale.",
            "esami_effettuati": [],
            "domanda": "Diagnosi più probabile?",
            "opzioni": [
                {"testo": "Embolia polmonare", "corretta": True, "spiegazione": "Quadro tipico."},
                {"testo": "Asma bronchiale", "corretta": False, "spiegazione": "No."},
                {"testo": "Pneumotorace spontaneo", "corretta": False, "spiegazione": "No."},
                {"testo": "Polmonite comunitaria", "corretta": False, "spiegazione": "No."},
                {"testo": "Scompenso cardiaco acuto", "corretta": False, "spiegazione": "No."},
            ],
            "sintesi_diagnostico_terapeutica": "Angio-TC polmonare e anticoagulazione.",
            "perla_clinica": "Valuta probabilità clinica con score di Wells.",
        }
        q_co = generate_ssm_question_from_cards(
            llm=fake_co_llm,
            model="gemini::gemini-2.5-flash",
            cards=[c_hl],
            settings=load_settings(),
            source_mode="cards_only",
            use_open_media=False,
        )
        self.assertEqual(q_co["sources"], [])  # Never fabricate MSD/PubMed/SNLG-ISS links!
        self.assertEqual(q_co["spiegazione_fonti_integrata"], "")

        # 8. Real Google Gemini Web Search groundingChunks + groundingSupports per-source excerpt extraction
        g_llm = LLMClient(gemini_api_key="AIzaSyRealGroundingTestKey123")
        grounding_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": (
                                    "I recettori alfa-1 adrenergici mediano la vasocostrizione arteriolare. "
                                    "Il seno coronarico drena il sangue venoso del miocardio nell'atrio destro. "
                                    "Non raschiare link finti dal testo https://fake-prose-link.example.org/nope"
                                )
                            }
                        ]
                    },
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc1", "title": "nih.gov"}},
                            {"web": {"uri": "https://www.escardio.org/Guidelines/Test", "title": "ESC Guidelines"}},
                        ],
                        "groundingSupports": [
                            {
                                "segment": {"text": "I recettori alfa-1 adrenergici mediano la vasocostrizione arteriolare."},
                                "groundingChunkIndices": [0],
                            },
                            {
                                "segment": {"text": "Il seno coronarico drena il sangue venoso del miocardio nell'atrio destro."},
                                "groundingChunkIndices": [1],
                            },
                        ],
                    },
                }
            ]
        }
        with patch.object(g_llm._session, "post", return_value=HttpResponse(200, json.dumps(grounding_payload).encode("utf-8"))):
            g_txt, g_srcs = g_llm.chat_with_search("gemini::gemini-2.5-flash", [{"role": "user", "content": "Cardio"}])
        self.assertEqual(len(g_srcs), 2)
        self.assertFalse(any("fake-prose-link" in s["url"] for s in g_srcs))
        self.assertEqual(g_srcs[0]["title"], "NIH / National Library of Medicine")  # Humanized from bare "nih.gov"
        self.assertEqual(g_srcs[0]["domain"], "nih.gov")
        self.assertIn("vasocostrizione arteriolare", g_srcs[0]["excerpt"])
        self.assertIn("seno coronarico", g_srcs[1]["excerpt"])

    def test_v2_screenshot_and_multiagent_audit_regressions(self):
        import xml.etree.ElementTree as ET
        from clinsym_for_anki.core.ssm_generator import (
            _clean_short_chip,
            _normalize_consciousness_chip,
            _truncate_sentence_safe,
            analyze_and_search_clinical_context,
        )
        from clinsym_for_anki.core.patient_svg import _detect_scene_mode, _has_affirmative

        # 1. All 6 Patient SVG scenes (bed_supine, bed_fowler, stretcher, chair, wheelchair, standing) + pediatric
        scene_cases = [
            ("bed_supine", {"eta": 62, "sesso": "M", "postura_decubito": "Supino", "reparto": "Medicina Interna"}),
            ("bed_fowler", {"eta": 70, "sesso": "F", "postura_decubito": "Semiseduta (Fowler)", "reparto": "Cardiologia"}),
            ("stretcher", {"eta": 44, "sesso": "M", "postura_decubito": "Su barella", "reparto": "Pronto Soccorso"}),
            ("chair", {"eta": 38, "sesso": "F", "postura_decubito": "Seduta su sedia", "reparto": "Ambulatorio"}),
            ("wheelchair", {"eta": 75, "sesso": "M", "postura_decubito": "In carrozzina", "reparto": "Geriatria"}),
            ("standing", {"eta": 29, "sesso": "F", "postura_decubito": "In piedi, ortostatismo", "reparto": "Ambulatorio"}),
            ("standing", {"eta": 7, "sesso": "M", "postura_decubito": "In piedi", "reparto": "Pediatria"}),
        ]
        for expected_scene, paz in scene_cases:
            got_scene = _detect_scene_mode(paz.get("postura_decubito", ""), paz.get("reparto", ""), "", 15.0)
            self.assertEqual(got_scene, expected_scene)
            svg = render_patient_svg(
                paz,
                {"pa_sistolica": 122, "pa_diastolica": 76, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15, "ossigenoterapia_ingresso": "No"},
                {"esame_obiettivo": "Non si apprezzano edemi declivi, turgore giugulare. Cianosi assente. Ittero non apprezzabile."},
                is_dark=True,
                lang="it",
            )
            root = ET.fromstring(svg)
            self.assertEqual(root.attrib.get("viewBox"), "0 0 280 436")
            self.assertEqual(root.attrib.get("width"), "560")
            self.assertEqual(root.attrib.get("height"), "872")
            self.assertNotIn("painGlow", svg)
            self.assertNotIn("BMI", svg)
            self.assertNotIn("#535D94", svg)  # Negated JVD must NEVER draw
            self.assertNotIn("#6AC4D1", svg)  # "No" oxygen must NEVER draw nasal cannula
            self.assertNotIn("#F2E285", svg)  # Postfix-negated jaundice must NEVER draw

        # Explicit posture beats historical ambulance mention; "pronto" must not trigger prone/bed_supine; stretcher beats gcs<=12
        self.assertEqual(
            _detect_scene_mode("Seduto su sedia", "Ambulatorio", "Arrivato in ambulanza, pronto al colloquio", 15.0),
            "chair",
        )
        self.assertEqual(
            _detect_scene_mode("Su barella", "Pronto Soccorso", "", 9.0),
            "stretcher",
        )
        # Prefix + postfix + comma-separated affirmative clause matching
        self.assertFalse(_has_affirmative("Edemi declivi assenti; turgore giugulare negativo; privo di cianosi.", r"edem\w*|turgore|cianos\w*"))
        self.assertTrue(_has_affirmative("Nega febbre, riferisce dolore addominale intenso.", r"dolore\s+addominal\w*"))

        # 2. _clean_short_chip & _normalize_consciousness_chip (ZERO "..." truncation, strips "(4 parole)") + sentence-safe truncation
        self.assertEqual(_clean_short_chip("Occhialini nasali a 2.5 L/min", max_len=36), "Occhialini nasali a 2.5 L/min")
        self.assertEqual(
            _clean_short_chip("Dip. Medicina Interna e Geriatria — Degenza Ordinaria", max_len=48),
            "Dip. Medicina Interna e Geriatria",
        )
        self.assertEqual(_normalize_consciousness_chip("(4 parole) Vigile e orientato", lang="it"), "Vigile e orientato")
        self.assertEqual(_normalize_consciousness_chip("Vigile (solo a stimolo verbale)", lang="it"), "Vigile (solo a stimolo verbale)")
        self.assertEqual(_normalize_consciousness_chip("Vigile, ma disorientato nel tempo e nello spazio da questa mattina", lang="it"), "Vigile ma confuso")
        self.assertEqual(_normalize_consciousness_chip("Vigile ma disorientato nel tempo e nello spazio per marcata encefalopatia epatica", lang="it"), "Vigile ma disorientato nel tempo")
        self.assertIn("dolore", _normalize_consciousness_chip("Vigile, risponde solo a stimoli dolorosi (AVPU: P) con retrazione", lang="it").lower())
        self.assertIn("pain", _normalize_consciousness_chip("Responds to pain (P on AVPU) with purposeful withdrawal, pupils equal", lang="en").lower())
        self.assertEqual(_normalize_consciousness_chip("Non risponde agli stimoli (AVPU: U) ed è in arresto respiratorio imminente", lang="it"), "Non risponde agli stimoli (AVPU: U)")
        self.assertNotIn("(", _clean_short_chip("Risponde solo allo stimolo doloroso (AVPU: P) con retrazione", max_len=44))
        self.assertFalse(_clean_short_chip("Occhialini nasali a 4 L/min con saturazione target 94%", max_len=42).endswith(" con"))

        from clinsym_for_anki.core.ssm_generator import _default_posture_for_setting
        self.assertEqual(_default_posture_for_setting("Ambulanza 118", 96, 18, "it"), "Supino")
        self.assertEqual(_default_posture_for_setting("Hausarztpraxis", 98, 16, "de"), "Sitzend")
        self.assertEqual(_default_posture_for_setting("Cabinet médical", 98, 16, "fr"), "Assis")
        long_consc = (
            "Vigile e orientato (GCS 15/15) - Eupnoico a riposo in aria ambiente con lungo testo "
            + ("prolisso di controllo clinico " * 20)
        )
        clamped = _normalize_consciousness_chip(long_consc, lang="it")
        self.assertNotIn("...", clamped)
        self.assertNotIn("…", clamped)
        self.assertIn("Vigile e orientato", clamped)
        trunc = _truncate_sentence_safe("Prima frase completa. Seconda frase che risente prevalentemente del flusso.", 42)
        self.assertEqual(trunc, "Prima frase completa.")
        self.assertFalse(trunc.endswith("risente p"))

        # 3. Markdown bold header parsing in analyze_and_search_clinical_context
        fake_ws_llm = MagicMock(spec=LLMClient)
        fake_ws_llm.chat_with_search.return_value = (
            "**TOPIC:** Polmonite da ipersensibilità\n"
            "- **ENGLISH_TOPIC:** Hypersensitivity pneumonitis\n"
            "SPECIALTY: Pneumologia\n"
            "CORE_CONCEPT: Granulomi non necrotizzanti\n"
            "**BRIEF:** Evidenze cliniche ERS/ATS 2020 sulla diagnosi HRCT e BAL.",
            [{"title": "ersjournals.com", "url": "https://erj.ersjournals.com/content/1", "domain": "ersjournals.com"}],
        )
        c_hp = ExtractedCard(cid=910, nid=910, deck_name="Pneumo", model_name="Basic", front_text="Allevatore di colombi", back_text="Polmonite da ipersensibilità", full_text="Allevatore di colombi: polmonite da ipersensibilità")
        t_info, w_brief, w_srcs = analyze_and_search_clinical_context(fake_ws_llm, "gemini::gemini-2.5-flash", [c_hp], "it_eu", "it")
        self.assertEqual(t_info["topic_query"], "Polmonite da ipersensibilità")
        self.assertEqual(t_info["english_guideline_query"], "Hypersensitivity pneumonitis")
        self.assertNotIn("TOPIC:", w_brief)
        self.assertIn("ERS/ATS 2020", w_brief)
        self.assertEqual(len(w_srcs), 1)

        # 4. Inline SVG icons all have explicit width/height + lightbox SVG scaling + Markdown & LaTeX + XSS & zero-drift highlight tests
        self.assertIn(".result-banner svg", QBANK_HEAD_CSS)
        self.assertIn(".lightbox-img.is-svg", QBANK_HEAD_CSS)
        icons_block = QBANK_SCRIPT_JS[QBANK_SCRIPT_JS.index("var ICONS = {") : QBANK_SCRIPT_JS.index("function cleanChipLabel")]
        svg_tags = re.findall(r"<svg\b[^>]*>", icons_block)
        self.assertGreaterEqual(len(svg_tags), 18)
        for tag in svg_tags:
            self.assertIn("width=", tag)
            self.assertIn("height=", tag)
        self.assertIn("patchOptionState", QBANK_SCRIPT_JS)
        self.assertNotIn("openLightbox(\\'", QBANK_SCRIPT_JS)
        self.assertNotIn("&lt;&gt;", QBANK_SCRIPT_JS)

        # 5. PDF nested parens + ] in TJ + BT..ET containing 'ET' in medical words (PET-TC, DIABETE MELLITO) + malformed bfrange + encrypted PDF + Strict OOXML DOCX
        nested_stream = zlib.compress(
            b"BT /F1 12 Tf (Patient (age 54) with (STEMI)) Tj [(Ref [12-16]) -200 (normal)] TJ ET\n"
            b"BT /F1 12 Tf (La PET-TC torace mostra METASTASI e DIABETE MELLITO) Tj ET"
        )
        bfrange_edge = zlib.compress(
            b"begincmap\n1 beginbfrange\n<00> <0100> <0020>\n<01> <02> <D800>\nendbfrange\nendcmap\n"
        )
        pdf_nested = (
            b"%PDF-1.5\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + bfrange_edge + b"endstream\nendobj\n"
            b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + nested_stream + b"endstream\nendobj\n%%EOF"
        )
        doc_nested = parse_document("nested.pdf", pdf_nested)
        self.assertIn("Patient (age 54) with (STEMI)", doc_nested.pages[0].text)
        self.assertIn("Ref [12-16] normal", doc_nested.pages[0].text)
        self.assertIn("PET-TC torace mostra METASTASI e DIABETE MELLITO", doc_nested.pages[0].text)

        with self.assertRaises(ValueError):
            parse_document("locked.pdf", b"%PDF-1.5\n1 0 obj\n<< /Encrypt 2 0 R /Filter /Standard >>\nendobj\n%%EOF")

        buf_strict = io.BytesIO()
        strict_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main">'
            '<w:body><w:sdt><w:sdtContent><w:p><w:r><w:t>Sindrome di Meniere e terapia</w:t></w:r></w:p></w:sdtContent></w:sdt></w:body>'
            '</w:document>'
        ).encode("utf-8")
        with zipfile.ZipFile(buf_strict, "w") as zf:
            zf.writestr("word/document.xml", strict_xml)
        doc_strict = parse_document("strict.docx", buf_strict.getvalue())
        self.assertIn("Sindrome di Meniere", doc_strict.pages[0].text)

        # 6. RAG FTS5 diacritic-folded lexical coverage + operator-injection immunity + corrupt DB self-healing
        rag_dia = LocalRAGEngine(llm_client=LLMClient(gemini_api_key=""), cache_dir=Path(_TEST_TMP_DIR.name) / "rag_dia")
        md_dia = (
            "## Malattia di Ménière e Behçet\n\n"
            "La malattia di Ménière si manifesta con vertigini ricorrenti, ipoacusia neurosensoriale fluttuante e acufeni. "
            "Valutare anche la sindrome di Behçet e la tossicità ototossica farmacologica."
        ).encode("utf-8")
        m_dia = rag_dia.index_file("orl.md", md_dia, embed_model="bm25_only")
        hits_dia = rag_dia.retrieve_matching_chunks([m_dia["doc_hash"]], "meniere behcet tossicita", embed_model="bm25_only", top_k=2, strict_threshold=True)
        self.assertEqual(len(hits_dia), 1)
        hits_op = rag_dia.retrieve_matching_chunks([m_dia["doc_hash"]], 'NOT "vertigini" NEAR/3 (acufeni) AND OR', embed_model="bm25_only", top_k=2)
        self.assertGreaterEqual(len(hits_op), 1)
        (Path(_TEST_TMP_DIR.name) / "rag_dia" / "rag_fts5.sqlite3").write_bytes(b"NOT A SQLITE DATABASE" * 50)
        rag_dia._fts_synced_docs.clear()
        hits_heal = rag_dia.retrieve_matching_chunks([m_dia["doc_hash"]], "vertigini acufeni", embed_model="bm25_only", top_k=2)
        self.assertEqual(len(hits_heal), 1)

        # 7. Open-Access AI media_query_en preserves pathology keyword ('pneumonia'), strips 'ray' from 'x-ray', rejects SSRF hosts
        prov = OpenAccessMediaProvider(cache_dir=Path(_TEST_TMP_DIR.name) / "media_v2")
        plan, mod, views = prov._build_plan_from_ai_media_hint(
            {"titolo_esame": "RX Torace", "media_modality": "xray", "media_query_en": "right lower lobe pneumonia chest x-ray", "desired_views": ["pa", "ll"]},
            "xray",
            lang="it",
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(mod, "xray")
        self.assertEqual(views, ("frontal", "lateral"))
        self.assertIn("pneumo", plan["required_concepts"][0])
        self.assertNotIn("ray", plan["required_concepts"][0])
        self.assertEqual(
            prov.score_candidate({"title": "Normal knee X-ray.png", "description": "Normal knee radiograph", "meta_blob": "normal knee x-ray radiograph"}, plan["required_concepts"], plan["forbidden_terms"], "xray"),
            -1.0,
        )
        self.assertIsNone(prov._download_image("https://169.254.169.254/latest/meta-data"))
        self.assertIsNone(prov._download_image("http://upload.wikimedia.org/insecure.jpg"))
        # media_modality: "none" is respected
        p_none, m_none, _v_none = prov._build_plan_from_ai_media_hint(
            {"titolo_esame": "Emocromo", "media_modality": "none", "media_query_en": "something"},
            "xray",
        )
        self.assertIsNone(p_none)
        self.assertEqual(m_none, "none")

        # 8. Vision reranker early-return 3-tuple contract (no unpack crash when no key or download fails)
        no_key_llm = LLMClient(gemini_api_key="")
        v_used, v_picked, v_rej = prov._vision_rerank_candidates(
            no_key_llm, "gemini::gemini-2.5-flash", [(60.0, {"image_url": "https://upload.wikimedia.org/a.png"})],
            "xray", "RX", "pneumonia", False, (), "it",
        )
        self.assertFalse(v_used)
        self.assertEqual(v_picked, [])
        self.assertEqual(v_rej, set())

        # 9. Header secret redaction (incl. JSON-quoted keys), FiO2 0.21 room air, PDF linear-time ReDoS safety, and external URL SSRF guard
        import time as _time
        self.assertNotIn("SecretToken999", redact_secrets("x-goog-api-key: SecretToken999 Authorization: Bearer SecretToken999"))
        self.assertNotIn("SecretJsonKey99", redact_secrets('{"x-goog-api-key": "SecretJsonKey99", "Authorization": "Bearer SecretJsonKey99"}'))
        svg_fio2 = render_patient_svg({"eta": 50, "sesso": "M", "postura_decubito": "supino"}, {"spo2": 97, "ossigenoterapia_ingresso": "FiO2 0.21"})
        self.assertNotIn("#6AC4D1", svg_fio2)
        t_redos = _time.perf_counter()
        try:
            parse_document("redos.pdf", b"%PDF-1.5\n" + (b"stream\n" * 4000) + b"%%EOF")
        except ValueError:
            pass
        self.assertLess(_time.perf_counter() - t_redos, 0.5)

        self.assertEqual(validate_http_url("https://www.escardio.org/Guidelines", require_https=True), "https://www.escardio.org/Guidelines")
        for bad_u in (
            "http://127.0.0.1:8765/",
            "http://localhost:8080/admin",
            "https://user:pass@example.com/x",
            "javascript:alert(1)",
            "https://example.com/a\nb",
        ):
            with self.assertRaises(ValueError):
                validate_http_url(bad_u, require_https=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_qbank_markdown_latex_highlight_node(self):
        # Execute full Markdown, LaTeX, XSS sanitization, and zero-drift highlight renderer in real Node.js!
        js_slice = QBANK_SCRIPT_JS[QBANK_SCRIPT_JS.index("function esc(") : QBANK_SCRIPT_JS.index("function vitalSeverity(")]
        js_test = r"""
        function ico(n) { return "[EXT]"; }
        """ + js_slice + r"""
        // Markdown headings, bold, italic, bullets, hr, links, table & XSS defense
        const md = renderMarkdown(
          "### Opzione A: *\"Testo\"*\n* **Perché è errata:** Vedi [Linee guida ESC](https://www.escardio.org/Guidelines?a=1&b=2) e [Bad](javascript:alert(1)).\n---\n1. Punto uno con $\\alpha_1$ e $\\frac{a}{b}$\n\n<img src=x onerror=alert(1)>"
        );
        if (!md.includes("md-h3")) { console.error("Missing h3:", md); process.exit(2); }
        if (!md.includes("<strong>Perché è errata:</strong>")) { console.error("Missing bold:", md); process.exit(3); }
        if (!md.includes("<ul") || !md.includes("<ol") || !md.includes("<hr")) { console.error("Missing list/hr:", md); process.exit(4); }
        if (!md.includes('data-url="https://www.escardio.org/Guidelines?a=1&amp;b=2"')) { console.error("Missing link:", md); process.exit(5); }
        if (md.includes('data-url="javascript:') || md.includes("<img") || !md.includes("&lt;img src=x onerror=alert(1)&gt;")) { console.error("XSS leak:", md); process.exit(6); }
        if (!md.includes("α") || !md.includes("<sub>1</sub>") || !md.includes("m-frac")) { console.error("Missing LaTeX:", md); process.exit(7); }

        // Currency literal $50 to $100 must NOT be treated as LaTeX math
        const cur = renderInlineMarkdown("Costo $50 to $100 e recettore $\\beta_2$ con $P \\ge 20$");
        if (!cur.includes("$50 to $100")) { console.error("Currency mangled:", cur); process.exit(8); }
        if (!cur.includes("β") || !cur.includes("≥")) { console.error("Math missing:", cur); process.exit(9); }

        // Zero-drift highlight alignment around LaTeX atoms incl. \frac/\sqrt + mhchem \ce + nested bold/italic/code + URL \u0000 protection + pipe table
        const rawVignette = "Paziente con QTc = $\\frac{QT}{\\sqrt{RR}}$ e febbre elevata.";
        const renderedPlain = "Paziente con QTc = QT√RR e febbre elevata.";
        const targetWord = "febbre elevata";
        const start = renderedPlain.indexOf(targetWord);
        const hlHtml = applyCluesAndHighlights(rawVignette, [], false, [{field: "pres", start: start, end: start + targetWord.length}], "pres");
        if (!hlHtml.includes("<mark class=\"user-hl\">febbre elevata</mark>")) {
          console.error("Zero-drift highlight failed:", hlHtml);
          process.exit(10);
        }
        const chem = renderInlineMarkdown("$\\ce{H2O}$, $\\ce{HCO3-}$, $\\ce{Ca^2+}$, $\\ce{Ca2+}$, $\\ce{Fe3+}$");
        if (!chem.includes("H<sub>2</sub>O") || !chem.includes("HCO<sub>3</sub><sup>−</sup>") || !chem.includes("Ca<sup>2+</sup>") || !chem.includes("Fe<sup>3+</sup>")) {
          console.error("mhchem \\ce failed:", chem);
          process.exit(11);
        }
        const nested = renderInlineMarkdown("[**ESC** with `code`](https://example.com) and \"*quoted*\" and **bold *italic***");
        if (nested.includes("\u0000") || !nested.includes("<strong>ESC</strong>") || !nested.includes("<code class=\"md-code\">code</code>") || !nested.includes("<em>quoted</em>") || !nested.includes("<strong>bold <em>italic</em></strong>")) {
          console.error("Nested markdown/quoted italic failed:", nested);
          process.exit(12);
        }
        const urlAttr = renderInlineMarkdown("[guideline](https://example.com/$a$/x) [c](https://example.com/`a`)");
        if (urlAttr.includes('data-url="https://example.com/<') || urlAttr.includes("\u0000")) {
          console.error("URL stash attribute breakout:", urlAttr);
          process.exit(13);
        }
        const tblNoBlank = renderMarkdown("Intro\n| A | B |\n|---|---|\n| 1 | 2 |");
        if (!tblNoBlank.includes("<table class=\"md-table\">")) {
          console.error("Pipe table without blank line failed:", tblNoBlank);
          process.exit(14);
        }
        const nestedList = renderMarkdown("* **Terapia:**\n  * Prima linea\n    * Sottopunto\n  * Seconda linea\n* **Chirurgia:**\n  1. Opzione 1\n  2. Opzione 2");
        if (!nestedList.includes("<li><strong>Terapia:</strong><ul class=\"md-list\"><li>Prima linea<ul class=\"md-list\"><li>Sottopunto</li></ul></li><li>Seconda linea</li></ul></li><li><strong>Chirurgia:</strong><ol class=\"md-list\"><li>Opzione 1</li><li>Opzione 2</li></ol></li>")) {
          console.error("Nested list hierarchy failed:", nestedList);
          process.exit(15);
        }
        """
        p = subprocess.run(["node", "-"], input=js_test, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, f"Markdown/LaTeX/Highlight Node test failed: {p.stderr}")

    def test_svg_engine_and_ega_overhaul_regressions(self):
        import xml.etree.ElementTree as ET

        # 1. Stable Pronto Soccorso patient WITHOUT ECG exam MUST NOT show chest ECG electrodes or NIBP cuff
        svg_er_stable = render_patient_svg(
            {"eta": 58, "sesso": "M", "reparto": "Pronto Soccorso", "postura_decubito": "Semiseduto"},
            {"pa_sistolica": 115, "pa_diastolica": 70, "fc": 98, "fr": 22, "spo2": 93, "tc": 37.8, "gcs": 15, "ossigenoterapia_ingresso": "Aria ambiente"},
            {"esame_obiettivo": "Petecchie puntiformi agli arti inferiori. Assenza di edemi declivi."},
            esami_effettuati=[{"titolo_esame": "Emocromo completo", "categoria": "Laboratorio"}],
            is_dark=True,
        )
        root_er = ET.fromstring(svg_er_stable)
        self.assertNotIn("#D65A5A", svg_er_stable)  # No IEC RA ECG electrode
        self.assertNotIn('fill="url(#cuffGrad)"', svg_er_stable)  # No NIBP cuff
        self.assertNotIn('data-role="wire-exit"', svg_er_stable)  # Zero wires
        self.assertEqual(root_er.findall(".//{http://www.w3.org/2000/svg}text"), [])
        # Petechiae ONLY on lower shins (cy > 330), ZERO rash circles on cheeks (cy < 90)!
        rash_circles = [
            float(c.attrib["cy"])
            for g in root_er.iter("{http://www.w3.org/2000/svg}g")
            if g.attrib.get("fill") == "#A42E3E"
            for c in g.findall("{http://www.w3.org/2000/svg}circle")
        ]
        self.assertGreaterEqual(len(rash_circles), 8)
        self.assertTrue(all(cy > 330.0 for cy in rash_circles), f"Unexpected non-lower-limb petechiae at y={rash_circles}")

        # 2. Same stable ER patient WITH an ECG in esami_effettuati MUST show bundled ECG electrodes + continuous off-canvas exit wire
        svg_er_ecg = render_patient_svg(
            {"eta": 58, "sesso": "M", "reparto": "Pronto Soccorso", "postura_decubito": "Semiseduto"},
            {"pa_sistolica": 122, "pa_diastolica": 76, "fc": 84, "fr": 16, "spo2": 97, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Obiettivita nella norma."},
            esami_effettuati=[{"titolo_esame": "ECG a 12 derivazioni", "categoria": "Cardiologia"}],
            is_dark=True,
        )
        root_ecg = ET.fromstring(svg_er_ecg)
        self.assertIn("#D65A5A", svg_er_ecg)  # IEC RA electrode present
        exits_ecg = [el for el in root_ecg.iter() if el.attrib.get("data-role") == "wire-exit"]
        self.assertGreaterEqual(len(exits_ecg), 1)
        for wire in exits_ecg:
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", wire.attrib.get("d", ""))]
            self.assertGreaterEqual(nums[-2], 280.0, f"Wire did not exit right canvas edge: {wire.attrib.get('d')}")

        # 3. All 4 O2 tiers (nasal cannula, simple/Venturi mask, reservoir/non-rebreather, CPAP/NIV) route continuous off-canvas supply tubing
        for o2_text, min_exits in (
            ("Occhialini nasali 2 L/min", 3),
            ("Maschera Venturi 40%", 3),
            ("Maschera con reservoir non-rebreather 15 L/min", 3),
            ("Ventilazione non invasiva CPAP", 3),
        ):
            svg_o2 = render_patient_svg(
                {"eta": 64, "sesso": "M", "reparto": "Sala Rossa", "postura_decubito": "Semiseduto"},
                {"pa_sistolica": 92, "pa_diastolica": 58, "fc": 118, "fr": 28, "spo2": 89, "tc": 37.2, "gcs": 14, "ossigenoterapia_ingresso": o2_text},
                {"esame_obiettivo": "Dispnea severa."},
                is_dark=True,
            )
            root_o2 = ET.fromstring(svg_o2)
            o2_exits = [el for el in root_o2.iter() if el.attrib.get("data-role") == "wire-exit"]
            self.assertGreaterEqual(len(o2_exits), min_exits, f"Missing off-canvas exit for {o2_text}")
            for wire in o2_exits:
                nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", wire.attrib.get("d", ""))]
                self.assertGreaterEqual(nums[-2], 280.0, f"O2/monitor wire ended inside canvas: {wire.attrib.get('d')}")

        # 4. Hard room-air & facies-a-maschera veto (incl. inline SpO2%): zero O2 tubing drawn
        for no_o2 in ("Aria ambiente", "Aria ambiente (SpO2 98%)", "Room air, SpO2 96%", "FiO2 21%", "FiO2 0.21", "0 L/min", "No"):
            svg_ra = render_patient_svg(
                {"eta": 68, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
                {"pa_sistolica": 124, "pa_diastolica": 78, "fc": 74, "fr": 15, "spo2": 98, "tc": 36.5, "gcs": 15, "ossigenoterapia_ingresso": no_o2},
                {"esame_obiettivo": "Facies a maschera parkinsoniana."},
            )
            self.assertNotIn("#6AC4D1", svg_ra)
            self.assertNotIn("#BBE7F2", svg_ra)
            self.assertNotIn('data-role="wire-exit"', svg_ra)

        # 4b. Positive 1-decimal FiO2 & "Maschera con reservoir, no NIV" MUST still draw O2 tubing
        for yes_o2 in ("FiO2 0.4 in respiro spontaneo", "Maschera con reservoir, no NIV"):
            svg_yes = render_patient_svg(
                {"eta": 64, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino"},
                {"pa_sistolica": 120, "pa_diastolica": 74, "fc": 86, "fr": 20, "spo2": 95, "tc": 36.8, "gcs": 15, "ossigenoterapia_ingresso": yes_o2},
            )
            self.assertIn('data-role="wire-exit"', svg_yes, f"Expected O2 tubing for {yes_o2}")

        # 4c. Post-fix semiology & negation edge cases (comma-separated normal, adversatives, colon post-neg, face-spared, multilingual)
        from clinsym_for_anki.core.patient_svg import _detect_scene_mode, _has_affirmative
        self.assertTrue(_has_affirmative("Toni cardiaci regolari, turgore giugulare.", r"turgor\w*\s+giugular\w*"))
        self.assertTrue(_has_affirmative("Cute non cianotica ma pallida.", r"\bpallid\w*\b"))
        self.assertFalse(_has_affirmative("Patient is not cyanotic.", r"\bcyanot\w*\b"))
        self.assertFalse(_has_affirmative("Ittero: assente. Edema: absent.", r"\bitter\w*|edem\w*"))
        self.assertEqual(_detect_scene_mode("Décubitus dorsal", "Médecine interne", "", 15.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("Semi-sentado", "Urgencias", "", 15.0), "bed_fowler")
        self.assertEqual(_detect_scene_mode("", "Ambulatorio", "Assenza di ortopnea.", 15.0), "chair")

        # Face-spared trunk rash MUST draw trunk dots (>130px in seated mode) and ZERO face dots (80..130px)
        svg_spared = render_patient_svg(
            {"eta": 34, "sesso": "F", "reparto": "Ambulatorio", "postura_decubito": "Seduta"},
            {"pa_sistolica": 118, "pa_diastolica": 74, "fc": 76, "fr": 15, "spo2": 98, "tc": 36.8, "gcs": 15},
            {"esame_obiettivo": "Rash maculopapulare al tronco, volto risparmiato."},
        )
        root_sp = ET.fromstring(svg_spared)
        sp_circles = [
            float(c.attrib["cy"])
            for g in root_sp.iter("{http://www.w3.org/2000/svg}g")
            if g.attrib.get("fill") in ("#C85058", "#A42E3E")
            for c in g.findall("{http://www.w3.org/2000/svg}circle")
        ]
        self.assertGreaterEqual(len(sp_circles), 4, f"Expected trunk rash dots, got: {sp_circles}")
        self.assertTrue(all(cy > 130.0 for cy in sp_circles), f"Face-spared rash drew face dots: {sp_circles}")

        # 5. Hospital gown reaches >= 64% hip->knee (y >= 265) & bed sheet is 100% opaque
        svg_bed = render_patient_svg(
            {"eta": 62, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "pa_diastolica": 75, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Nella norma."},
            is_dark=True,
        )
        root_bed = ET.fromstring(svg_bed)
        gown_el = next((el for el in root_bed.iter("{http://www.w3.org/2000/svg}path") if el.attrib.get("fill") == "url(#gownGrad)"), None)
        self.assertIsNotNone(gown_el)
        assert gown_el is not None
        gown_ys = [float(y) for _, y in re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", gown_el.attrib["d"])]
        self.assertGreaterEqual(max(gown_ys), 265.0)
        sheet_paths = [el for el in root_bed.iter("{http://www.w3.org/2000/svg}path") if el.attrib.get("fill") == "url(#sheetGrad)"]
        self.assertGreaterEqual(len(sheet_paths), 1)
        self.assertIsNone(sheet_paths[0].attrib.get("opacity"))  # 100% opaque draped sheet

        # 6. Ergonomic chair width (<= 130px), natural seated seat height (y >= 265, no barstool!), ZERO knee circles & full hair crown clearance
        svg_chair = render_patient_svg(
            {"eta": 58, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 128, "pa_diastolica": 80, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Eupnoico."},
            is_dark=True,
        )
        root_chair = ET.fromstring(svg_chair)
        chair_rects = [el for el in root_chair.iter("{http://www.w3.org/2000/svg}rect") if el.attrib.get("fill") == "url(#chairGrad)"]
        self.assertGreaterEqual(len(chair_rects), 2)
        self.assertLessEqual(max(float(el.attrib["width"]) for el in chair_rects), 130.0)
        seat_rect = min(chair_rects, key=lambda el: float(el.attrib["height"]))
        self.assertGreaterEqual(float(seat_rect.attrib["y"]), 265.0)  # Realistic clinic chair height (not barstool!)
        # Zero circular/oval knee patches near knee y (~290..320)
        knee_ellipses = [
            el for el in root_chair.iter("{http://www.w3.org/2000/svg}ellipse")
            if 285.0 <= float(el.attrib.get("cy", "0")) <= 325.0
        ]
        self.assertEqual(knee_ellipses, [], "Unexpected circular/oval knee patches found")
        hair_el = next((el for el in root_chair.iter("{http://www.w3.org/2000/svg}path") if el.attrib.get("fill") == "url(#hairGrad)"), None)
        face_el = next((el for el in root_chair.iter("{http://www.w3.org/2000/svg}path") if el.attrib.get("fill") == "url(#skinFace)"), None)
        self.assertIsNotNone(hair_el)
        self.assertIsNotNone(face_el)
        assert hair_el is not None and face_el is not None
        hair_ys = [float(y) for _, y in re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", hair_el.attrib["d"])]
        face_ys = [float(y) for _, y in re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", face_el.attrib["d"])]
        self.assertLessEqual(min(hair_ys), min(face_ys) - 4.0)  # Full crown above skull

        # 6b. Adult female long hair uses cohesive hairBackGrad + front face-framing locks draped below chin onto shoulders
        svg_fem_chair = render_patient_svg(
            {"iniziali": "Sig.ra L.B.", "eta": 26, "sesso": "F", "reparto": "Ambulatorio", "postura_decubito": "Seduta"},
            {"pa_sistolica": 116, "pa_diastolica": 72, "fc": 74, "fr": 15, "spo2": 99, "tc": 36.6, "gcs": 15},
            is_dark=True,
        )
        self.assertIn("url(#hairBackGrad)", svg_fem_chair)
        self.assertIn("feGaussianBlur", svg_fem_chair)
        self.assertIn('id="aoSoft"', svg_fem_chair)
        self.assertIn('id="aoWide"', svg_fem_chair)

        # 6c. Deterministic reproducibility + per-case visual variety + ethnicity awareness + clinical guards on glasses/beard
        svg_p1_a = render_patient_svg({"iniziali": "Sig. A.B.", "eta": 52, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"})
        svg_p1_b = render_patient_svg({"iniziali": "Sig. A.B.", "eta": 52, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"})
        svg_p2 = render_patient_svg({"iniziali": "Sig. Z.K.", "eta": 52, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"})
        self.assertEqual(svg_p1_a, svg_p1_b)  # 100% deterministic
        self.assertNotEqual(svg_p1_a, svg_p2)  # Different cases produce varied features

        svg_afr_jaund = render_patient_svg(
            {"iniziali": "Sig. K.O.", "eta": 38, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino", "aspetto_generale": "Paziente africano itterico"},
            {"pa_sistolica": 120, "fc": 80, "spo2": 98, "fr": 16, "tc": 36.7, "gcs": 15},
        )
        self.assertIn("#8F6A3B", svg_afr_jaund)  # Deep brown phototype preserved
        self.assertIn("#F2E285", svg_afr_jaund)  # Icteric sclera clearly visible
        self.assertNotIn('fill="#E2F4FF"', svg_afr_jaund)  # Glasses NEVER obscure jaundice/ocular signs!

        # Glasses & beard MUST NEVER collide with O2 mask
        svg_mask_guard = render_patient_svg(
            {"iniziali": "Sig. R.B.", "eta": 46, "sesso": "M", "reparto": "Sala Rossa", "postura_decubito": "Semiseduto", "motivo_ingresso": "Cefalea"},
            {"pa_sistolica": 126, "fc": 76, "spo2": 90, "fr": 24, "tc": 36.6, "gcs": 15, "ossigenoterapia_ingresso": "Maschera Venturi 40%"},
        )
        self.assertNotIn('fill="#E2F4FF"', svg_mask_guard)

        # 7. EGA SVG overhaul: Unicode minus, kPa->mmHg, PaO2/FiO2 & LDH exclusions, VBG exclusion, empty guard, no false red low-lactate
        ega_unicode = get_report_ega_svg(
            {
                "titolo_esame": "Emogasanalisi Arteriosa",
                "tipo_grafico": "ega",
                "valori_tabella": [
                    {"parametro": "pH", "valore": "7.28", "unita": ""},
                    {"parametro": "PaCO2", "valore": "4.0", "unita": "kPa"},
                    {"parametro": "PaO2/FiO2", "valore": "310", "unita": "mmHg"},
                    {"parametro": "PaO2", "valore": "120", "unita": "mmHg"},
                    {"parametro": "HCO3-", "valore": "14.0", "unita": "mEq/L"},
                    {"parametro": "SBE", "valore": "\u22128.5", "unita": "mEq/L"},
                    {"parametro": "LDH", "valore": "420", "unita": "U/L"},
                    {"parametro": "Lattati", "valore": "0.6", "unita": "mmol/L"},
                ],
            },
            is_dark=True,
            lang="it",
        )
        self.assertIsNotNone(ega_unicode)
        assert ega_unicode is not None
        ET.fromstring(ega_unicode)
        self.assertIn("-8.5", ega_unicode)
        self.assertIn("30.0", ega_unicode)  # 4.0 kPa = 30.0 mmHg
        self.assertNotIn("310.0", ega_unicode)  # PaO2/FiO2 excluded from PaO2
        self.assertNotIn("420.0", ega_unicode)  # LDH excluded from Lactate
        self.assertNotIn("0.6 mmol/L ↓‼", ega_unicode)  # Low lactate 0.6 is NOT critical red!

        self.assertIsNone(get_report_ega_svg({"titolo_esame": "Emogasanalisi Venosa (VBG)", "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.36}}))
        self.assertIsNone(get_report_ega_svg({"titolo_esame": "Venöse Blutgasanalyse", "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.34}}, lang="de"))
        self.assertIsNone(get_report_ega_svg({"titolo_esame": "Gaz du sang veineux", "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.35}}, lang="fr"))
        self.assertIsNone(get_report_ega_svg({"titolo_esame": "Emogasanalisi Arteriosa", "tipo_grafico": "ega", "dati_grafico": {}, "valori_tabella": []}))

        ega_de = get_report_ega_svg(
            {
                "titolo_esame": "Arterielle Blutgasanalyse",
                "tipo_grafico": "ega",
                "valori_tabella": [
                    {"parametro": "pH", "valore": "7.31", "unita": ""},
                    {"parametro": "PaO2", "valore": "12.0 kPa", "unita": ""},
                    {"parametro": "Basenüberschuss", "valore": "-6.4", "unita": "mEq/L"},
                    {"parametro": "Lactatdehydrogenase", "valore": "510", "unita": "U/L"},
                    {"parametro": "Laktat", "valore": "5.1", "unita": "mmol/L"},
                ],
            },
            is_dark=False,
            lang="de",
        )
        self.assertEqual(ega_de is not None, True)
        assert ega_de is not None
        self.assertIn("90.0", ega_de)   # inline 12.0 kPa -> 90.0 mmHg
        self.assertIn("-6.4", ega_de)   # Basenüberschuss extracted
        self.assertIn("5.1", ega_de)    # Laktat extracted
        self.assertNotIn("510.0", ega_de)  # Compound Lactatdehydrogenase excluded

    def test_svg_engine_audit_all_fixes(self):
        import xml.etree.ElementTree as ET
        from clinsym_for_anki.core.patient_svg import _detect_scene_mode, _detect_skin_phototype, _has_affirmative
        from clinsym_for_anki.core.ssm_generator import SSM_QUESTION_RESPONSE_SCHEMA
        from clinsym_for_anki.core.visuals import compute_stability_label, get_report_ega_svg, parse_age_years, render_ega_svg

        ns = "{http://www.w3.org/2000/svg}"

        # ---- C1: Standard Base Excess (Siggaard-Andersen) + ega_be in LLM schema ----
        ega_dka = render_ega_svg({"ega_ph": 7.18, "ega_hco3": 9.0})
        self.assertIn("-17.3", ega_dka)
        self.assertNotIn("-24.2", ega_dka)
        ega_resp = render_ega_svg({"ega_ph": 7.15, "ega_paco2": 72.0, "ega_hco3": 27.2})
        self.assertIn("-0.8", ega_resp)
        self.assertNotIn("-7.2", ega_resp)
        ega_alk = render_ega_svg({"ega_ph": 7.58, "ega_hco3": 42.0})
        self.assertIn("+18.8", ega_alk)
        self.assertNotIn("+24.8", ega_alk)
        esami_props = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["esami_effettuati"]["items"]["properties"]["dati_grafico"]["properties"]
        self.assertIn("ega_be", esami_props)

        # ---- C2 & M5: Seated trousers with TVP (zero Bezier loop/inversion) & standing trousers symmetry/coverage ----
        svg_chair_dvt = render_patient_svg(
            {"eta": 54, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 124, "pa_diastolica": 78, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Tumefazione del polpaccio destro, arto inferiore sinistro normale."},
        )
        root_cd = ET.fromstring(svg_chair_dvt)
        shin_paths = [el for el in root_cd.iter(f"{ns}path") if el.attrib.get("fill") == "url(#shinDepthGrad)"]
        self.assertEqual(len(shin_paths), 2)
        for sp in shin_paths:
            ys = [float(y) for _, y in re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", sp.attrib["d"])]
            self.assertLessEqual(max(ys), 320.0, f"Seated short trouser control/end point overflowed hem: {ys}")
            self.assertGreaterEqual(min(ys), 300.0)

        svg_stand_obese = render_patient_svg(
            {"eta": 48, "sesso": "F", "peso_kg": 102, "altezza_cm": 162, "reparto": "Ambulatorio", "postura_decubito": "In piedi"},
            {"pa_sistolica": 124, "pa_diastolica": 78, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Tumefazione del polpaccio sinistro."},
        )
        root_so = ET.fromstring(svg_stand_obese)
        pants_el = next((el for el in root_so.iter(f"{ns}path") if el.attrib.get("fill") == "url(#pantsGrad)"), None)
        self.assertIsNotNone(pants_el)
        assert pants_el is not None
        # Both outer edges use cubic Bezier curves ('C') symmetrically around cx=140
        self.assertEqual(pants_el.attrib["d"].count(" C "), 2)

        # ---- C3: Laterality (Horner L/R, facial droop L/R, DVT & ptosis contamination) ----
        def _eye_info(svg_str: str, clip_id: str) -> tuple[float, bool]:
            rt = ET.fromstring(svg_str)
            g = next(el for el in rt.iter(f"{ns}g") if el.attrib.get("clip-path") == f"url(#{clip_id})")
            pupil = next(c for c in g.findall(f"{ns}circle") if c.attrib.get("fill") == "#101216")
            rects = g.findall(f"{ns}rect")
            has_lid = any(r.attrib.get("opacity") == "0.96" for r in rects)
            return float(pupil.attrib["r"]), has_lid

        svg_horner_l = render_patient_svg(
            {"eta": 56, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 122, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Sindrome di Horner sinistra con ptosi palpebrale sinistra, miosi e anisocoria."},
        )
        r_right_eye, lid_right_eye = _eye_info(svg_horner_l, "eyeClipL")  # viewer-left = patient right (healthy)
        r_left_eye, lid_left_eye = _eye_info(svg_horner_l, "eyeClipR")    # viewer-right = patient left (Horner)
        self.assertAlmostEqual(r_left_eye, 1.6, places=1)
        self.assertTrue(lid_left_eye)
        self.assertAlmostEqual(r_right_eye, 2.2, places=1)
        self.assertFalse(lid_right_eye)

        svg_horner_r = render_patient_svg(
            {"eta": 56, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 122, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Sindrome di Horner destra con ptosi palpebrale destra, miosi e anisocoria."},
        )
        r_right_eye, lid_right_eye = _eye_info(svg_horner_r, "eyeClipL")
        r_left_eye, lid_left_eye = _eye_info(svg_horner_r, "eyeClipR")
        self.assertAlmostEqual(r_right_eye, 1.6, places=1)
        self.assertTrue(lid_right_eye)
        self.assertAlmostEqual(r_left_eye, 2.2, places=1)
        self.assertFalse(lid_left_eye)

        # Ptosis right with normal left eye MUST stay unilateral right
        svg_pt_r = render_patient_svg(
            {"eta": 50, "sesso": "F", "reparto": "Ambulatorio", "postura_decubito": "Seduta"},
            {"pa_sistolica": 120, "fc": 74, "fr": 15, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Ptosi palpebrale destra, occhio sinistro normale."},
        )
        _, lid_r = _eye_info(svg_pt_r, "eyeClipL")
        _, lid_l = _eye_info(svg_pt_r, "eyeClipR")
        self.assertTrue(lid_r)
        self.assertFalse(lid_l)

        # DVT right with normal left leg -> dvtGlow on viewer-left (cx < 140)
        dvt_ell = next((el for el in root_cd.iter(f"{ns}ellipse") if el.attrib.get("fill") == "url(#dvtGlow)"), None)
        self.assertIsNotNone(dvt_ell)
        assert dvt_ell is not None
        self.assertLess(float(dvt_ell.attrib["cx"]), 140.0)

        # Facial droop right vs left mirror mouth path
        svg_fd_r = render_patient_svg(
            {"eta": 60, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 130, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Paralisi facciale destra."},
        )
        svg_fd_l = render_patient_svg(
            {"eta": 60, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 130, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Paralisi facciale sinistra."},
        )
        self.assertIn("M 133.0 121.9 Q 140.0 118.5 147.0 117.0", svg_fd_r)
        self.assertIn("M 133.0 117.0 Q 140.0 118.5 147.0 121.9", svg_fd_l)

        # ---- C4: IOT intubation tier, 15 room-air phrases in 5 languages, generic O2 + eo_txt CPAP ----
        svg_iot = render_patient_svg(
            {"eta": 62, "sesso": "M", "reparto": "Terapia Intensiva", "postura_decubito": "Supino"},
            {"pa_sistolica": 95, "fc": 110, "fr": 16, "spo2": 95, "tc": 37.0, "gcs": 7, "ossigenoterapia_ingresso": "IOT ventilazione meccanica FiO2 60%"},
        )
        self.assertIn('data-role="intubated-ett"', svg_iot)
        self.assertNotIn("#6AC4D1", svg_iot)

        for ra_phrase in (
            "O2: no", "Ossigeno: no", "Oxygen: no", "FiO2 21", "Non in ossigenoterapia",
            "Sin O2", "Sin oxígeno", "Sans O2", "Sans oxygène", "Ohne O2", "Ohne Sauerstoff",
            "Kein O2", "Kein Sauerstoff", "Aucun oxygène", "Ningún oxígeno",
        ):
            svg_no_o2 = render_patient_svg(
                {"eta": 45, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
                {"pa_sistolica": 120, "fc": 72, "fr": 15, "spo2": 98, "tc": 36.6, "gcs": 15, "ossigenoterapia_ingresso": ra_phrase},
            )
            self.assertNotIn("#6AC4D1", svg_no_o2, f"False O2 cannula for {ra_phrase!r}")
            self.assertNotIn('data-role="wire-exit"', svg_no_o2, f"False O2 wire for {ra_phrase!r}")

        svg_eo_cpap = render_patient_svg(
            {"eta": 68, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Semiseduto"},
            {"pa_sistolica": 135, "fc": 92, "fr": 24, "spo2": 93, "tc": 36.8, "gcs": 15, "ossigenoterapia_ingresso": "O2 6 L/min"},
            {"esame_obiettivo": "Paziente in ventilazione non invasiva CPAP."},
        )
        self.assertIn('stroke-dasharray="2.5,3.5"', svg_eo_cpap)

        # ---- C5: "Glasgow Coma Scale 15/15" MUST NOT close eyes ----
        svg_gcs15 = render_patient_svg(
            {"eta": 40, "sesso": "M", "stato_coscienza": "Vigile, Glasgow Coma Scale 15/15", "postura_decubito": "Seduto"},
            {"pa_sistolica": 120, "fc": 74, "fr": 16, "spo2": 99, "tc": 36.6, "gcs": 15},
        )
        self.assertIn("url(#irisGrad)", svg_gcs15)

        # ---- C6: Coexisting signs (jaundice+cyanosis, malar+petechiae), rash site negations, acrocyanosis ----
        svg_jc = render_patient_svg(
            {"eta": 64, "sesso": "M", "colorito_cute": "Itterico con cianosi labiale", "postura_decubito": "Supino"},
            {"pa_sistolica": 118, "fc": 86, "fr": 18, "spo2": 88, "tc": 36.9, "gcs": 15},
        )
        self.assertIn("#F2E285", svg_jc)  # Icteric sclera preserved
        self.assertIn("#786A9C", svg_jc)  # Cyanotic lips preserved

        svg_mp = render_patient_svg(
            {"eta": 30, "sesso": "F", "postura_decubito": "Supina"},
            {"pa_sistolica": 116, "fc": 82, "fr": 16, "spo2": 98, "tc": 37.0, "gcs": 15},
            {"esame_obiettivo": "Eritema a farfalla al volto e petecchie agli arti inferiori."},
        )
        self.assertIn("#C9464A", svg_mp)  # Malar rash
        self.assertIn("#A42E3E", svg_mp)  # Lower-limb petechiae

        svg_non_pet = render_patient_svg(
            {"eta": 32, "sesso": "M", "postura_decubito": "Seduto"},
            {"pa_sistolica": 120, "fc": 76, "fr": 15, "spo2": 98, "tc": 36.7, "gcs": 15},
            {"esame_obiettivo": "Rash maculopapulare al tronco, non petecchiale."},
        )
        self.assertIn("#C85058", svg_non_pet)
        self.assertNotIn("#A42E3E", svg_non_pet)

        svg_no_legs = render_patient_svg(
            {"eta": 32, "sesso": "M", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "fc": 76, "fr": 15, "spo2": 98, "tc": 36.7, "gcs": 15},
            {"esame_obiettivo": "Petecchie al tronco, assenti agli arti inferiori."},
        )
        rt_nl = ET.fromstring(svg_no_legs)
        pet_ys = [
            float(c.attrib["cy"])
            for g in rt_nl.iter(f"{ns}g")
            if g.attrib.get("fill") == "#A42E3E"
            for c in g.findall(f"{ns}circle")
        ]
        self.assertTrue(len(pet_ys) >= 4 and all(cy < 200.0 for cy in pet_ys), f"Negated lower-limb petechiae drawn: {pet_ys}")

        svg_acro = render_patient_svg(
            {"eta": 35, "sesso": "F", "postura_decubito": "Seduta"},
            {"pa_sistolica": 115, "fc": 74, "fr": 15, "spo2": 98, "tc": 36.5, "gcs": 15},
            {"esame_obiettivo": "Acrocianosi lieve alle dita delle mani, volto roseo."},
        )
        self.assertNotIn("#CEB7B5", svg_acro)  # Face NOT turned cyanotic grey
        self.assertIn("#6A639A", svg_acro)     # Nails cyanotic

        # ---- C7: Pediatric BMI & PALS vital thresholds ----
        svg_kid_obese = render_patient_svg({"eta": 10, "sesso": "M", "peso_kg": 65, "altezza_cm": 138, "postura_decubito": "In piedi"})
        svg_kid_norm = render_patient_svg({"eta": 10, "sesso": "M", "peso_kg": 32, "altezza_cm": 138, "postura_decubito": "In piedi"})
        self.assertNotEqual(svg_kid_obese, svg_kid_norm)

        svg_toddler_ok = render_patient_svg(
            {"eta": 2, "sesso": "M", "reparto": "Pronto Soccorso", "postura_decubito": "Supino"},
            {"pa_sistolica": 88, "pa_diastolica": 55, "fc": 126, "fr": 28, "spo2": 99, "tc": 36.8, "gcs": 15},
            {"esame_obiettivo": "Vigile, roseo, eupnoico."},
        )
        self.assertNotIn("#FAF2EC", svg_toddler_ok)   # No false pallor
        self.assertNotIn("#D65A5A", svg_toddler_ok)   # No false ICU monitoring
        self.assertNotIn("#5D3035", svg_toddler_ok)   # No false respiratory distress open mouth
        self.assertEqual(
            compute_stability_label({"pa_sistolica": 88, "pa_diastolica": 55, "fc": 126, "fr": 28, "spo2": 99, "tc": 36.8, "gcs": 15}, age_years=2.0)[1],
            "green",
        )

        # ---- C8: Exposed adult feet NOT clipped by blanket roll; bed_supine sheet clears fingertips ----
        svg_bed_dvt = render_patient_svg(
            {"eta": 62, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Tumefazione del polpaccio destro."},
        )
        rt_bd = ET.fromstring(svg_bed_dvt)
        roll_rect = next((el for el in rt_bd.iter(f"{ns}rect") if el.attrib.get("fill") == "url(#sheetGrad)"), None)
        self.assertIsNotNone(roll_rect)
        assert roll_rect is not None
        self.assertGreaterEqual(float(roll_rect.attrib["y"]), 413.0)

        svg_bed_sup = render_patient_svg(
            {"eta": 55, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
        )
        rt_bs = ET.fromstring(svg_bed_sup)
        sheet_p = next(el for el in rt_bs.iter(f"{ns}path") if el.attrib.get("fill") == "url(#sheetGrad)")
        m_sh = re.match(r"M 29 ([\d.]+) Q 140(?:\.0)? ([\d.]+) 251 ([\d.]+)", sheet_p.attrib["d"])
        self.assertIsNotNone(m_sh)
        assert m_sh is not None
        y0, yc, y2 = float(m_sh.group(1)), float(m_sh.group(2)), float(m_sh.group(3))
        # Evaluate quadratic Bezier at fingertip x=90 -> t = (90-29)/(251-29)
        t_h = (90.0 - 29.0) / (251.0 - 29.0)
        y_sheet_at_hand = (1 - t_h) ** 2 * y0 + 2 * (1 - t_h) * t_h * yc + t_h ** 2 * y2
        self.assertGreater(y_sheet_at_hand, 248.5)

        # ---- M1, M2, M3: Decimal split, long negative list, né/ni, post-neg, in_pain, sex, multilingual synonyms ----
        self.assertFalse(_has_affirmative("Assenza di febbre (T 36.5°C) e ittero.", r"\bitter\w*\b"))
        self.assertFalse(_has_affirmative("Non presenta pallore (Hb 13.8 g/dL) o cianosi.", r"\bcianos\w*\b"))
        self.assertFalse(_has_affirmative("Nessun segno di pallore, cianosi, ittero, diaforesi, rash cutaneo o edema declive.", r"\bedem\w*\b"))
        self.assertFalse(_has_affirmative("Cute rosea, né ittero né cianosi.", r"\bitter\w*|cianos\w*"))
        self.assertFalse(_has_affirmative("Piel normal, ni ictericia ni cianosis.", r"\bicteric\w*|cianos\w*"))
        self.assertFalse(_has_affirmative("Edemi declivi (pretibiali) assenti.", r"\bedem\w*\b"))
        self.assertFalse(_has_affirmative("Turgore giugulare a 45° assente.", r"turgor\w*\s+giugular\w*"))
        self.assertFalse(_has_affirmative("Ittero alle sclere e alla cute assente.", r"\bitter\w*\b"))

        svg_palp = render_patient_svg(
            {"eta": 44, "sesso": "M", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Addome trattabile, lieve dolore alla palpazione profonda."},
        )
        svg_no_pain = render_patient_svg(
            {"eta": 44, "sesso": "M", "postura_decubito": "Supino"},
            {"pa_sistolica": 120, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Addome trattabile."},
        )
        self.assertEqual(svg_palp, svg_no_pain)

        svg_f = render_patient_svg({"iniziali": "X", "eta": 35, "sesso": "F", "postura_decubito": "Seduta"})
        self.assertEqual(svg_f, render_patient_svg({"iniziali": "X", "eta": 35, "sesso": "Donna", "postura_decubito": "Seduta"}))
        self.assertEqual(svg_f, render_patient_svg({"iniziali": "X", "eta": 35, "sesso": "Mujer", "postura_decubito": "Seduta"}))

        # Multilingual edema, DVT, ptosis, rash synonyms
        svg_base = render_patient_svg({"eta": 50, "sesso": "M", "postura_decubito": "Supino"})
        for txt_syn in (
            "Edema bilaterale alle caviglie",
            "Bilateral lower extremity edema",
            "Left leg swelling",
            "Swollen left calf",
            "Gamba sinistra gonfia",
            "Ptosi destra",
            "Ptôse palpébrale gauche",
            "Hautausschlag an Brust und Knöcheln",
        ):
            self.assertNotEqual(
                render_patient_svg({"eta": 50, "sesso": "M", "postura_decubito": "Supino"}, None, {"esame_obiettivo": txt_syn}),
                svg_base,
                f"Synonym not rendered: {txt_syn!r}",
            )

        # ---- M4: _detect_scene_mode negations, ER abbreviations, GCS<=12 guard, tripod ----
        self.assertEqual(_detect_scene_mode("Non deambulante, allettato", "", "", 15.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("Incapace di stazione eretta, supino", "", "", 15.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("", "Ambulatorio", "Non necessita di carrozzina.", 15.0), "chair")
        for abbr in ("PS", "ED", "ER", "DEA", "Notfallambulanz"):
            self.assertEqual(_detect_scene_mode("", abbr, "", 15.0), "bed_supine", f"ER abbr failed: {abbr}")
        self.assertEqual(_detect_scene_mode("In piedi", "", "", 6.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("Posizione a tripode", "PS", "", 15.0), "chair")

        # ---- M7: VITAL_THRESHOLDS sync (bradypnea, hypothermia, hyperpyrexia, high PAD) ----
        for crit_vit in ({"fr": 8}, {"tc": 34.5}, {"tc": 40.8}, {"pa_diastolica": 118}):
            svg_mon = render_patient_svg({"eta": 55, "sesso": "M", "postura_decubito": "Supino"}, crit_vit)
            self.assertIn("#D65A5A", svg_mon, f"Expected monitoring for {crit_vit}")

        # ---- M8 & B3: EGA SVG 1.1 fill-opacity, inclusive crit thresholds, EGV/CBG/pH urinario/LAC/bounds/spacing ----
        ega_crit_eq = render_ega_svg({"ega_ph": 7.25, "ega_lattati": 4.0, "ega_hco3": 15.0, "ega_pao2": 60.0}, is_dark=True, lang="de")
        self.assertNotIn("rgba(", ega_crit_eq)
        self.assertIn('fill-opacity="0.28"', ega_crit_eq)
        self.assertIn('x="184"', ega_crit_eq)
        self.assertIn("7.25 ↓‼", ega_crit_eq)
        self.assertNotIn("7.25  ↓", ega_crit_eq)
        self.assertIn("4.0 mmol/L ↑‼", ega_crit_eq)
        self.assertIn("15.0 mEq/L ↓‼", ega_crit_eq)
        self.assertIn("60.0 mmHg ↓‼", ega_crit_eq)

        for non_art in ("EGV", "GSV", "VBGA", "Emogasanalisi capillare", "Capillary blood gas (CBG)"):
            self.assertIsNone(
                get_report_ega_svg({"titolo_esame": non_art, "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.35}}),
                f"Non-arterial blood gas not excluded: {non_art}",
            )
        self.assertEqual(
            render_ega_svg(
                {"ega_ph": 74.0},
                [
                    {"parametro": "pH urinario", "valore": "5.5", "unita": ""},
                    {"parametro": "Lupus Anticoagulant (LAC)", "valore": "1.8", "unita": "ratio"},
                ],
            ),
            "",
        )

        # ---- M9: Phototype priority & disease/geography false positives ----
        self.assertEqual(_detect_skin_phototype("Uomo nord-africano di 42 anni", 0), "olive_tan")
        self.assertEqual(_detect_skin_phototype("Uomo sud-asiatico di 38 anni", 0), "olive_tan")
        self.assertNotEqual(_detect_skin_phototype("Paziente proveniente dall'Europa orientale", 0), "east_asian")
        self.assertNotEqual(_detect_skin_phototype("Tripanosomiasi africana in turista italiano", 0), "deep_brown")

        # ---- B1, B2, B4: parse_age_years, devices/signs, pruned <defs> ----
        self.assertAlmostEqual(parse_age_years("18 mesi"), 1.5, places=3)
        self.assertLess(parse_age_years("20 giorni"), 0.1)
        svg_dev = render_patient_svg(
            {"eta": 42, "sesso": "M", "reparto": "Sala Rossa", "postura_decubito": "Barella"},
            {"pa_sistolica": 100, "fc": 110, "fr": 20, "spo2": 94, "tc": 36.8, "gcs": 14},
            {"esame_obiettivo": "Collare cervicale posizionato, accesso venoso periferico, gozzo tiroideo, esoftalmo, ascite."},
        )
        ET.fromstring(svg_dev)
        self.assertIn('data-role="cervical-collar"', svg_dev)
        self.assertIn('data-role="iv-line"', svg_dev)
        self.assertIn('data-role="spo2-sensor"', svg_dev)
        self.assertIn('ry="4.3"', svg_dev)  # Exophthalmos scleral show

        # Dynamic <defs> pruning: standing SVG omits unused bed/chair/dvt/cuff gradients & has zero dangling url(#...)
        svg_stand = render_patient_svg({"eta": 35, "sesso": "M", "postura_decubito": "In piedi"})
        rt_st = ET.fromstring(svg_stand)
        for unused_id in ("mattressGrad", "pillowGrad", "sheetGrad", "chairGrad", "cuffGrad", "dvtGlow"):
            self.assertNotIn(f'id="{unused_id}"', svg_stand)
        defs_ids = {el.attrib["id"] for el in rt_st.findall(f".//{ns}defs/*") if "id" in el.attrib}
        used_ids = set(re.findall(r"url\(#([^)]+)\)", svg_stand))
        self.assertTrue(used_ids.issubset(defs_ids), f"Dangling defs references: {used_ids - defs_ids}")

    def test_ankiweb_legal_compliance_and_support_links(self):
        from clinsym_for_anki.core.open_access_media import USER_AGENT, _BLOCKED_LICENSE_RE, _OPEN_LICENSE_RE

        # 1. AGPL-3.0 LICENSE present in both repo root and bundled add-on tree
        for lic_p in (ROOT / "LICENSE", ROOT / "clinsym_for_anki" / "LICENSE"):
            self.assertTrue(lic_p.is_file(), f"Missing LICENSE file at {lic_p}")
            lic_txt = lic_p.read_text(encoding="utf-8")
            self.assertIn("AGPL-3.0-or-later", lic_txt)
            self.assertIn("https://github.com/filcristallo/clinsymforanki", lic_txt)

        # 2. manifest.json real GitHub URL + Wikimedia compliant User-Agent + NC licenses blocked
        manifest = json.loads((ROOT / "clinsym_for_anki" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["homepage"], "https://github.com/filcristallo/clinsymforanki")
        self.assertIn("https://github.com/filcristallo/clinsymforanki", USER_AGENT)
        self.assertTrue(_OPEN_LICENSE_RE.search("CC BY-SA 4.0"))
        self.assertTrue(_OPEN_LICENSE_RE.search("Public domain"))
        self.assertTrue(_BLOCKED_LICENSE_RE.search("CC BY-NC 4.0"))
        self.assertTrue(_BLOCKED_LICENSE_RE.search("NonCommercial"))

        # 3. TASL clickable source links, medical disclaimer, GitHub & Buy Me a Coffee in QBank + 5-lang i18n
        self.assertIn("https://buymeacoffee.com/filippocristallo", QBANK_SCRIPT_JS)
        self.assertIn("https://github.com/filcristallo/clinsymforanki", QBANK_SCRIPT_JS)
        self.assertIn("media-src-link", QBANK_SCRIPT_JS)
        self.assertIn("renderSupportCard", QBANK_SCRIPT_JS)
        self.assertIn("renderLegalFooter", QBANK_SCRIPT_JS)
        for lang_code in ("it", "en", "es", "fr", "de"):
            s_map = get_qbank_ui_strings(lang_code)
            for k in ("legal_disclaimer", "media_source_link", "support_title", "support_body", "support_cta", "support_short"):
                self.assertTrue(str(s_map.get(k) or "").strip(), f"Missing {k} for lang={lang_code}")

        # 4. README clean for AnkiWeb (no third-party trademarks or legacy refs, includes real links)
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("AMBOSS", readme)
        self.assertNotIn("Onigiri", readme)
        self.assertIn("https://github.com/filcristallo/clinsymforanki", readme)
        self.assertIn("https://buymeacoffee.com/filippocristallo", readme)
        self.assertIn("AGPL-3.0", readme)

        # 5. First-launch Anki language auto-detection + English international fallback
        import types as _types
        from clinsym_for_anki.core.storage import _sanitize_settings, detect_default_anki_language

        # Without Anki installed, default falls back cleanly to English + intl_who
        s_def = _sanitize_settings({"ui_language": "auto", "guideline_profile": "auto"})
        self.assertEqual(s_def["ui_language"], "en")
        self.assertEqual(s_def["guideline_profile"], "intl_who")

        for anki_locale, exp_lang, exp_gl in (
            ("it_IT", "it", "it_eu"),
            ("es-ES", "es", "intl_who"),
            ("fr", "fr", "intl_who"),
            ("de_DE", "de", "intl_who"),
            ("ja_JP", "en", "intl_who"),
            ("en_US", "en", "intl_who"),
        ):
            fake_anki = _types.ModuleType("anki")
            fake_anki_lang = _types.ModuleType("anki.lang")
            fake_anki_lang.current_lang = anki_locale
            fake_anki.lang = fake_anki_lang
            with patch.dict(sys.modules, {"anki": fake_anki, "anki.lang": fake_anki_lang}):
                self.assertEqual(detect_default_anki_language(), exp_lang)
                s_loc = _sanitize_settings({"ui_language": "auto", "guideline_profile": "auto"})
                self.assertEqual(s_loc["ui_language"], exp_lang)
                self.assertEqual(s_loc["guideline_profile"], exp_gl)

    def test_full_5_language_i18n_and_qt_mnemonic_escaping(self):
        import ast
        from clinsym_for_anki.ui.theme import qt_text

        self.assertEqual(qt_text("AI Engine & Sources"), "AI Engine && Sources")
        self.assertEqual(qt_text("Gemini Web Search & Clinical Guidelines"), "Gemini Web Search && Clinical Guidelines")
        self.assertEqual(qt_text("Plain text"), "Plain text")

        # 1. Every tr(...) call in the entire add-on MUST provide all 5 supported languages
        addon_root = ROOT / "clinsym_for_anki"
        missing_calls: list[str] = []
        for py_file in sorted(addon_root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "tr":
                        kws = {kw.arg for kw in node.keywords if kw.arg}
                        miss = [k for k in ("it", "en", "es", "fr", "de") if k not in kws]
                        if miss:
                            missing_calls.append(f"{py_file.relative_to(ROOT)}:{node.lineno} missing {miss}")
        self.assertEqual(missing_calls, [], f"Incomplete translations found:\n" + "\n".join(missing_calls))

        # 2. All Qt mnemonic-parsing widgets receiving tr(...) MUST wrap it with qt_text(...)
        mnemonic_ctors = {"QGroupBox", "QCheckBox", "QPushButton", "QAction", "QRadioButton"}
        mnemonic_methods = {"addTab", "addAction"}
        unescaped_widgets: list[str] = []

        def _contains_tr_without_qt_text(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Call):
                f = expr.func
                n = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if n == "qt_text":
                    return False
                if n == "tr":
                    return True
            return any(_contains_tr_without_qt_text(ch) for ch in ast.iter_child_nodes(expr))

        for py_file in sorted((addon_root / "ui").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname in mnemonic_ctors and node.args:
                        if _contains_tr_without_qt_text(node.args[0]):
                            unescaped_widgets.append(f"{py_file.relative_to(ROOT)}:{node.lineno} {fname}(...)")
                    elif fname in mnemonic_methods:
                        text_arg = node.args[1] if fname == "addTab" and len(node.args) >= 2 else (node.args[0] if node.args else None)
                        if text_arg is not None and _contains_tr_without_qt_text(text_arg):
                            unescaped_widgets.append(f"{py_file.relative_to(ROOT)}:{node.lineno} .{fname}(...)")
        self.assertEqual(unescaped_widgets, [], f"Qt mnemonic widgets missing qt_text():\n" + "\n".join(unescaped_widgets))

    def test_ssm_prompt_no_hardcoded_patient_anchors_and_prior_demographics(self):
        import importlib
        import types as _types

        fake_llm = MagicMock()
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = {
            "titolo_catalogo": "Dispnea acuta in paziente ambulatoriale",
            "specialita": "Pneumologia",
            "question_category": "diagnosis",
            "paziente": {
                "iniziali": "Sig.ra E. T.",
                "eta": 34,
                "sesso": "F",
                "peso_kg": 61,
                "altezza_cm": 166,
                "reparto": "Ambulatorio",
                "codice_triage": "Verde",
                "motivo_ingresso": "Dispnea episodica",
                "aspetto_generale": "Paziente collaborante.",
                "postura_decubito": "Seduta",
                "stato_coscienza": "Vigile e orientata",
                "colorito_cute": "Roseo",
            },
            "parametri_vitali": {
                "pa_sistolica": 116,
                "pa_diastolica": 72,
                "fc": 84,
                "ritmo_polso": "Regolare",
                "fr": 18,
                "spo2": 97,
                "ossigenoterapia_ingresso": "aria ambiente",
                "tc": 36.6,
                "gcs": 15,
            },
            "presentazione_e_anamnesi": "Donna di 34 anni riferisce episodi ricorrenti di dispnea notturna e sibili espiratori.",
            "esame_obiettivo": "Sibili espiratori diffusi all'auscultazione toracica.",
            "key_clues": ["dispnea notturna", "sibili espiratori"],
            "attending_tip": "Valuta la reversibilità dell'ostruzione bronchiale.",
            "esami_effettuati": [],
            "domanda": "Qual è la diagnosi più probabile?",
            "opzioni": [
                {"testo": "Asma bronchiale", "corretta": True, "spiegazione": "Quadro clinico tipico."},
                {"testo": "BPCO avanzata", "corretta": False, "spiegazione": "Meno probabile in giovane non fumatrice."},
                {"testo": "Fibrosi polmonare idiopatica", "corretta": False, "spiegazione": "Non presenta sibili episodici."},
                {"testo": "Scompenso cardiaco acuto", "corretta": False, "spiegazione": "Assenti segni di congestione."},
                {"testo": "Pneumotorace iperteso", "corretta": False, "spiegazione": "Parametri stabili."},
            ],
            "sintesi_diagnostico_terapeutica": "Spirometria con test di broncodilatazione.",
            "perla_clinica": "La variabilità dei sintomi è caratteristica.",
            "collegamento_flashcard": "Richiama i criteri clinici dell'asma.",
            "spiegazione_fonti_integrata": "",
        }
        card = ExtractedCard(
            cid=901,
            nid=901,
            deck_name="Pneumologia",
            model_name="Basic",
            tags=["Pneumologia"],
            front_text="Quali sono i sintomi cardinali dell'asma?",
            back_text="Dispnea episodica, sibili, tosse notturna.",
            full_text="Fronte: Quali sono i sintomi cardinali dell'asma?\nRetro: Dispnea episodica, sibili, tosse notturna.",
            topic_hint="Asma bronchiale",
        )
        prior = ["Sindrome coronarica acuta [patient: Sig. A. R., 64y, M]"]
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings=load_settings(),
            source_mode="cards_only",
            difficulty="Intermedio",
            question_type="diagnosis",
            question_language="it",
            previous_stems=prior,
            use_open_media=False,
        )

        self.assertEqual(fake_llm.chat_json.call_count, 1)
        kw = fake_llm.chat_json.call_args.kwargs
        self.assertEqual(kw["temperature"], 0.45)
        msgs = kw["messages"]
        sys_p = next(m["content"] for m in msgs if m["role"] == "system")
        usr_p = next(m["content"] for m in msgs if m["role"] == "user")

        self.assertIn("RULE #9", sys_p)
        self.assertIn("naturally varied patient parameters", sys_p)
        self.assertIn("Sindrome coronarica acuta [patient: Sig. A. R., 64y, M]", usr_p)
        self.assertIn("patient initials, ages", usr_p)
        for forbidden_anchor in (
            '"eta": 58',
            '"peso_kg": 76',
            '"altezza_cm": 174',
            "Sig. G. M.",
            '"codice_triage": "Giallo"',
            '"pa_sistolica": 132',
            '"ega_ph": 7.38',
            '"Hemoglobin"',
            "Cardiologia",
        ):
            self.assertNotIn(forbidden_anchor, usr_p, f"Found hardcoded anchor {forbidden_anchor!r} in user_prompt")

        # Verify _format_previous_stems in qbank_window includes prior demographics and skips excluded/non-ready slots
        fake_aqt = _types.ModuleType("aqt")
        fake_qt = _types.ModuleType("aqt.qt")
        fake_utils = _types.ModuleType("aqt.utils")
        fake_webview = _types.ModuleType("aqt.webview")
        fake_aqt.dialogs = MagicMock()
        fake_aqt.mw = MagicMock()
        for cls_name in ("QMainWindow", "QThread", "QTimer", "QVBoxLayout", "QWidget", "Qt"):
            setattr(fake_qt, cls_name, type(cls_name, (), {}))
        fake_qt.pyqtSignal = lambda *a, **kw: MagicMock()
        fake_utils.openLink = MagicMock()
        fake_utils.showInfo = MagicMock()
        fake_utils.showWarning = MagicMock()
        fake_webview.AnkiWebView = type("AnkiWebView", (), {})
        with patch.dict(
            sys.modules,
            {
                "aqt": fake_aqt,
                "aqt.qt": fake_qt,
                "aqt.utils": fake_utils,
                "aqt.webview": fake_webview,
            },
        ):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)
            slots = [
                _types.SimpleNamespace(
                    index=0,
                    status="ready",
                    question={
                        "titolo_catalogo": "Poliuria e dolore addominale",
                        "paziente": {"iniziali": "Sig. M.C.", "eta": 24, "sesso": "M"},
                    },
                ),
                _types.SimpleNamespace(
                    index=1,
                    status="ready",
                    question={
                        "titolo_catalogo": "Cefalea improvvisa",
                        "paziente": {},
                    },
                ),
                _types.SimpleNamespace(
                    index=2,
                    status="generating",
                    question={
                        "titolo_catalogo": "Non pronto",
                        "paziente": {"iniziali": "Sig.ra L.B.", "eta": 71, "sesso": "F"},
                    },
                ),
                _types.SimpleNamespace(
                    index=3,
                    status="ready",
                    question={
                        "titolo_catalogo": "Slot corrente escluso",
                        "paziente": {"iniziali": "Sig. P.V.", "eta": 42, "sesso": "M"},
                    },
                ),
            ]
            stems = qw_mod._format_previous_stems(slots, exclude_idx=3)
            self.assertEqual(
                stems,
                [
                    "Poliuria e dolore addominale [patient: Sig. M.C., 24y, M]",
                    "Cefalea improvvisa",
                ],
            )


if __name__ == "__main__":
    unittest.main()
