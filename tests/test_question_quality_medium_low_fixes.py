"""Regression tests for Medium (M1–M9) and Low (B1–B6) question-quality audit findings."""

from __future__ import annotations

import importlib
import math
import shutil
import subprocess
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import clinical_guidelines, i18n, open_access_media, storage
from clinsym_for_anki.core.card_extractor import (
    ExtractedCard,
    extract_cards_from_anki_collection,
    pick_next_card_seed,
)
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.ssm_generator import (
    QUESTION_TYPE_SPECS,
    _build_mcq_response_schema,
    _check_option_psychometrics,
    _infer_fast_topic_from_cards,
    _reconcile_ega_report,
    _reconcile_lab_row_flag,
    answer_ssm_tutor_chat_with_sources,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.core.visuals import compute_stability_label
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


def _base_card(
    cid: int = 5001,
    nid: int = 6001,
    deck: str = "Cardiologia",
    tags: list[str] | None = None,
    front: str = "Qual è la terapia di prima scelta?",
    back: str = "Amiodarone EV nella tachicardia ventricolare stabile",
    topic: str = "Tachicardia ventricolare",
) -> ExtractedCard:
    return ExtractedCard(
        cid=cid,
        nid=nid,
        deck_name=deck,
        model_name="Basic",
        tags=tags if tags is not None else ["Cardiologia::Aritmie"],
        front_text=front,
        back_text=back,
        extra_text="Nota extra: monitoraggio ECG continuo",
        full_text=f"Fronte: {front}\nRetro: {back}",
        topic_hint=topic,
    )


def _valid_payload(**overrides) -> dict:
    base = {
        "question_category": "diagnosis",
        "domanda": "Qual è la diagnosi più probabile?",
        "opzioni": [
            {"testo": "Pericardite acuta virale", "corretta": True, "spiegazione": "Dolore alleviato in posizione seduta."},
            {"testo": "Embolia polmonare acuta", "corretta": False, "spiegazione": "D-dimero e clinica meno tipici."},
            {"testo": "Dissezione aortica acuta", "corretta": False, "spiegazione": "Polsi simmetrici e PA stabile."},
            {"testo": "Infarto miocardico acuto", "corretta": False, "spiegazione": "ECG non localizzato."},
            {"testo": "Pneumotorace spontaneo", "corretta": False, "spiegazione": "Murmure vescicolare presente."},
        ],
        "titolo_catalogo": "Dolore toracico posizionale in giovane adulto",
        "specialita": "Cardiologia",
        "paziente": {
            "iniziali": "Sig. M. R.",
            "eta": 31,
            "sesso": "M",
            "peso_kg": 76,
            "altezza_cm": 179,
            "reparto": "Pronto Soccorso",
            "codice_triage": "Giallo",
            "motivo_ingresso": "Dolore toracico retrosternale",
            "aspetto_generale": "Paziente vigile, inclinato in avanti.",
            "postura_decubito": "Seduto",
            "stato_coscienza": "Vigile e orientato",
            "colorito_cute": "Roseo",
        },
        "parametri_vitali": {
            "pa_sistolica": 122,
            "pa_diastolica": 76,
            "fc": 98,
            "ritmo_polso": "Regolare",
            "fr": 18,
            "spo2": 98,
            "ossigenoterapia_ingresso": "aria ambiente",
            "tc": 37.8,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": "Uomo di 31 anni giunge per **dolore toracico acuto** che migliora inclinandosi in avanti dopo sindrome influenzale.",
        "esame_obiettivo": "Sfregamenti auscultabili lungo il margine sternale sinistro.",
        "physical_exam_media_query_en": "",
        "key_clues": ["dolore toracico acuto", "Sfregamenti auscultabili", "indizio inventato inesistente"],
        "attending_tip": "Osserva la modifica del dolore con la postura.",
        "esami_effettuati": [],
        "sintesi_diagnostico_terapeutica": "FANS ad alte dosi e colchicina secondo linee guida.",
        "perla_clinica": "Il dolore posizionale e gli sfregamenti sono altamente specifici.",
        "collegamento_flashcard": "Richiama i criteri clinici della carta.",
        "spiegazione_fonti_integrata": "",
    }
    base.update(overrides)
    return base


class TestQuestionQualityMediumLowFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # M1: Pediatric vitals in JS + infant physiological defaults in Python
    # ------------------------------------------------------------------
    def test_m1_pediatric_vitals_defaults_and_js_thresholds(self):
        self.assertIn("PEDIATRIC_VITAL_THRESHOLDS", QBANK_SCRIPT_JS)
        self.assertIn("getVitalThresholdsForAge", QBANK_SCRIPT_JS)
        self.assertIn("renderVitals(vit, etaNum)", QBANK_SCRIPT_JS)

        # Infant (2 months, eta=0.17) with missing vitals MUST receive infant defaults -> STABILE (green), NOT CRITICAL
        infant_payload = _valid_payload()
        infant_payload["paziente"]["eta"] = 0.17
        infant_payload["parametri_vitali"] = {"spo2": 98, "tc": 36.8, "gcs": 15}
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = infant_payload

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            use_open_media=False,
        )
        lbl, tone = compute_stability_label(q["parametri_vitali"], lang="it", age_years=q["paziente"]["eta"])
        self.assertEqual(tone, "green", f"M1: infant defaults yielded non-stable vital tone {tone!r} ({lbl}): {q['parametri_vitali']}")

    # ------------------------------------------------------------------
    # M2: Lab flag reconciliation + EGA table/chart sync & Henderson-Hasselbalch
    # ------------------------------------------------------------------
    def test_m2_lab_flag_reconciliation_and_ega_henderson_hasselbalch(self):
        # Lab flags
        r_low = _reconcile_lab_row_flag({"parametro": "K+", "valore": "3.0", "unita": "mEq/L", "range_rif": "3.5-5.0", "flag": "N"})
        self.assertEqual(r_low["flag"], "L")
        r_high = _reconcile_lab_row_flag({"parametro": "Lattati", "valore": "4.2", "unita": "mmol/L", "range_rif": "< 2.0", "flag": "N"})
        self.assertEqual(r_high["flag"], "H")
        r_norm = _reconcile_lab_row_flag({"parametro": "Na+", "valore": "140", "unita": "mEq/L", "range_rif": "135-145", "flag": "H"})
        self.assertEqual(r_norm["flag"], "N")
        r_crit = _reconcile_lab_row_flag({"parametro": "K+", "valore": "2.4", "unita": "mEq/L", "range_rif": "3.5-5.0", "flag": "CRIT"})
        self.assertEqual(r_crit["flag"], "CRIT")

        # EGA table vs dati_grafico sync + Henderson-Hasselbalch correction on impossible triad (pH 7.25, PaCO2 40, HCO3 24)
        ega_rep = {
            "titolo_esame": "Emogasanalisi Arteriosa",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "ega",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.25", "unita": "", "range_rif": "7.35-7.45", "flag": "L"},
                {"parametro": "PaCO2", "valore": "40", "unita": "mmHg", "range_rif": "35-45", "flag": "N"},
                {"parametro": "HCO3-", "valore": "24.0", "unita": "mEq/L", "range_rif": "22-26", "flag": "N"},
            ],
            "dati_grafico": {"ega_ph": 7.42, "ega_paco2": 40.0, "ega_hco3": 24.0},
        }
        _reconcile_ega_report(ega_rep)
        dg = ega_rep["dati_grafico"]
        # Synced pH from table (7.25) instead of stale chart (7.42)
        self.assertAlmostEqual(dg["ega_ph"], 7.25, places=2)
        # HCO3 corrected to satisfy Henderson-Hasselbalch (~17.0 mEq/L) and table updated + flagged L
        ph_recalc = 6.1 + math.log10(dg["ega_hco3"] / (0.03 * dg["ega_paco2"]))
        self.assertLessEqual(abs(dg["ega_ph"] - ph_recalc), 0.03)
        hco3_row = next(r for r in ega_rep["valori_tabella"] if r["parametro"] == "HCO3-")
        self.assertEqual(hco3_row["flag"], "L")
        self.assertAlmostEqual(float(hco3_row["valore"]), dg["ega_hco3"], places=1)

    # ------------------------------------------------------------------
    # M3: question_type schema lock & 2-step cognitive order
    # ------------------------------------------------------------------
    def test_m3_question_type_schema_constraint_and_two_step_guidance(self):
        sc_th = _build_mcq_response_schema("therapy")
        self.assertEqual(sc_th["properties"]["question_category"]["enum"], ["therapy"])
        sc_mix = _build_mcq_response_schema("mixed")
        self.assertEqual(len(sc_mix["properties"]["question_category"]["enum"]), 4)
        for cat in ("workup", "therapy", "mechanism"):
            self.assertIn("2-step", QUESTION_TYPE_SPECS[cat]["instruction"])

    # ------------------------------------------------------------------
    # M4: No untagged deck fusion, meta-tag filtering, back_text + cards[1] in RAG
    # ------------------------------------------------------------------
    def test_m4_no_untagged_deck_fusion_meta_tags_and_full_rag_query(self):
        # 1. Two unrelated untagged cards in same deck share deck-name topic_hint -> must NOT be fused
        c_peri = ExtractedCard(
            cid=1, nid=10, deck_name="Cardiologia", model_name="Basic", tags=[],
            front_text="Pericardite acuta: reperto ECG?", back_text="Sopraslivellamento ST diffuso",
            full_text="Pericardite acuta", topic_hint="Cardiologia",
        )
        c_sten = ExtractedCard(
            cid=2, nid=20, deck_name="Cardiologia", model_name="Basic", tags=[],
            front_text="Stenosi aortica severa: soffio?", back_text="Soffio sistolico eiettivo",
            full_text="Stenosi aortica", topic_hint="Cardiologia",
        )
        c_other = ExtractedCard(
            cid=3, nid=30, deck_name="Cardiologia", model_name="Basic", tags=["Cardiologia"],
            front_text="Scompenso cardiaco: BNP?", back_text="Elevato",
            full_text="Scompenso cardiaco", topic_hint="Cardiologia",
        )
        for sd in range(10):
            grp, _ = pick_next_card_seed([c_peri, c_sten, c_other], combine_related=True, seed=sd)
            self.assertEqual(len(grp), 1, f"M4: untagged/broad-tag cards in same deck were wrongly fused: {grp}")

        # 2. _infer_fast_topic_from_cards ignores leech / #AK_Step1_v12 and includes back_text + cards[1]
        c_anking = _base_card(
            tags=["leech", "#AK_Step1_v12::Cardiology::Myocardial_Infarction"],
            front="First-line antiplatelet?",
            back="Aspirin 300 mg chewed immediately",
        )
        c_comp = _base_card(cid=5002, nid=6002, front="STEMI reperfusion window?", back="Primary PCI < 120 min", topic="STEMI PCI")
        ti = _infer_fast_topic_from_cards([c_anking, c_comp], lang="en")
        self.assertEqual(ti["specialty"], "Cardiology")
        self.assertIn("Aspirin 300 mg", ti["core_concept"])
        self.assertIn("STEMI PCI", ti["core_concept"])

        # 3. initial_rag_query includes back_text & cards[1]
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload()
        rag_mock = MagicMock()
        rag_mock.retrieve_matching_chunks.return_value = []
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[c_anking, c_comp],
            settings={"ui_language": "en", "guideline_profile": "intl_who", "active_doc_hashes": ["a" * 32]},
            rag_engine=rag_mock,
            source_mode="cards_rag",
            use_open_media=False,
        )
        q_sent = rag_mock.retrieve_matching_chunks.call_args.kwargs["query"]
        self.assertIn("Aspirin 300 mg", q_sent)
        self.assertIn("Primary PCI", q_sent)

    # ------------------------------------------------------------------
    # M5: Dead-code < 6 char filter now rejects Image Occlusion / tiny cards
    # ------------------------------------------------------------------
    def test_m5_extractor_filters_tiny_and_image_occlusion_cards(self):
        fake_note_io = types.SimpleNamespace(
            id=901,
            mid=1,
            tags=["Anatomy"],
            fields=["1", '<img src="occ.png">', '<svg></svg>'],
            note_type=lambda: {"name": "Image Occlusion", "flds": [{"name": "Header"}, {"name": "Image"}, {"name": "Masks"}]},
        )
        fake_note_ok = types.SimpleNamespace(
            id=902,
            mid=2,
            tags=["Cardio"],
            fields=["Qual è il segno ECG di pericardite?", "Sottoslivellamento PR diffuso"],
            note_type=lambda: {"name": "Basic", "flds": [{"name": "Front"}, {"name": "Back"}]},
        )
        cards_by_id = {
            1: types.SimpleNamespace(id=1, did=1, ord=0, queue=2, type=2, ivl=10, reps=3, lapses=0, note=lambda: fake_note_io),
            2: types.SimpleNamespace(id=2, did=1, ord=0, queue=2, type=2, ivl=10, reps=3, lapses=0, note=lambda: fake_note_ok),
        }
        fake_col = types.SimpleNamespace(
            get_card=lambda cid: cards_by_id[cid],
            decks=types.SimpleNamespace(name=lambda did: "Medicina"),
        )
        extracted = extract_cards_from_anki_collection(fake_col, card_ids=[1, 2])
        self.assertEqual([c.nid for c in extracted], [902], "M5: Image Occlusion / 1-char card must be filtered out")

    # ------------------------------------------------------------------
    # M6: Verbatim key_clues validation + inline Markdown in applyCluesAndHighlights
    # ------------------------------------------------------------------
    def test_m6_verbatim_key_clues_and_markdown_aware_highlighter(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload()
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            use_open_media=False,
        )
        self.assertIn("dolore toracico acuto", q["key_clues"])
        self.assertIn("Sfregamenti auscultabili", q["key_clues"])
        self.assertNotIn("indizio inventato inesistente", q["key_clues"])

        self.assertIn("splitInlineStyleAtoms", QBANK_SCRIPT_JS)
        self.assertIn("renderReports(q.esami_effettuati, revealed, q.key_clues, slot.show_key_clues)", QBANK_SCRIPT_JS)

        # Verify JS syntax & inline bold + clue matching via Node if available
        if shutil.which("node"):
            js_code = QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")
            hook = (
                "  window.__testHooks = { getVitalThresholdsForAge: getVitalThresholdsForAge, "
                "applyCluesAndHighlights: applyCluesAndHighlights, renderVitals: renderVitals };\n"
                "  window.ClinSymApp = {"
            )
            self.assertIn("  window.ClinSymApp = {", js_code)
            js_code = js_code.replace("  window.ClinSymApp = {", hook, 1)
            test_harness = (
                "global.window = {};\n"
                "global.document = { addEventListener: function(){}, getElementById: function(){ return null; }, "
                "querySelectorAll: function(){ return []; }, documentElement: { setAttribute: function(){}, style: {} } };\n"
                + js_code
                + "\n"
                + "var H = window.__testHooks;\n"
                + "if (!H || typeof H.getVitalThresholdsForAge !== 'function') process.exit(2);\n"
                + "var ped = H.getVitalThresholdsForAge(2);\n"
                + "if (ped.fc.warn_high !== 145) process.exit(3);\n"
                + "var vitHtml = H.renderVitals({ pa_sistolica: 92, pa_diastolica: 58, fc: 125, fr: 30, spo2: 98, tc: 36.8, gcs: 15 }, 2);\n"
                + "if (vitHtml.indexOf('crit') !== -1 || vitHtml.indexOf('warn') !== -1) process.exit(5);\n"
                + "var html = H.applyCluesAndHighlights('Paziente con **dolore toracico acuto**.', ['dolore toracico acuto'], true, [], 'pres');\n"
                + "if (html.indexOf('<strong>') === -1 || html.indexOf('key-clue') === -1 || html.indexOf('**') !== -1) process.exit(4);\n"
                + "console.log('JS_OK');\n"
            )
            proc = subprocess.run(["node", "-e", test_harness], capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, f"M1/M6 JS check failed: {proc.stderr}")
            self.assertIn("JS_OK", proc.stdout)

    # ------------------------------------------------------------------
    # M7: Psychometric option checks (meta-options, near-duplicates, length bias)
    # ------------------------------------------------------------------
    def test_m7_option_psychometrics_detector_and_retry(self):
        meta_opts = [
            {"testo": "Furosemide EV", "corretta": True},
            {"testo": "Propranololo EV", "corretta": False},
            {"testo": "Atropina EV", "corretta": False},
            {"testo": "Amiodarone EV", "corretta": False},
            {"testo": "Tutte le precedenti", "corretta": False},
        ]
        self.assertTrue(any("meta-option" in w for w in _check_option_psychometrics(meta_opts)))

        dup_opts = [
            {"testo": "Amiodarone 300 mg EV", "corretta": True},
            {"testo": "Amiodarone endovenoso", "corretta": False},
            {"testo": "Atropina 0.5 mg EV", "corretta": False},
            {"testo": "Furosemide 40 mg EV", "corretta": False},
            {"testo": "Adenosina 6 mg EV", "corretta": False},
        ]
        self.assertTrue(any("near-duplicate" in w for w in _check_option_psychometrics(dup_opts)))

        biased_opts = [
            {"testo": "Somministrazione endovenosa immediata di ceftriaxone 2 g associata ad azitromicina 500 mg e idratazione bilanciata", "corretta": True},
            {"testo": "Amoxicillina", "corretta": False},
            {"testo": "Furosemide", "corretta": False},
            {"testo": "Atropina", "corretta": False},
            {"testo": "Omeprazolo", "corretta": False},
        ]
        self.assertTrue(any("length bias" in w for w in _check_option_psychometrics(biased_opts)))

    # ------------------------------------------------------------------
    # M8: Grounding policy fallback on cards_rag 0-chunk and hybrid web failure
    # ------------------------------------------------------------------
    def test_m8_grounding_policy_fallbacks_and_rag_status(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload()
        rag_empty = MagicMock()
        rag_empty.retrieve_matching_chunks.return_value = []

        # 1. cards_rag with 0 chunks -> rag_grounding_status="unavailable" & policy falls back to cards_only
        q_rag = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "en", "guideline_profile": "intl_who", "active_doc_hashes": ["b" * 32]},
            rag_engine=rag_empty,
            source_mode="cards_rag",
            question_language="en",
            use_open_media=False,
        )
        self.assertEqual(q_rag["rag_grounding_status"], "unavailable")
        sys_p_rag = fake_llm.chat_json.call_args.kwargs["messages"][0]["content"]
        self.assertIn("strictly to the selected Anki flashcard", sys_p_rag)
        self.assertNotIn("local RAG clinical documents provided above", sys_p_rag)

        # 2. hybrid with failed web search and 0 RAG -> policy falls back to cards_only
        fake_llm.chat_with_search.side_effect = RuntimeError("network error")
        q_hyb = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "en", "guideline_profile": "us_msd", "gemini_web_search_enabled": True},
            source_mode="hybrid",
            question_language="en",
            use_open_media=False,
        )
        self.assertEqual(q_hyb["web_grounding_status"], "unavailable")
        sys_p_hyb = fake_llm.chat_json.call_args.kwargs["messages"][0]["content"]
        self.assertIn("strictly to the selected Anki flashcard", sys_p_hyb)

        # 3. Localized UI string exists in all 5 languages and wired in QBANK_SCRIPT_JS
        for lang_code in i18n.SUPPORTED_LANGUAGES:
            self.assertTrue(i18n.get_qbank_ui_strings(lang_code).get("rag_grounding_unavailable"))
        self.assertIn("rag_grounding_status", QBANK_SCRIPT_JS)
        self.assertIn("rag_grounding_unavailable", QBANK_SCRIPT_JS)

    # ------------------------------------------------------------------
    # M9: AI Tutor receives paziente, ritmo_polso, back_preview, source_mode & 5-lang priming
    # ------------------------------------------------------------------
    def test_m9_and_b6_tutor_context_completeness_and_multilang_priming(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload()
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            use_open_media=False,
        )
        self.assertEqual(q["source_mode"], "cards_only")
        self.assertIn("Amiodarone EV", q["source_cards"][0]["back_preview"])

        fake_llm.chat.return_value = "Risposta clinica del tutor."
        answer_ssm_tutor_chat_with_sources(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Qual è il dosaggio pro-kg?",
            lang="de",
            use_web_search=False,
            guideline_profile="auto",
        )
        msgs = fake_llm.chat.call_args.kwargs["messages"]
        sys_msg = msgs[0]["content"]
        usr_msg = msgs[1]["content"]
        asst_msg = msgs[2]["content"]
        self.assertIn("76.0 kg", usr_msg)
        self.assertIn("179.0 cm", usr_msg)
        self.assertIn("Regolare", usr_msg)
        self.assertIn("Amiodarone EV", usr_msg)
        # cards_only source_mode honored in German!
        self.assertIn("Anki-Karte", sys_msg)
        # German priming (B6)
        self.assertIn("Leitlinien", asst_msg)

    # ------------------------------------------------------------------
    # B1, B2, B3, B4, B6: previous_stems/cycled, auto guideline_profile, triage, tip, i18n
    # ------------------------------------------------------------------
    def test_b1_b2_b3_b4_b6_remaining_low_fixes(self):
        # B1: _format_previous_stems includes category + answer
        fake_aqt = types.ModuleType("aqt")
        fake_aqt.dialogs = MagicMock()
        fake_aqt.mw = MagicMock()
        fake_qt = types.ModuleType("aqt.qt")
        for attr in (
            "QApplication", "QDialog", "QHBoxLayout", "QLabel", "QMainWindow",
            "QMessageBox", "QPushButton", "QThread", "QTimer", "QUrl",
            "QVBoxLayout", "QWidget", "Qt", "pyqtSignal", "QDesktopServices",
        ):
            setattr(fake_qt, attr, type(attr, (), {}) if attr.startswith("Q") else MagicMock())
        fake_qt.pyqtSignal = lambda *a, **k: MagicMock()
        fake_theme = types.ModuleType("aqt.theme")
        fake_theme.theme_manager = MagicMock(night_mode=False)
        fake_utils = types.ModuleType("aqt.utils")
        fake_utils.openLink = MagicMock()
        fake_utils.showInfo = MagicMock()
        fake_utils.showWarning = MagicMock()
        fake_utils.askUser = MagicMock(return_value=True)
        fake_utils.tooltip = MagicMock()
        fake_hooks = types.ModuleType("aqt.gui_hooks")
        fake_hooks.theme_did_change = []
        fake_webview = types.ModuleType("aqt.webview")
        fake_webview.AnkiWebView = type("AnkiWebView", (), {})
        aqt_stubs = {
            "aqt": fake_aqt,
            "aqt.qt": fake_qt,
            "aqt.theme": fake_theme,
            "aqt.utils": fake_utils,
            "aqt.gui_hooks": fake_hooks,
            "aqt.webview": fake_webview,
        }
        with patch.dict(sys.modules, aqt_stubs):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            _format_previous_stems = qw_mod._format_previous_stems
        slot_obj = types.SimpleNamespace(
            index=0,
            status="ready",
            question={
                "titolo_catalogo": "Dispnea acuta",
                "question_category": "therapy",
                "correct_text": "Furosemide 40 mg EV",
                "paziente": {"iniziali": "Sig. A. B.", "eta": 64, "sesso": "M"},
            },
        )
        stems = _format_previous_stems([slot_obj], exclude_idx=1)
        self.assertEqual(len(stems), 1)
        self.assertIn("Dispnea acuta [patient: Sig. A. B., 64y, M]", stems[0])
        self.assertIn("cat=therapy", stems[0])
        self.assertIn("answer=Furosemide 40 mg EV", stems[0])

        # B2: auto guideline profile resolved from question_language & 5-language policy + hybrid hierarchy
        self.assertEqual(clinical_guidelines.resolve_guideline_profile("auto", "en"), "intl_who")
        self.assertEqual(clinical_guidelines.resolve_guideline_profile("auto", "it"), "it_eu")
        s_en_on_it = storage._sanitize_settings({"ui_language": "it", "question_language": "en", "guideline_profile": "auto"})
        self.assertEqual(s_en_on_it["guideline_profile"], "intl_who")
        hyb_fr = clinical_guidelines.build_guideline_policy_prompt_block(
            "it_eu", "local_priority", lang="fr", source_mode="hybrid", has_rag=True, has_web=True
        )
        self.assertIn("Hiérarchie des sources hybrides", hyb_fr)
        hyb_es = clinical_guidelines.build_guideline_policy_prompt_block("us_msd", "local_priority", lang="es")
        self.assertIn("ESTADOS UNIDOS", hyb_es)

        # B3 & B4: localized outpatient triage fallback + attending_tip <= 160 chars & exclusive overlap scrubbed
        payload_b = _valid_payload(
            attending_tip="Think about pericardite and compare every single hemodynamic and electrocardiographic finding carefully across the entire prolonged hospital course to narrow down your differential diagnosis step by step without missing anything.",
        )
        payload_b["paziente"]["reparto"] = "Outpatient Clinic"
        payload_b["paziente"]["codice_triage"] = ""
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = payload_b
        q_b = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_base_card()],
            settings={"ui_language": "en", "guideline_profile": "auto"},
            source_mode="cards_only",
            question_language="en",
            cycled=True,
            use_open_media=False,
        )
        self.assertEqual(q_b["paziente"]["codice_triage"], "Green")
        self.assertLessEqual(len(q_b["attending_tip"]), 160)
        self.assertNotIn("pericardite", q_b["attending_tip"].lower())
        usr_prompt_b = fake_llm.chat_json.call_args_list[0].kwargs["messages"][1]["content"]
        self.assertIn("RECYCLED FLASHCARD NOTICE", usr_prompt_b)

        # B6: ES/FR/DE media view labels & EO captions + per-slot article lang + singular infant age
        self.assertEqual(open_access_media._format_view_label("frontal", "es"), "Proyección frontal (PA/AP)")
        self.assertEqual(open_access_media._format_view_label("frontal", "fr"), "Incidence de face (PA/AP)")
        self.assertEqual(open_access_media._format_view_label("frontal", "de"), "Frontale Aufnahme (PA/AP)")
        eo_de = open_access_media._deterministic_eo_plan("Erythema migrans am Oberschenkel", lang="de")
        self.assertIsNotNone(eo_de)
        self.assertEqual(eo_de["clinical_subject_neutral"], "Ringförmige erythematöse Hautläsion")
        self.assertIn("q.question_language || state.question_language_resolved", QBANK_SCRIPT_JS)
        self.assertIn('T("age_month"', QBANK_SCRIPT_JS)
        self.assertIn('T("age_day"', QBANK_SCRIPT_JS)


if __name__ == "__main__":
    unittest.main()
