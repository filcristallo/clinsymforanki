"""
Regression tests for the diagnostic exam display & structure audit fixes:
- Cross-exam splitting (e.g. PCR/CBC inside X-ray, non-ABG labs inside EGA)
- Preservation of native instrumental measurements (ECG Ritmo, Echo FE, Spirometry FEV1/FVC)
- Quality gate detection & retry on cross-exam contamination
- Workup media leak prevention when target exam slips into esami_effettuati
- Lab flag reconciliation (thousands separators, operators, sex-stratified ranges, titers, `to` ranges)
- EGA kPa->mmHg and lactate mg/dL->mmol/L conversion without double-conversion, VBG/Imaging guards, blue low-value SVG color
- Multilingual `_detect_report_modality` and Lab/EGA media guards in `open_access_media.py`
- Read-time normalization before `render_patient_svg` in `qbank_window.py`
- Tutor AI context (>4 exams + `dati_grafico` EGA values)
- JS `renderReports` UI behavior via Node (category badges, no VALIDATO, empty filtering,
  EGA core-row dedup, metric strips, imaging key findings pills, placeholder suppression,
  hidden empty columns, multilingual flags, `pre-wrap` on `.report-desc`).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure headless Anki stubs exist if running standalone
if "aqt" not in sys.modules:
    import types

    aqt_mod = types.ModuleType("aqt")
    aqt_mod.mw = None
    aqt_mod.dialogs = MagicMock()
    aqt_mod.gui_hooks = MagicMock()
    qt_mod = types.ModuleType("aqt.qt")
    for _cls in ("QMainWindow", "QThread", "QTimer", "QVBoxLayout", "QWidget", "Qt"):
        setattr(qt_mod, _cls, type(_cls, (), {}))
    qt_mod.pyqtSignal = lambda *a, **kw: MagicMock()
    utils_mod = types.ModuleType("aqt.utils")
    utils_mod.openLink = MagicMock()
    utils_mod.showInfo = MagicMock()
    utils_mod.showWarning = MagicMock()
    wv_mod = types.ModuleType("aqt.webview")
    wv_mod.AnkiWebView = type("AnkiWebView", (), {})
    sys.modules.setdefault("aqt", aqt_mod)
    sys.modules.setdefault("aqt.qt", qt_mod)
    sys.modules.setdefault("aqt.utils", utils_mod)
    sys.modules.setdefault("aqt.webview", wv_mod)

from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.exam_reports import (
    inspect_exam_structure_issues,
    normalize_exam_reports,
    normalize_flag,
)
from clinsym_for_anki.core.i18n import get_qbank_ui_strings
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import (
    OpenAccessMediaProvider,
    _detect_report_modality,
)
from clinsym_for_anki.core.ssm_generator import (
    _reconcile_ega_report,
    _reconcile_lab_row_flag,
    answer_ssm_tutor_chat,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.core.visuals import (
    _extract_ega_values,
    get_report_ega_svg,
    render_ega_svg,
)
from clinsym_for_anki.ui.qbank_template import QBANK_HEAD_CSS, QBANK_SCRIPT_JS
from clinsym_for_anki.ui.qbank_window import ClinSymQBankWindow


def _sample_card(topic: str = "Polmonite lobare") -> ExtractedCard:
    return ExtractedCard(
        cid=901,
        nid=9001,
        deck_name="Pneumologia",
        model_name="Basic",
        tags=["pneumo"],
        front_text=f"{topic}: reperto radiologico tipico?",
        back_text="Consolidamento parenchimale lobare con broncogramma aereo.",
        extra_text="",
        cloze_targets=[],
        full_text=f"Fronte: {topic}\nRetro: Consolidamento lobare.",
        topic_hint=topic,
        card_state="review",
        is_suspended=False,
        is_buried=False,
        lapses=0,
        reps=3,
        ivl=7,
    )


def _base_llm_payload(esami: list[dict], question_category: str = "diagnosis", options: list[dict] | None = None) -> dict:
    if options is None:
        options = [
            {"testo": "Polmonite lobare destra", "corretta": True, "spiegazione": "Consolidamento con febbre."},
            {"testo": "Pneumotorace spontaneo", "corretta": False, "spiegazione": "Ipertrasparenza senza trama."},
            {"testo": "Versamento pleurico massivo", "corretta": False, "spiegazione": "Opacamento omogeneo declive."},
            {"testo": "Edema polmonare acuto", "corretta": False, "spiegazione": "Opacità bilaterali a farfalla."},
            {"testo": "Atelettasia totale sinistra", "corretta": False, "spiegazione": "Attrazione del mediastino."},
        ]
    return {
        "question_category": question_category,
        "domanda": "Qual è la diagnosi più probabile?",
        "opzioni": options,
        "titolo_catalogo": "Febbre e tosse produttiva",
        "specialita": "Pneumologia",
        "paziente": {
            "iniziali": "Sig. A.B.",
            "eta": 62,
            "sesso": "M",
            "peso_kg": 76.0,
            "altezza_cm": 175.0,
            "reparto": "Pronto Soccorso",
            "codice_triage": "Giallo",
            "motivo_ingresso": "Febbre e dispnea da 3 giorni",
            "aspetto_generale": "Vigile, lievemente tachipnoico.",
            "postura_decubito": "Semiseduto",
            "stato_coscienza": "Vigile e orientato",
            "colorito_cute": "Roseo",
        },
        "parametri_vitali": {
            "pa_sistolica": 124,
            "pa_diastolica": 78,
            "fc": 102,
            "ritmo_polso": "Regolare",
            "fr": 24,
            "spo2": 93,
            "ossigenoterapia_ingresso": "aria ambiente",
            "tc": 38.6,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": "Uomo di 62 anni si presenta con febbre, tosse produttiva e dolore pleuritico da tre giorni.",
        "esame_obiettivo": "Ipofonesi e crepitii basali a destra, soffio bronchiale.",
        "physical_exam_media_query_en": "",
        "key_clues": ["febbre", "crepitii basali a destra"],
        "attending_tip": "Integra quadro infiammatorio ed esame obiettivo toracico.",
        "esami_effettuati": esami,
        "sintesi_diagnostico_terapeutica": "Antibioticoterapia empirica secondo linee guida.",
        "perla_clinica": "Il broncogramma aereo orienta verso un processo alveolare.",
        "collegamento_flashcard": "Richiama il quadro tipico della flashcard.",
        "spiegazione_fonti_integrata": "",
    }


class TestExamDisplayAuditFixes(unittest.TestCase):
    def test_hybrid_xray_with_pcr_and_cbc_splits_cleanly(self):
        hybrid = [
            {
                "titolo_esame": "RX Torace ed Esami ematochimici",
                "unita_operativa": "Pronto Soccorso",
                "categoria": "Imaging",
                "valori_tabella": [
                    {"parametro": "PCR", "valore": "142 mg/L", "unita": "mg/L", "range_rif": "< 5", "flag": "H"},
                    {"parametro": "Globuli bianchi (WBC)", "valore": "16,400", "unita": "/µL", "range_rif": "4000-11000", "flag": "H"},
                    {"parametro": "Indice cardiotoracico", "valore": "0.48", "unita": "none", "range_rif": "< 0.50", "flag": "N"},
                ],
                "referto_descrittivo": "Tecnica: due proiezioni.\nReperti: addensamento basale destro.",
                "tipo_grafico": "imaging_card",
                "media_modality": "xray",
                "media_query_en": "right lower lobe pneumonia chest x-ray",
                "desired_views": ["frontal", "lateral"],
                "dati_grafico": {"imaging_segni_chiave": ["Addensamento basale destro"]},
            },
            # Completely empty report must be dropped
            {
                "titolo_esame": "Esame vuoto",
                "categoria": "Laboratorio",
                "valori_tabella": [],
                "referto_descrittivo": "   ",
                "tipo_grafico": "none",
                "media_modality": "none",
            },
        ]
        issues = inspect_exam_structure_issues(hybrid)
        self.assertTrue(len(issues) >= 2, f"Expected hybrid title + cross-exam row issues, got {issues}")

        out = normalize_exam_reports(hybrid, lang="it")
        # Ordered canonically: Laboratorio first, Imaging second; empty dropped
        self.assertEqual([r["categoria"] for r in out], ["Laboratorio", "Imaging"])
        lab_rep, img_rep = out
        lab_params = [r["parametro"] for r in lab_rep["valori_tabella"]]
        self.assertEqual(lab_params, ["PCR", "Globuli bianchi (WBC)"])
        # Duplicate trailing unit stripped on PCR
        self.assertEqual(lab_rep["valori_tabella"][0]["valore"], "142")
        self.assertEqual(lab_rep["media_modality"], "none")
        self.assertEqual(lab_rep["desired_views"], [])
        self.assertNotIn("diagnostica", lab_rep["unita_operativa"].lower())
        # Imaging retains native instrumental measurement, strips `"none"` placeholder, trims combined title
        self.assertEqual([r["parametro"] for r in img_rep["valori_tabella"]], ["Indice cardiotoracico"])
        self.assertEqual(img_rep["valori_tabella"][0]["unita"], "")
        self.assertEqual(img_rep["titolo_esame"], "RX Torace")
        self.assertEqual(img_rep["media_modality"], "xray")

    def test_ega_splits_non_abg_rows_and_preserves_poc_rows(self):
        reports = [
            {
                "titolo_esame": "Emogasanalisi Arteriosa",
                "categoria": "Emogasanalisi",
                "tipo_grafico": "ega",
                "media_modality": "xray",  # invalid on EGA
                "valori_tabella": [
                    {"parametro": "pH", "valore": "7.28", "unita": "none", "range_rif": "7.35-7.45", "flag": "L"},
                    {"parametro": "Potassio (K+)", "valore": "3.1", "unita": "mEq/L", "range_rif": "3.5-5.0", "flag": "L"},
                    {"parametro": "PCR", "valore": "85", "unita": "mg/L", "range_rif": "< 5", "flag": "H"},
                    {"parametro": "Globuli bianchi", "valore": "15200", "unita": "/µL", "range_rif": "4000-11000", "flag": "H"},
                ],
                "referto_descrittivo": "Acidosi metabolica.",
                "dati_grafico": {"ega_ph": 7.28, "ega_paco2": 28.0, "ega_hco3": 13.0},
            }
        ]
        out = normalize_exam_reports(reports, lang="it")
        self.assertEqual([r["categoria"] for r in out], ["Laboratorio", "Emogasanalisi"])
        self.assertEqual([r["parametro"] for r in out[0]["valori_tabella"]], ["PCR", "Globuli bianchi"])
        self.assertEqual([r["parametro"] for r in out[1]["valori_tabella"]], ["pH", "Potassio (K+)"])
        self.assertEqual(out[1]["media_modality"], "none")
        self.assertEqual(out[1]["valori_tabella"][0]["unita"], "")

    def test_quality_gate_retries_cross_exam_and_blocks_workup_media_leak(self):
        dirty_hybrid = _base_llm_payload(
            esami=[
                {
                    "titolo_esame": "Chest X-ray",
                    "unita_operativa": "Radiology",
                    "categoria": "Imaging",
                    "valori_tabella": [
                        {"parametro": "CRP", "valore": "110", "unita": "mg/L", "range_rif": "< 5", "flag": "H"},
                    ],
                    "referto_descrittivo": "Focal opacity.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "xray",
                    "media_query_en": "pneumonia chest x-ray",
                    "desired_views": ["frontal"],
                    "dati_grafico": {},
                }
            ]
        )
        clean_split = _base_llm_payload(
            esami=[
                {
                    "titolo_esame": "Blood panel",
                    "unita_operativa": "Clinical Laboratory",
                    "categoria": "Laboratorio",
                    "valori_tabella": [
                        {"parametro": "CRP", "valore": "110", "unita": "mg/L", "range_rif": "< 5", "flag": "H"},
                    ],
                    "referto_descrittivo": "",
                    "tipo_grafico": "none",
                    "media_modality": "none",
                    "media_query_en": "",
                    "desired_views": [],
                    "dati_grafico": {},
                },
                {
                    "titolo_esame": "Chest X-ray",
                    "unita_operativa": "Diagnostic Imaging",
                    "categoria": "Imaging",
                    "valori_tabella": [],
                    "referto_descrittivo": "Right lower lobe consolidation.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "xray",
                    "media_query_en": "right lower lobe pneumonia chest x-ray",
                    "desired_views": ["frontal"],
                    "dati_grafico": {"imaging_segni_chiave": ["Right lower lobe consolidation"]},
                },
            ]
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [dirty_hybrid, clean_split]
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card()],
            settings={"ui_language": "en", "guideline_profile": "int"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 2, "Expected corrective retry on hybrid exam")
        self.assertEqual([r["categoria"] for r in q["esami_effettuati"]], ["Laboratorio", "Imaging"])

        # Workup media leak guard: target exam slipped into esami_effettuati -> media provider MUST NOT fetch it
        workup_payload = _base_llm_payload(
            question_category="workup",
            options=[
                {"testo": "Angio-TC torace", "corretta": True, "spiegazione": "Gold standard."},
                {"testo": "Scintigrafia ossea", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "Coloscopia", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "Spirometria globale", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "RM encefalo", "corretta": False, "spiegazione": "Non indicata."},
            ],
            esami=[
                {
                    "titolo_esame": "Angio-TC torace",
                    "unita_operativa": "Radiologia",
                    "categoria": "Imaging",
                    "valori_tabella": [],
                    "referto_descrittivo": "Difetto di riempimento.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "ct",
                    "media_query_en": "pulmonary embolism CT angiography",
                    "desired_views": ["axial"],
                    "dati_grafico": {},
                }
            ],
        )
        fake_llm2 = MagicMock(spec=LLMClient)
        fake_llm2.has_gemini_key = True
        fake_llm2.chat_json.return_value = workup_payload
        fake_media = MagicMock()
        fake_media.fetch_all_for_report.return_value = []
        fake_media.fetch_all_for_physical_exam.return_value = []
        generate_ssm_question_from_cards(
            llm=fake_llm2,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card("Embolia polmonare")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="workup",
            question_language="it",
            use_open_media=True,
            media_provider=fake_media,
        )
        for call in fake_media.fetch_all_for_report.call_args_list:
            passed_rep = call.args[0]
            self.assertEqual(passed_rep["media_modality"], "none")
            self.assertEqual(passed_rep["media_query_en"], "")

    def test_reconcile_lab_row_flag_edge_cases(self):
        # Thousands separators (US & EU)
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "D-dimer", "valore": "1,250", "range_rif": "< 500", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "NT-proBNP", "valore": "3,400", "range_rif": "< 125", "flag": "CRIT"})["flag"], "CRIT")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "WBC", "valore": "18,500", "range_rif": "4000-11000", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "WBC", "valore": "18.500", "range_rif": "4000-11000", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Platelets", "valore": "650,000", "range_rif": "150000-400000", "flag": "H"})["flag"], "H")
        # Inequality operators in valore
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "CRP", "valore": "> 5.0", "range_rif": "<= 5.0", "flag": "H"})["flag"], "H")
        # Sex-stratified range skipped (never forced to L based on M range)
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Hb", "valore": "12.8", "range_rif": "M: 13.5-17.5 / F: 12.0-16.0", "flag": "N"})["flag"], "N")
        # Antibody titers skipped
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "ANA", "valore": "1:640", "range_rif": "< 40", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "ANA", "valore": "1:80", "range_rif": "< 1:160", "flag": "N"})["flag"], "N")
        # Textual `to` range separator
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "BE", "valore": "-5.0", "range_rif": "-2 to +2", "flag": "N"})["flag"], "L")
        # Multilingual flag normalizer
        self.assertEqual(normalize_flag("BAJO"), "L")
        self.assertEqual(normalize_flag("ÉLEVÉ"), "H")
        self.assertEqual(normalize_flag("BAS"), "L")
        self.assertEqual(normalize_flag("HOCH"), "H")
        self.assertEqual(normalize_flag("NIEDRIG"), "L")
        self.assertEqual(normalize_flag("CRÍTICO"), "CRIT")
        self.assertEqual(normalize_flag("CRITIQUE"), "CRIT")
        self.assertEqual(normalize_flag("KRITISCH"), "CRIT")
        self.assertEqual(normalize_flag("POSITIF"), "POS")
        self.assertEqual(normalize_flag("NÉGATIF"), "NEG")

    def test_ega_kpa_and_lactate_mgdl_no_double_conversion_and_blue_low_color(self):
        # 1. _reconcile_ega_report converts kPa->mmHg & mg/dL->mmol/L cleanly before Henderson-Hasselbalch
        ega_kpa = {
            "titolo_esame": "Arterial Blood Gas",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "ega",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.40", "unita": "", "range_rif": "7.35-7.45", "flag": "N"},
                {"parametro": "PaCO2", "valore": "5.3", "unita": "kPa", "range_rif": "4.7-6.0", "flag": "N"},
                {"parametro": "PaO2", "valore": "12.0", "unita": "kPa", "range_rif": "10.6-13.3", "flag": "N"},
                {"parametro": "HCO3-", "valore": "24.0", "unita": "mmol/L", "range_rif": "22-26", "flag": "N"},
                {"parametro": "Lactate", "valore": "18.0", "unita": "mg/dL", "range_rif": "4.5-19.8", "flag": "N"},
            ],
            "dati_grafico": {"ega_ph": 7.40, "ega_paco2": 5.3, "ega_pao2": 12.0, "ega_hco3": 24.0, "ega_lattati": 18.0},
        }
        # First verify visuals._extract_ega_values directly on raw unconverted dg + kPa/mg/dL table
        ph, paco2, pao2, hco3, _be, lac = _extract_ega_values(ega_kpa["dati_grafico"], ega_kpa["valori_tabella"])
        self.assertAlmostEqual(paco2, 39.8, delta=0.2)
        self.assertAlmostEqual(pao2, 90.0, delta=0.2)
        self.assertAlmostEqual(lac, 2.0, delta=0.1)

        # Now run _reconcile_ega_report and verify HCO3 stays normal (~24.0) and visuals does NOT double-convert!
        _reconcile_ega_report(ega_kpa)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_paco2"], 39.8, delta=0.2)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_hco3"], 24.0, delta=0.5)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_lattati"], 2.0, delta=0.1)
        _ph2, paco2_2, pao2_2, _hco3_2, _be2, lac_2 = _extract_ega_values(ega_kpa["dati_grafico"], ega_kpa["valori_tabella"])
        self.assertAlmostEqual(paco2_2, 39.8, delta=0.2)
        self.assertAlmostEqual(pao2_2, 90.0, delta=0.2)
        self.assertAlmostEqual(lac_2, 2.0, delta=0.1)

        # 2. VBG must NOT be modified by _reconcile_ega_report
        vbg = {
            "titolo_esame": "Venous Blood Gas (VBG)",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "none",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.35", "unita": "", "range_rif": "7.32-7.42", "flag": "N"},
                {"parametro": "PvCO2", "valore": "45", "unita": "mmHg", "range_rif": "41-51", "flag": "N"},
                {"parametro": "HCO3-", "valore": "24.0", "unita": "mmol/L", "range_rif": "22-26", "flag": "N"},
            ],
            "dati_grafico": {},
        }
        _reconcile_ega_report(vbg)
        self.assertEqual(vbg["dati_grafico"], {})

        # 3. get_report_ega_svg must refuse Imaging report even if tipo_grafico == "ega"
        fake_img_ega = {
            "titolo_esame": "RX Torace",
            "categoria": "Imaging",
            "tipo_grafico": "ega",
            "valori_tabella": [{"parametro": "Lattati", "valore": "2.4", "unita": "mmol/L"}],
            "dati_grafico": {"ega_lattati": 2.4},
        }
        self.assertIsNone(get_report_ega_svg(fake_img_ega, is_dark=False, lang="it"))

        # 4. render_ega_svg uses BLUE for low values (↓) and AMBER for high values (↑)
        svg_light = render_ega_svg({"ega_paco2": 30.0, "ega_lattati": 3.0}, is_dark=False, lang="en")
        self.assertIn("#1B5E9E", svg_light)  # blue low PaCO2
        self.assertIn("#9A5B00", svg_light)  # amber high lactate
        svg_dark = render_ega_svg({"ega_paco2": 30.0, "ega_lattati": 3.0}, is_dark=True, lang="en")
        self.assertIn("#82B4E8", svg_dark)
        self.assertIn("#FFD699", svg_dark)

    def test_open_access_media_multilingual_detection_and_guards(self):
        cases = [
            ({"titolo_esame": "Transthoracic Echocardiogram", "categoria": "Imaging"}, "ultrasound"),
            ({"titolo_esame": "IRM cérébrale", "categoria": "Imagerie"}, "mri"),
            ({"titolo_esame": "TDM thoracique", "categoria": "Imagerie"}, "ct"),
            ({"titolo_esame": "Échographie abdominale", "categoria": "Imagerie"}, "ultrasound"),
            ({"titolo_esame": "MRT Schädel", "categoria": "Bildgebung"}, "mri"),
            ({"titolo_esame": "Röntgen Thorax", "categoria": "Radiologie"}, "xray"),
            ({"titolo_esame": "Chest Radiograph", "categoria": "Radiology"}, "xray"),
            ({"titolo_esame": "12-lead Electrocardiogram", "categoria": "Cardiology"}, "ecg"),
            ({"titolo_esame": "Coronary Angiography", "categoria": "Imaging"}, "none"),
            ({"titolo_esame": "Colonoscopy", "categoria": "Imaging"}, "none"),
            ({"titolo_esame": "Mammografia bilaterale", "categoria": "Imaging"}, "none"),
            ({"titolo_esame": "Esame Istologico Cutaneo", "categoria": "Laboratorio"}, "microscopy"),
            (
                {
                    "titolo_esame": "Emocromo con formula",
                    "categoria": "Laboratorio",
                    "referto_descrittivo": "Assenza di schistociti allo striscio periferico.",
                },
                "none",
            ),
        ]
        for rep, expected in cases:
            self.assertEqual(_detect_report_modality(rep), expected, f"Failed for {rep}")

        # _build_plan_from_ai_media_hint must block xray/ct/mri/ultrasound/ecg on Laboratorio and all on Emogasanalisi
        plan, mod, _ = OpenAccessMediaProvider._build_plan_from_ai_media_hint(
            {
                "titolo_esame": "Esami ematochimici",
                "categoria": "Laboratorio",
                "media_modality": "xray",
                "media_query_en": "normal chest x-ray",
            },
            fallback_modality="none",
        )
        self.assertIsNone(plan)
        self.assertEqual(mod, "none")

        plan_ega, mod_ega, _ = OpenAccessMediaProvider._build_plan_from_ai_media_hint(
            {
                "titolo_esame": "Emogasanalisi Arteriosa",
                "categoria": "Emogasanalisi",
                "media_modality": "xray",
                "media_query_en": "chest x-ray",
            },
            fallback_modality="none",
        )
        self.assertIsNone(plan_ega)
        self.assertEqual(mod_ega, "none")

    def test_qbank_window_normalizes_before_patient_svg(self):
        # Legacy question with stale tipo_grafico="ecg" on a Laboratorio report must NOT show ECG leads on patient SVG
        win = ClinSymQBankWindow.__new__(ClinSymQBankWindow)
        legacy_q = {
            "question_language": "it",
            "paziente": {"eta": 40, "sesso": "M", "reparto": "Ambulatorio"},
            "parametri_vitali": {"pa_sistolica": 120, "pa_diastolica": 80, "fc": 72, "fr": 14, "spo2": 99, "tc": 36.6, "gcs": 15},
            "vignetta_clinica": {"presentazione_e_anamnesi": "Controllo.", "esame_obiettivo": "Nella norma."},
            "esami_effettuati": [
                {
                    "titolo_esame": "Esami ematochimici",
                    "categoria": "Laboratorio",
                    "tipo_grafico": "ecg",
                    "valori_tabella": [{"parametro": "Hb", "valore": "14.0", "unita": "g/dL", "range_rif": "13.5-17.5", "flag": "N"}],
                    "referto_descrittivo": "",
                }
            ],
        }
        payload = win._build_active_question_payload(legacy_q, is_dark=False, ui_lang="it")
        self.assertEqual(payload["esami_effettuati"][0]["tipo_grafico"], "none")
        import base64
        svg_uri = payload["_patient_svg_uri"]
        self.assertTrue(svg_uri.startswith("data:image/svg+xml;base64,"))
        svg_text = base64.b64decode(svg_uri.split(",", 1)[1]).decode("utf-8")
        # Stale ECG leads must not have been attached based on sanitized Laboratorio exam
        self.assertNotIn("ecg-trunk", svg_text.lower())

    def test_tutor_context_includes_more_than_four_exams_and_ega_dati_grafico(self):
        esami = [
            {"titolo_esame": f"Esame {i}", "valori_tabella": [{"parametro": f"P{i}", "valore": str(i), "unita": "u", "range_rif": "0-10", "flag": "N"}]}
            for i in range(1, 6)
        ]
        esami.append(
            {
                "titolo_esame": "Emogasanalisi Arteriosa",
                "valori_tabella": [{"parametro": "pH", "valore": "7.18", "unita": "", "range_rif": "7.35-7.45", "flag": "CRIT"}],
                "dati_grafico": {"ega_ph": 7.18, "ega_paco2": 22.0, "ega_hco3": 9.0, "ega_lattati": 2.4},
            }
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.chat.return_value = "Risposta tutor."
        answer_ssm_tutor_chat(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            question={"esami_effettuati": esami, "domanda": "Domanda?", "opzioni": [], "vignetta_clinica": {}},
            selected_letter=None,
            chat_history=[],
            user_message="Spiegami gli esami",
            lang="it",
            use_web_search=False,
        )
        all_msgs = "\n".join(str(m.get("content") or "") for m in fake_llm.chat.call_args.kwargs["messages"])
        self.assertIn("Esame 5", all_msgs)
        self.assertIn("PaCO2: 22.0 mmHg", all_msgs)
        self.assertIn("HCO3-: 9.0 mEq/L", all_msgs)
        self.assertIn("Lactate: 2.4 mmol/L", all_msgs)

    def test_i18n_flags_keep_arrows_and_css_pre_wrap(self):
        for lang in ("it", "en", "es", "fr", "de"):
            s = get_qbank_ui_strings(lang)
            self.assertIn("↑", s["flag_high"])
            self.assertIn("↓", s["flag_low"])
            self.assertIn("‼", s["flag_crit"])
            self.assertIn("+", s["flag_pos"])
            self.assertIn("cat_imaging", s)
            self.assertIn("report_lbl_imaging", s)
            self.assertIn("imaging_findings_lbl", s)
            self.assertIn("ega_extra_params_lbl", s)
        self.assertIn("white-space: pre-wrap;", QBANK_HEAD_CSS)

    def test_js_render_reports_behavior(self):
        if not shutil.which("node"):
            self.skipTest("node not installed")
        js_code = QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")
        hook = (
            "  window.__testHooks = { renderReports: renderReports, setStrings: function(s){ STRINGS = s; } };\n"
            "  window.ClinSymApp = {"
        )
        js_code = js_code.replace("  window.ClinSymApp = {", hook, 1)
        ui_it = json.dumps(get_qbank_ui_strings("it"), ensure_ascii=False)
        probe = f"""
global.window = {{}};
global.document = {{
  addEventListener: function(){{}},
  getElementById: function(){{ return null; }},
  querySelectorAll: function(){{ return []; }},
  documentElement: {{ setAttribute: function(){{}}, style: {{}} }}
}};
{js_code}
var H = window.__testHooks;
H.setStrings({ui_it});
var reports = [
  {{
    titolo_esame: "Esami ematochimici",
    unita_operativa: "Laboratorio Analisi",
    categoria: "Laboratorio",
    valori_tabella: [
      {{ parametro: "pH sierico", valore: "7.40", unita: "none", range_rif: "n/a", flag: "N" }},
      {{ parametro: "PCR", valore: "120", unita: "none", range_rif: "none", flag: "ÉLEVÉ" }},
      {{ parametro: "K+", valore: "2.9", unita: "none", range_rif: "null", flag: "BAJO" }}
    ],
    referto_descrittivo: "   "
  }},
  {{
    titolo_esame: "Emogasanalisi Arteriosa",
    unita_operativa: "Point-of-Care",
    categoria: "Emogasanalisi",
    _ega_svg_uri: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
    valori_tabella: [
      {{ parametro: "pH", valore: "7.28", unita: "", range_rif: "7.35-7.45", flag: "L" }},
      {{ parametro: "PaCO2", valore: "30", unita: "mmHg", range_rif: "35-45", flag: "L" }},
      {{ parametro: "Potassio (K+)", valore: "3.1", unita: "mEq/L", range_rif: "3.5-5.0", flag: "L" }}
    ],
    referto_descrittivo: "Acidosi metabolica compensata."
  }},
  {{
    titolo_esame: "ECG 12 derivazioni",
    unita_operativa: "Cardiologia",
    categoria: "ECG",
    valori_tabella: [
      {{ parametro: "FC", valore: "110", unita: "bpm", range_rif: "60-100", flag: "H" }},
      {{ parametro: "Ritmo", valore: "Sinusale", unita: "", range_rif: "Sinusale", flag: "N" }}
    ],
    referto_descrittivo: "Tachicardia sinusale."
  }},
  {{
    titolo_esame: "RX Torace",
    unita_operativa: "Radiologia",
    categoria: "Imaging",
    valori_tabella: [],
    dati_grafico: {{ imaging_segni_chiave: ["Addensamento basale dx", "addensamento basale dx", "Broncogramma aereo"] }},
    referto_descrittivo: "Tecnica: 2 proiezioni.\\nConclusioni: compatibile con focolaio."
  }},
  {{
    titolo_esame: "Vuoto",
    categoria: "Laboratorio",
    valori_tabella: [],
    referto_descrittivo: "   "
  }}
];
var html = H.renderReports(reports, false, ["Broncogramma aereo"], true);
console.log(html);
"""
        proc = subprocess.run(["node", "-"], input=probe, capture_output=True, text=True, timeout=10, check=True)
        html = proc.stdout
        # Empty report excluded from count -> 4 not 5
        self.assertIn("Accertamenti eseguiti (4)", html)
        # No ubiquitous green VALIDATO badge
        self.assertNotIn("VALIDATO", html)
        # Category classes & localized pills
        for cls in ("report-cat-lab", "report-cat-ega", "report-cat-ecg", "report-cat-imaging"):
            self.assertIn(cls, html)
        # Placeholder suppression & empty Unit/Reference columns omitted on Lab table
        self.assertNotIn(">none<", html.lower())
        self.assertNotIn(">n/a<", html.lower())
        # Multilingual ES/FR flags rendered properly (not downgraded to Normale)
        self.assertIn("↑ ALTO", html)
        self.assertIn("↓ BASSO", html)
        # EGA deduplicates core rows (PaCO2 absent from table below SVG) while keeping POC K+
        ega_part = html.split("report-cat-ega", 1)[1].split("report-cat-ecg", 1)[0]
        self.assertIn("Parametri aggiuntivi (Point-of-Care)", ega_part)
        self.assertIn("Potassio (K+)", ega_part)
        self.assertNotIn("<td>PaCO2</td>", ega_part)
        # ECG rendered as metric strip
        ecg_part = html.split("report-cat-ecg", 1)[1].split("report-cat-imaging", 1)[0]
        self.assertIn("metric-strip", ecg_part)
        self.assertIn("metric-chip", ecg_part)
        # Imaging key findings rendered as deduplicated clue-highlighted pills
        img_part = html.split("report-cat-imaging", 1)[1]
        self.assertIn("imaging-sign-pill", img_part)
        self.assertEqual(img_part.lower().count("addensamento basale dx"), 1)
        self.assertIn("Referto radiologico:", img_part)
        self.assertIn("key-clue", img_part)


if __name__ == "__main__":
    unittest.main()
