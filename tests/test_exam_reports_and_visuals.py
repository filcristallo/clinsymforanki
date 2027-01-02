"""Tests for exam report normalization, EGA/vitals visuals, stability labels, and clinical patient SVG engine."""

from __future__ import annotations

import math
import re
import unittest
import xml.etree.ElementTree as ET

from clinsym_for_anki.core.exam_reports import (
    inspect_exam_structure_issues,
    normalize_and_split_exam_reports,
    normalize_exam_reports,
    normalize_flag,
)
from clinsym_for_anki.core.open_access_media import _is_media_forbidden_for_report
from clinsym_for_anki.core.patient_svg import (
    _detect_scene_mode,
    _detect_skin_phototype,
    _has_affirmative,
    render_patient_svg,
)
from clinsym_for_anki.core.ssm_generator import (
    SSM_QUESTION_RESPONSE_SCHEMA,
    _reconcile_ega_report,
    _reconcile_lab_row_flag,
)
from clinsym_for_anki.core.visuals import (
    _extract_ega_values,
    compute_stability_label,
    get_report_ega_plotted_keys,
    get_report_ega_svg,
    parse_age_years,
    render_ega_svg,
)


class TestExamReportsNormalization(unittest.TestCase):
    """Splitting hybrid exams, preserving microscopy, blocking lab clinical photos, and flag reconciliation."""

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
            {
                "titolo_esame": "Esame vuoto",
                "categoria": "Laboratorio",
                "valori_tabella": [],
                "referto_descrittivo": "   ",
                "tipo_grafico": "none",
                "media_modality": "none",
            },
        ]
        self.assertGreaterEqual(len(inspect_exam_structure_issues(hybrid)), 2)

        out = normalize_exam_reports(hybrid, lang="it")
        self.assertEqual([r["categoria"] for r in out], ["Laboratorio", "Imaging"])
        lab_rep, img_rep = out
        self.assertEqual([r["parametro"] for r in lab_rep["valori_tabella"]], ["PCR", "Globuli bianchi (WBC)"])
        self.assertEqual(lab_rep["valori_tabella"][0]["valore"], "142")
        self.assertEqual(lab_rep["media_modality"], "none")
        self.assertEqual(lab_rep["desired_views"], [])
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
                "media_modality": "xray",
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

    def test_microscopy_sediment_and_smear_preserved_and_mixed_serum_split(self):
        sedimento = {
            "titolo_esame": "Sedimento urinario",
            "categoria": "Microscopia",
            "valori_tabella": [
                {"parametro": "Eritrociti", "valore": ">50/campo", "unita": "", "range_rif": "<3", "flag": "H"},
                {"parametro": "Leucociti", "valore": "12/campo", "unita": "", "range_rif": "<5", "flag": "H"},
                {"parametro": "Proteinuria", "valore": "2+", "unita": "", "range_rif": "Assente", "flag": "POS"},
                {"parametro": "Cilindri eritrocitari", "valore": "Presenti", "unita": "", "range_rif": "Assenti", "flag": "POS"},
            ],
            "referto_descrittivo": "Eritrociti dismorfici compatibili con origine glomerulare.",
        }
        smear = {
            "titolo_esame": "Striscio di sangue periferico",
            "categoria": "Microscopia",
            "valori_tabella": [
                {"parametro": "Eritrociti", "valore": "Anisopoichilocitosi", "unita": "", "range_rif": "", "flag": "H"},
                {"parametro": "Piastrine", "valore": "Ridotte", "unita": "", "range_rif": "", "flag": "L"},
                {"parametro": "Neutrofili", "valore": "Ipersegmentati", "unita": "", "range_rif": "", "flag": "H"},
            ],
            "referto_descrittivo": "Assenza di schistociti.",
        }
        self.assertEqual(inspect_exam_structure_issues([sedimento, smear]), [])
        norm = normalize_exam_reports([sedimento, smear], lang="it")
        self.assertEqual(len(norm), 2)
        self.assertTrue(all(r["categoria"] == "Microscopia" for r in norm))

        mixed = {
            "titolo_esame": "Striscio di sangue periferico",
            "categoria": "Microscopia",
            "valori_tabella": [
                {"parametro": "Schistociti", "valore": "5%", "unita": "", "range_rif": "<1%", "flag": "H"},
                {"parametro": "Creatinina", "valore": "3.2", "unita": "mg/dL", "range_rif": "0.7-1.2", "flag": "H"},
                {"parametro": "PCR", "valore": "45", "unita": "mg/L", "range_rif": "<5", "flag": "H"},
            ],
        }
        self.assertTrue(inspect_exam_structure_issues([mixed]))
        cats = {r["categoria"]: [row["parametro"] for row in r["valori_tabella"]] for r in normalize_exam_reports([mixed], lang="it")}
        self.assertEqual(cats["Microscopia"], ["Schistociti"])
        self.assertEqual(set(cats["Laboratorio"]), {"Creatinina", "PCR"})

    def test_laboratorio_blocks_clinical_photo_and_reconciles_flags(self):
        lab_rep = {
            "titolo_esame": "Esami ematochimici",
            "categoria": "Laboratorio",
            "media_modality": "clinical_photo",
            "valori_tabella": [{"parametro": "PCR", "valore": "35", "unita": "mg/L", "range_rif": "<5", "flag": "H"}],
        }
        self.assertTrue(_is_media_forbidden_for_report(lab_rep, "clinical_photo"))
        self.assertTrue(any("clinical_photo" in i for i in inspect_exam_structure_issues([lab_rep])))
        norm, meta = normalize_and_split_exam_reports([lab_rep], lang="it", raw_meta_list=[{}])
        self.assertEqual(norm[0]["media_modality"], "none")
        self.assertTrue(meta[0].get("force_no_media"))

        # Flag reconciliation edge cases (thousands sep, inequalities, sex-stratified, titers, multilingual)
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "D-dimer", "valore": "1,250", "range_rif": "< 500", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "NT-proBNP", "valore": "3,400", "range_rif": "< 125", "flag": "CRIT"})["flag"], "CRIT")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "WBC", "valore": "18,500", "range_rif": "4000-11000", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "WBC", "valore": "18.500", "range_rif": "4000-11000", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Platelets", "valore": "650,000", "range_rif": "150000-400000", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "CRP", "valore": "> 5.0", "range_rif": "<= 5.0", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Hb", "valore": "12.8", "range_rif": "M: 13.5-17.5 / F: 12.0-16.0", "flag": "N"})["flag"], "N")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "ANA", "valore": "1:640", "range_rif": "< 40", "flag": "H"})["flag"], "H")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "ANA", "valore": "1:80", "range_rif": "< 1:160", "flag": "N"})["flag"], "N")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "BE", "valore": "-5.0", "range_rif": "-2 to +2", "flag": "N"})["flag"], "L")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Sodio", "valore": "140", "range_rif": "135-145", "flag": "ALTO"})["flag"], "N")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Potassio", "valore": "4.0", "range_rif": "3.5-5.0", "flag": "HIGH"})["flag"], "N")
        self.assertEqual(_reconcile_lab_row_flag({"parametro": "Glucosio", "valore": "90", "range_rif": "70-100", "flag": "BASSO"})["flag"], "N")

        for raw_f, exp_f in (
            ("BAJO", "L"), ("ÉLEVÉ", "H"), ("BAS", "L"), ("HOCH", "H"), ("NIEDRIG", "L"),
            ("CRÍTICO", "CRIT"), ("CRITIQUE", "CRIT"), ("KRITISCH", "CRIT"), ("POSITIF", "POS"), ("NÉGATIF", "NEG"),
        ):
            self.assertEqual(normalize_flag(raw_f), exp_f)


class TestEgaAndVitalsVisuals(unittest.TestCase):
    """EGA Henderson-Hasselbalch reconciliation, unit conversion, SVG plotting, and vitals stability."""

    def test_ega_unit_conversion_and_henderson_hasselbalch(self):
        # 1. kPa -> mmHg & mg/dL -> mmol/L without double conversion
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
        _ph, paco2, pao2, _hco3, _be, lac = _extract_ega_values(ega_kpa["dati_grafico"], ega_kpa["valori_tabella"])
        self.assertAlmostEqual(paco2, 39.8, delta=0.2)
        self.assertAlmostEqual(pao2, 90.0, delta=0.2)
        self.assertAlmostEqual(lac, 2.0, delta=0.1)

        _reconcile_ega_report(ega_kpa)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_paco2"], 39.8, delta=0.2)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_hco3"], 24.0, delta=0.5)
        self.assertAlmostEqual(ega_kpa["dati_grafico"]["ega_lattati"], 2.0, delta=0.1)
        _ph2, paco2_2, pao2_2, _hco3_2, _be2, lac_2 = _extract_ega_values(ega_kpa["dati_grafico"], ega_kpa["valori_tabella"])
        self.assertAlmostEqual(paco2_2, 39.8, delta=0.2)
        self.assertAlmostEqual(pao2_2, 90.0, delta=0.2)
        self.assertAlmostEqual(lac_2, 2.0, delta=0.1)

        # 2. Henderson-Hasselbalch inconsistent HCO3 reconciled
        ega_hh = {
            "titolo_esame": "Emogasanalisi Arteriosa",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "ega",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.22", "unita": "", "range_rif": "7.35-7.45", "flag": "L"},
                {"parametro": "PaCO2", "valore": "42", "unita": "mmHg", "range_rif": "35-45", "flag": "N"},
                {"parametro": "HCO3-", "valore": "26.0", "unita": "mEq/L", "range_rif": "22-26", "flag": "N"},
            ],
            "dati_grafico": {"ega_ph": 7.22, "ega_paco2": 42.0, "ega_hco3": 26.0},
        }
        _reconcile_ega_report(ega_hh)
        dg = ega_hh["dati_grafico"]
        ph_recalc = 6.1 + math.log10(dg["ega_hco3"] / (0.03 * dg["ega_paco2"]))
        self.assertLessEqual(abs(dg["ega_ph"] - ph_recalc), 0.03)
        hco3_row = next(r for r in ega_hh["valori_tabella"] if r["parametro"] == "HCO3-")
        self.assertEqual(hco3_row["flag"], "L")

    def test_ega_unicode_plotted_keys_and_non_arterial_exclusions(self):
        # Unicode subscripts auto-promote to ega; out-of-bounds lactate excluded from plotted keys
        uni_ega = {
            "titolo_esame": "Emogasanalisi arteriosa",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "none",
            "valori_tabella": [
                {"parametro": "PaCO₂", "valore": "58", "unita": "mmHg", "range_rif": "35-45", "flag": "H"},
                {"parametro": "PaO₂", "valore": "54", "unita": "mmHg", "range_rif": "80-100", "flag": "L"},
            ],
        }
        self.assertEqual(normalize_exam_reports([uni_ega], lang="it")[0]["tipo_grafico"], "ega")

        oob_ega = {
            "titolo_esame": "Emogasanalisi arteriosa",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "ega",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.18", "unita": "", "range_rif": "7.35-7.45", "flag": "L"},
                {"parametro": "Lattati", "valore": "42.0", "unita": "mmol/L", "range_rif": "<2.0", "flag": "CRIT"},
            ],
        }
        self.assertIsNotNone(get_report_ega_svg(oob_ega, lang="it"))
        plotted = get_report_ega_plotted_keys(oob_ega)
        self.assertIn("ph", plotted)
        self.assertNotIn("lac", plotted)

        # VBG & Imaging excluded; SpO2/Phosphorus/pH urinario/LAC never falsely plotted
        vbg = {
            "titolo_esame": "Venous Blood Gas (VBG)",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "none",
            "valori_tabella": [
                {"parametro": "pH", "valore": "7.35", "unita": "", "range_rif": "7.32-7.42", "flag": "N"},
                {"parametro": "PvCO2", "valore": "45", "unita": "mmHg", "range_rif": "41-51", "flag": "N"},
            ],
            "dati_grafico": {},
        }
        _reconcile_ega_report(vbg)
        self.assertEqual(vbg["dati_grafico"], {})
        self.assertIsNone(get_report_ega_svg({"titolo_esame": "RX Torace", "categoria": "Imaging", "tipo_grafico": "ega", "dati_grafico": {"ega_lattati": 2.4}}))
        for non_art in ("EGV", "GSV", "VBGA", "Emogasanalisi capillare", "Capillary blood gas (CBG)"):
            self.assertIsNone(get_report_ega_svg({"titolo_esame": non_art, "tipo_grafico": "ega", "dati_grafico": {"ega_ph": 7.35}}))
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

    def test_ega_base_excess_svg_colors_and_fill_opacity(self):
        # Standard Base Excess (Siggaard-Andersen) + SVG 1.1 fill-opacity + blue low / amber high colors
        self.assertIn("-17.3", render_ega_svg({"ega_ph": 7.18, "ega_hco3": 9.0}))
        self.assertIn("-0.8", render_ega_svg({"ega_ph": 7.15, "ega_paco2": 72.0, "ega_hco3": 27.2}))
        self.assertIn("+18.8", render_ega_svg({"ega_ph": 7.58, "ega_hco3": 42.0}))
        esami_props = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["esami_effettuati"]["items"]["properties"]["dati_grafico"]["properties"]
        self.assertIn("ega_be", esami_props)

        svg_light = render_ega_svg({"ega_paco2": 30.0, "ega_lattati": 3.0}, is_dark=False, lang="en")
        self.assertIn("#1B5E9E", svg_light)
        self.assertIn("#9A5B00", svg_light)
        svg_dark = render_ega_svg({"ega_paco2": 30.0, "ega_lattati": 3.0}, is_dark=True, lang="en")
        self.assertIn("#82B4E8", svg_dark)
        self.assertIn("#FFD699", svg_dark)

        ega_crit_eq = render_ega_svg({"ega_ph": 7.25, "ega_lattati": 4.0, "ega_hco3": 15.0, "ega_pao2": 60.0}, is_dark=True, lang="de")
        self.assertNotIn("rgba(", ega_crit_eq)
        self.assertIn('fill-opacity="0.28"', ega_crit_eq)
        self.assertIn("7.25 ↓‼", ega_crit_eq)
        self.assertIn("4.0 mmol/L ↑‼", ega_crit_eq)

    def test_stability_label_adult_and_pediatric_thresholds(self):
        self.assertIn("CRITICO", compute_stability_label({"pa_sistolica": "85 mmHg", "fc": "N/D", "spo2": "96%", "fr": "16", "gcs": "15"})[0])
        self.assertEqual(compute_stability_label({"tc": 34.0})[1], "red")
        self.assertEqual(compute_stability_label({"tc": 40.5})[1], "red")
        self.assertEqual(compute_stability_label({"fr": 7})[1], "red")
        self.assertEqual(compute_stability_label({"pa_diastolica": 122})[1], "red")
        self.assertEqual(compute_stability_label({"pa_sistolica": 88, "pa_diastolica": 55, "fc": 126, "fr": 28, "spo2": 99, "tc": 36.8, "gcs": 15}, age_years=2.0)[1], "green")
        self.assertEqual(compute_stability_label({}, lang="it", age_years=0.5)[1], "green")
        self.assertAlmostEqual(parse_age_years("18 mesi"), 1.5, places=3)
        self.assertLess(parse_age_years("20 giorni"), 0.1)

        # Boundary equality on fc=130 / fr=26 matches visuals.py (amber, not critical; no telemetry-leads)
        border_vit = {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 130, "fr": 26, "spo2": 96, "tc": 36.8, "gcs": 15}
        lbl, tone = compute_stability_label(border_vit, lang="it", age_years=40)
        self.assertEqual(tone, "amber", lbl)
        svg_border = render_patient_svg(
            {"eta": 40, "sesso": "M"},
            border_vit,
            {"presentazione_e_anamnesi": "Controllo ambulatoriale.", "esame_obiettivo": "Normale."},
            is_dark=False,
            lang="it",
        )
        self.assertNotIn('id="telemetry-leads"', svg_border)


class TestPatientSvgEngine(unittest.TestCase):
    """Patient SVG anatomy, laterality, oxygen/devices, negations, phototypes, and <defs> pruning."""

    NS = "{http://www.w3.org/2000/svg}"

    def _eye_info(self, svg_str: str, clip_id: str) -> tuple[float, bool]:
        rt = ET.fromstring(svg_str)
        g = next(el for el in rt.iter(f"{self.NS}g") if el.attrib.get("clip-path") == f"url(#{clip_id})")
        pupil = next(c for c in g.findall(f"{self.NS}circle") if c.attrib.get("fill") == "#101216")
        has_lid = any(r.attrib.get("opacity") == "0.96" for r in g.findall(f"{self.NS}rect"))
        return float(pupil.attrib["r"]), has_lid

    def test_laterality_horner_ptosis_dvt_facial_droop_and_renal_ptosis_guard(self):
        svg_hl = render_patient_svg(
            {"eta": 56, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 122, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Sindrome di Horner sinistra con ptosi palpebrale sinistra, miosi e anisocoria."},
        )
        r_r, lid_r = self._eye_info(svg_hl, "eyeClipL")
        r_l, lid_l = self._eye_info(svg_hl, "eyeClipR")
        self.assertAlmostEqual(r_l, 1.6, places=1)
        self.assertTrue(lid_l)
        self.assertAlmostEqual(r_r, 2.2, places=1)
        self.assertFalse(lid_r)

        svg_hr = render_patient_svg(
            {"eta": 56, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 122, "fc": 74, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Sindrome di Horner destra con ptosi palpebrale destra, miosi e anisocoria."},
        )
        r_r2, lid_r2 = self._eye_info(svg_hr, "eyeClipL")
        r_l2, lid_l2 = self._eye_info(svg_hr, "eyeClipR")
        self.assertAlmostEqual(r_r2, 1.6, places=1)
        self.assertAlmostEqual(r_l2, 2.2, places=1)
        self.assertTrue(lid_r2)
        self.assertFalse(lid_l2)

        # Renal ptosis must NOT draw eyelid ptosis
        svg_renal = render_patient_svg(
            {"eta": 42, "sesso": "F"},
            {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"presentazione_e_anamnesi": "Ptosi renale destra nota in anamnesi.", "esame_obiettivo": "Pupille isocoriche normoreagenti."},
            is_dark=False,
            lang="it",
        )
        _, lid_rr = self._eye_info(svg_renal, "eyeClipL")
        _, lid_rl = self._eye_info(svg_renal, "eyeClipR")
        self.assertFalse(lid_rr or lid_rl)

        # Facial droop mirrors right vs left
        svg_fd_r = render_patient_svg({"eta": 60, "sesso": "M", "postura_decubito": "Seduto"}, None, {"esame_obiettivo": "Paralisi facciale destra."})
        svg_fd_l = render_patient_svg({"eta": 60, "sesso": "M", "postura_decubito": "Seduto"}, None, {"esame_obiettivo": "Paralisi facciale sinistra."})
        self.assertIn("M 133.0 121.9 Q 140.0 118.5 147.0 117.0", svg_fd_r)
        self.assertIn("M 133.0 117.0 Q 140.0 118.5 147.0 121.9", svg_fd_l)

        # Seated DVT geometry & standing obese pants symmetry
        svg_chair_dvt = render_patient_svg(
            {"eta": 54, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
            {"pa_sistolica": 124, "pa_diastolica": 78, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Tumefazione del polpaccio destro, arto inferiore sinistro normale."},
        )
        root_cd = ET.fromstring(svg_chair_dvt)
        for sp in [el for el in root_cd.iter(f"{self.NS}path") if el.attrib.get("fill") == "url(#shinDepthGrad)"]:
            ys = [float(y) for _, y in re.findall(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)", sp.attrib["d"])]
            self.assertLessEqual(max(ys), 320.0)
            self.assertGreaterEqual(min(ys), 300.0)
        dvt_ell = next(el for el in root_cd.iter(f"{self.NS}ellipse") if el.attrib.get("fill") == "url(#dvtGlow)")
        self.assertLess(float(dvt_ell.attrib["cx"]), 140.0)

    def test_oxygen_tiers_negations_coexisting_signs_and_scene_modes(self):
        svg_iot = render_patient_svg(
            {"eta": 62, "sesso": "M", "reparto": "Terapia Intensiva", "postura_decubito": "Supino"},
            {"pa_sistolica": 95, "fc": 110, "fr": 16, "spo2": 95, "tc": 37.0, "gcs": 7, "ossigenoterapia_ingresso": "IOT ventilazione meccanica FiO2 60%"},
        )
        self.assertIn('data-role="intubated-ett"', svg_iot)

        for ra_phrase in ("O2: no", "FiO2 21", "Sin oxígeno", "Sans oxygène", "Ohne Sauerstoff"):
            svg_no_o2 = render_patient_svg(
                {"eta": 45, "sesso": "M", "reparto": "Ambulatorio", "postura_decubito": "Seduto"},
                {"pa_sistolica": 120, "fc": 72, "fr": 15, "spo2": 98, "tc": 36.6, "gcs": 15, "ossigenoterapia_ingresso": ra_phrase},
            )
            self.assertNotIn("#6AC4D1", svg_no_o2)

        svg_gcs15 = render_patient_svg(
            {"eta": 40, "sesso": "M", "stato_coscienza": "Vigile, Glasgow Coma Scale 15/15", "postura_decubito": "Seduto"},
            {"pa_sistolica": 120, "fc": 74, "fr": 16, "spo2": 99, "tc": 36.6, "gcs": 15},
        )
        self.assertIn("url(#irisGrad)", svg_gcs15)

        svg_jc = render_patient_svg(
            {"eta": 64, "sesso": "M", "colorito_cute": "Itterico con cianosi labiale", "postura_decubito": "Supino"},
            {"pa_sistolica": 118, "fc": 86, "fr": 18, "spo2": 88, "tc": 36.9, "gcs": 15},
        )
        self.assertIn("#F2E285", svg_jc)
        self.assertIn("#786A9C", svg_jc)

        # Negation logic
        self.assertFalse(_has_affirmative("Assenza di febbre (T 36.5°C) e ittero.", r"\bitter\w*\b"))
        self.assertFalse(_has_affirmative("Nessun segno di pallore, cianosi, ittero, diaforesi, rash cutaneo o edema declive.", r"\bedem\w*\b"))
        self.assertFalse(_has_affirmative("Cute rosea, né ittero né cianosi.", r"\bitter\w*|cianos\w*"))
        self.assertFalse(_has_affirmative("Edemi declivi (pretibiali) assenti.", r"\bedem\w*\b"))

        # Scene modes & phototype heuristics
        self.assertEqual(_detect_scene_mode("Non deambulante, allettato", "", "", 15.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("", "Ambulatorio", "Non necessita di carrozzina.", 15.0), "chair")
        for abbr in ("PS", "ED", "ER", "DEA", "Notfallambulanz"):
            self.assertEqual(_detect_scene_mode("", abbr, "", 15.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("In piedi", "", "", 6.0), "bed_supine")
        self.assertEqual(_detect_scene_mode("Posizione a tripode", "PS", "", 15.0), "chair")
        self.assertEqual(_detect_skin_phototype("Uomo nord-africano di 42 anni", 0), "olive_tan")
        self.assertNotEqual(_detect_skin_phototype("Tripanosomiasi africana in turista italiano", 0), "deep_brown")

    def test_devices_and_dynamic_defs_pruning(self):
        svg_dev = render_patient_svg(
            {"eta": 42, "sesso": "M", "reparto": "Sala Rossa", "postura_decubito": "Barella"},
            {"pa_sistolica": 100, "fc": 110, "fr": 20, "spo2": 94, "tc": 36.8, "gcs": 14},
            {"esame_obiettivo": "Collare cervicale posizionato, accesso venoso periferico, gozzo tiroideo, esoftalmo, ascite."},
        )
        ET.fromstring(svg_dev)
        self.assertIn('data-role="cervical-collar"', svg_dev)
        self.assertIn('data-role="iv-line"', svg_dev)
        self.assertIn('data-role="spo2-sensor"', svg_dev)

        svg_stand = render_patient_svg({"eta": 35, "sesso": "M", "postura_decubito": "In piedi"})
        rt_st = ET.fromstring(svg_stand)
        for unused_id in ("mattressGrad", "pillowGrad", "sheetGrad", "chairGrad", "cuffGrad", "dvtGlow"):
            self.assertNotIn(f'id="{unused_id}"', svg_stand)
        defs_ids = {el.attrib["id"] for el in rt_st.findall(f".//{self.NS}defs/*") if "id" in el.attrib}
        used_ids = set(re.findall(r"url\(#([^)]+)\)", svg_stand))
        self.assertTrue(used_ids.issubset(defs_ids))

    def test_all_six_scenes_o2_wires_hair_chair_and_german_ega_unicode(self):
        # All 6 scenes + pediatric + negative-sign guards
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
            self.assertEqual(_detect_scene_mode(paz["postura_decubito"], paz["reparto"], "", 15.0), expected_scene)
            svg = render_patient_svg(
                paz,
                {"pa_sistolica": 122, "pa_diastolica": 76, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15, "ossigenoterapia_ingresso": "No"},
                {"esame_obiettivo": "Non si apprezzano edemi declivi, turgore giugulare. Cianosi assente. Ittero non apprezzabile."},
                is_dark=True,
                lang="it",
            )
            root = ET.fromstring(svg)
            self.assertEqual(root.attrib.get("viewBox"), "0 0 280 436")
            self.assertNotIn("#535D94", svg)
            self.assertNotIn("#6AC4D1", svg)
            self.assertNotIn("#F2E285", svg)

        # Stable ER patient with ECG exam shows electrodes + off-canvas wire; without ECG shows none
        svg_er_no_ecg = render_patient_svg(
            {"eta": 58, "sesso": "M", "reparto": "Pronto Soccorso", "postura_decubito": "Semiseduto"},
            {"pa_sistolica": 115, "pa_diastolica": 70, "fc": 98, "fr": 22, "spo2": 93, "tc": 37.8, "gcs": 15, "ossigenoterapia_ingresso": "Aria ambiente"},
            {"esame_obiettivo": "Petecchie puntiformi agli arti inferiori. Assenza di edemi declivi."},
            esami_effettuati=[{"titolo_esame": "Emocromo completo", "categoria": "Laboratorio"}],
            is_dark=True,
        )
        self.assertNotIn("#D65A5A", svg_er_no_ecg)
        self.assertNotIn('data-role="wire-exit"', svg_er_no_ecg)

        svg_er_ecg = render_patient_svg(
            {"eta": 58, "sesso": "M", "reparto": "Pronto Soccorso", "postura_decubito": "Semiseduto"},
            {"pa_sistolica": 122, "pa_diastolica": 76, "fc": 84, "fr": 16, "spo2": 97, "tc": 36.6, "gcs": 15},
            {"esame_obiettivo": "Obiettivita nella norma."},
            esami_effettuati=[{"titolo_esame": "ECG a 12 derivazioni", "categoria": "Cardiologia"}],
            is_dark=True,
        )
        self.assertIn("#D65A5A", svg_er_ecg)
        self.assertIn('data-role="wire-exit"', svg_er_ecg)

        # All 4 O2 tiers route continuous off-canvas supply tubing
        for o2_text in ("Occhialini nasali 2 L/min", "Maschera Venturi 40%", "Maschera con reservoir non-rebreather 15 L/min", "Ventilazione non invasiva CPAP"):
            svg_o2 = render_patient_svg(
                {"eta": 64, "sesso": "M", "reparto": "Sala Rossa", "postura_decubito": "Semiseduto"},
                {"pa_sistolica": 92, "pa_diastolica": 58, "fc": 118, "fr": 28, "spo2": 89, "tc": 37.2, "gcs": 14, "ossigenoterapia_ingresso": o2_text},
                {"esame_obiettivo": "Dispnea severa."},
                is_dark=True,
            )
            root_o2 = ET.fromstring(svg_o2)
            exits = [el for el in root_o2.iter() if el.attrib.get("data-role") == "wire-exit"]
            self.assertGreaterEqual(len(exits), 3)

        # Adult female long hair & African phototype jaundice without glasses obstruction
        svg_fem = render_patient_svg(
            {"iniziali": "Sig.ra L.B.", "eta": 26, "sesso": "F", "reparto": "Ambulatorio", "postura_decubito": "Seduta"},
            {"pa_sistolica": 116, "pa_diastolica": 72, "fc": 74, "fr": 15, "spo2": 99, "tc": 36.6, "gcs": 15},
            is_dark=True,
        )
        self.assertIn("url(#hairBackGrad)", svg_fem)
        svg_afr = render_patient_svg(
            {"iniziali": "Sig. K.O.", "eta": 38, "sesso": "M", "reparto": "Medicina Interna", "postura_decubito": "Supino", "aspetto_generale": "Paziente africano itterico"},
            {"pa_sistolica": 120, "fc": 80, "spo2": 98, "fr": 16, "tc": 36.7, "gcs": 15},
        )
        self.assertIn("#8F6A3B", svg_afr)
        self.assertIn("#F2E285", svg_afr)
        self.assertNotIn('fill="#E2F4FF"', svg_afr)

        # EGA Unicode minus, German labels, inline kPa, and LDH exclusion
        ega_uni = get_report_ega_svg(
            {
                "titolo_esame": "Arterielle Blutgasanalyse",
                "tipo_grafico": "ega",
                "valori_tabella": [
                    {"parametro": "pH", "valore": "7.31", "unita": ""},
                    {"parametro": "PaO2", "valore": "12.0 kPa", "unita": ""},
                    {"parametro": "Basenüberschuss", "valore": "\u22126.4", "unita": "mEq/L"},
                    {"parametro": "Lactatdehydrogenase", "valore": "510", "unita": "U/L"},
                    {"parametro": "Laktat", "valore": "5.1", "unita": "mmol/L"},
                ],
            },
            is_dark=False,
            lang="de",
        )
        self.assertIsNotNone(ega_uni)
        assert ega_uni is not None
        self.assertIn("90.0", ega_uni)
        self.assertIn("-6.4", ega_uni)
        self.assertIn("5.1", ega_uni)
        self.assertNotIn("510.0", ega_uni)


if __name__ == "__main__":
    unittest.main()
