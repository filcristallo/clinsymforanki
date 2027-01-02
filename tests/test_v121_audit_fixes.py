"""Regression tests for all 13 v1.2.1 independent audit findings."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
import zlib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinsym_for_anki.core.card_extractor import ExtractedCard, extract_cloze_targets, strip_anki_html
from clinsym_for_anki.core.exam_reports import (
    inspect_exam_structure_issues,
    normalize_and_split_exam_reports,
    normalize_exam_reports,
)
from clinsym_for_anki.core.http_client import HttpResponse, _bounded_decompress
from clinsym_for_anki.core.i18n import get_qbank_ui_strings
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import (
    OpenAccessMediaProvider,
    _is_media_forbidden_for_report,
)
from clinsym_for_anki.core.patient_svg import render_patient_svg
from clinsym_for_anki.core.ssm_generator import (
    _reconcile_lab_row_flag,
    answer_ssm_tutor_chat_with_sources,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.core.visuals import compute_stability_label, get_report_ega_plotted_keys, get_report_ega_svg
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


def _load_js_hooks(*hook_names: str) -> str:
    js_code = QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")
    entries = ", ".join(f"{name}: {name}" for name in hook_names)
    hook = (
        f"  window.__testHooks = {{ {entries}, setStrings: function(s){{ STRINGS = s; }} }};\n"
        "  window.ClinSymApp = {"
    )
    js_code = js_code.replace("  window.ClinSymApp = {", hook, 1)
    ui_it = json.dumps(get_qbank_ui_strings("it"), ensure_ascii=False)
    return f"""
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
"""


def _card(cid: int = 1, topic: str = "Sarcoidosis", cloze: list[str] | None = None) -> ExtractedCard:
    return ExtractedCard(
        cid=cid,
        nid=cid,
        deck_name="Med",
        model_name="Cloze",
        tags=[],
        front_text="Card front",
        back_text="Card back",
        full_text="Card front\nCard back",
        topic_hint=topic,
        cloze_targets=cloze or [],
    )


def _minimal_valid_mcq(**overrides) -> dict:
    base = {
        "question_category": "diagnosis",
        "domanda": "Qual è la diagnosi più probabile?",
        "paziente": {
            "iniziali": "M.R.",
            "eta": "6 mesi",
            "sesso": "M",
            "peso_kg": 7.5,
            "altezza_cm": 67,
            "reparto": "Pronto Soccorso Pediatrico",
            "codice_triage": "Giallo",
            "motivo_ingresso": "Tosse secca e febbre lieve",
            "aspetto_generale": "Vigile, lievemente irritabile",
            "postura_decubito": "In braccio al genitore",
            "stato_coscienza": "Vigile",
            "colorito_cute": "Roseo",
        },
        "parametri_vitali": {},
        "presentazione_e_anamnesi": (
            "Lattante di 6 mesi giunge in ambulatorio per tosse secca persistente e febbricola da 48 ore."
        ),
        "esame_obiettivo": "Rumori respiratori fisiologici bilateralmente, addome trattabile.",
        "esami_effettuati": [],
        "key_clues": ["tosse secca persistente"],
        "opzioni": [
            {"letter": "A", "testo": "Bronchiolite virale acuta", "corretta": True, "spiegazione": "Compatibile con età e quadro clinico."},
            {"letter": "B", "testo": "Polmonite batterica lobare", "corretta": False, "spiegazione": "Mancano reperti focali."},
            {"letter": "C", "testo": "Asma bronchiale atopico", "corretta": False, "spiegazione": "Improbabile sotto l'anno di età."},
            {"letter": "D", "testo": "Fibrosi cistica avanzata", "corretta": False, "spiegazione": "Nessun dato di malassorbimento."},
            {"letter": "E", "testo": "Tubercolosi polmonare primaria", "corretta": False, "spiegazione": "Assenza di contatti noti."},
        ],
        "perla_clinica": "La bronchiolite è tipica del lattante.",
        "titolo_catalogo": "Tosse nel lattante",
        "specialita": "Pediatria",
        "difficolta": "Intermedio",
    }
    base.update(overrides)
    return base


class TestV121AuditFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Finding #1: Microscopy rows preserved, mixed serum chemistry split
    # ------------------------------------------------------------------
    def test_finding_01_microscopy_sediment_and_smear_preserved(self):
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
                {"parametro": "Piastrine", "valore": "Ridotte, assenza di aggregati", "unita": "", "range_rif": "", "flag": "L"},
                {"parametro": "Neutrofili", "valore": "Ipersegmentati", "unita": "", "range_rif": "", "flag": "H"},
            ],
            "referto_descrittivo": "Assenza di schistociti significativi.",
        }
        self.assertEqual(inspect_exam_structure_issues([sedimento, smear]), [])
        norm = normalize_exam_reports([sedimento, smear], lang="it")
        self.assertEqual(len(norm), 2)
        self.assertTrue(all(r["categoria"] == "Microscopia" for r in norm))
        self.assertEqual(len(norm[0]["valori_tabella"]), 4)
        self.assertEqual(len(norm[1]["valori_tabella"]), 3)

        # Genuinely mixed serum chemistry inside Microscopy must still be flagged & split
        mixed = {
            "titolo_esame": "Striscio di sangue periferico",
            "categoria": "Microscopia",
            "valori_tabella": [
                {"parametro": "Schistociti", "valore": "5%", "unita": "", "range_rif": "<1%", "flag": "H"},
                {"parametro": "Creatinina", "valore": "3.2", "unita": "mg/dL", "range_rif": "0.7-1.2", "flag": "H"},
                {"parametro": "PCR", "valore": "45", "unita": "mg/L", "range_rif": "<5", "flag": "H"},
            ],
        }
        issues = inspect_exam_structure_issues([mixed])
        self.assertTrue(issues)
        norm_mixed = normalize_exam_reports([mixed], lang="it")
        cats = {r["categoria"]: [row["parametro"] for row in r["valori_tabella"]] for r in norm_mixed}
        self.assertEqual(cats["Microscopia"], ["Schistociti"])
        self.assertEqual(set(cats["Laboratorio"]), {"Creatinina", "PCR"})

    # ------------------------------------------------------------------
    # Finding #2: EGA Unicode subscripts, multilingual lactate & plotted keys
    # ------------------------------------------------------------------
    def test_finding_02_ega_unicode_lactate_and_plotted_keys(self):
        # exam_reports.py auto-promotion without pH using Unicode subscripts
        uni_ega = {
            "titolo_esame": "Emogasanalisi arteriosa",
            "categoria": "Emogasanalisi",
            "tipo_grafico": "none",
            "valori_tabella": [
                {"parametro": "PaCO₂", "valore": "58", "unita": "mmHg", "range_rif": "35-45", "flag": "H"},
                {"parametro": "PaO₂", "valore": "54", "unita": "mmHg", "range_rif": "80-100", "flag": "L"},
            ],
        }
        norm_ega = normalize_exam_reports([uni_ega], lang="it")
        self.assertEqual(norm_ega[0]["tipo_grafico"], "ega")

        # Out-of-bounds lactate (42 mmol/L > 35 ceiling) excluded from plotted keys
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

        # Tutor chat does not duplicate Lattati / Lactate from dati_grafico when already in tabella
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.chat.return_value = "Risposta OK."
        q = _minimal_valid_mcq(
            source_mode="cards_only",
            esami_effettuati=[
                {
                    "titolo_esame": "EGA arterioso",
                    "categoria": "Emogasanalisi",
                    "valori_tabella": [{"parametro": "Lattati", "valore": "4.2", "unita": "mmol/L", "range_rif": "<2", "flag": "H"}],
                    "dati_grafico": {"ega_lattati": 4.2},
                }
            ],
        )
        answer_ssm_tutor_chat_with_sources(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Spiega i lattati",
            lang="it",
            use_web_search=False,
            source_mode="cards_only",
        )
        sent_user = fake_llm.chat.call_args.kwargs["messages"][1]["content"]
        self.assertNotIn("Lactate: 4.2", sent_user)

        if not shutil.which("node"):
            self.skipTest("node not installed")
        probe = _load_js_hooks("isCoreEgaRow", "getCoreEgaKey") + """
var out = {
  pH: H.isCoreEgaRow({parametro: "pH"}),
  PaCO2: H.isCoreEgaRow({parametro: "PaCO2"}),
  PaCO2u: H.isCoreEgaRow({parametro: "PaCO₂"}),
  PaO2u: H.isCoreEgaRow({parametro: "PaO₂"}),
  PF: H.isCoreEgaRow({parametro: "PaO₂/FiO₂"}),
  HCO3u: H.isCoreEgaRow({parametro: "HCO₃⁻"}),
  Lattati: H.isCoreEgaRow({parametro: "Lattati"}),
  Lactate: H.isCoreEgaRow({parametro: "Lactate"}),
  Lactato: H.isCoreEgaRow({parametro: "Lactato"}),
  Lactates: H.isCoreEgaRow({parametro: "Lactates"}),
  OobLacKept: !H.isCoreEgaRow({parametro: "Lattati"}, ["ph", "paco2", "pao2", "hco3", "be"])
};
console.log(JSON.stringify(out));
"""
        proc = subprocess.run(["node", "-"], input=probe, capture_output=True, text=True, timeout=10, check=True)
        res = json.loads(proc.stdout)
        self.assertTrue(res["pH"])
        self.assertTrue(res["PaCO2"])
        self.assertTrue(res["PaCO2u"])
        self.assertTrue(res["PaO2u"])
        self.assertFalse(res["PF"])
        self.assertTrue(res["HCO3u"])
        self.assertTrue(res["Lattati"])
        self.assertTrue(res["Lactate"])
        self.assertTrue(res["Lactato"])
        self.assertTrue(res["Lactates"])
        self.assertTrue(res["OobLacKept"])

    # ------------------------------------------------------------------
    # Finding #3: Media cache keys include expected_side & expected_territory
    # ------------------------------------------------------------------
    def test_finding_03_media_cache_keys_distinguish_side_and_territory(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            seen_keys: list[str] = []
            orig_load = prov._load_cached_pattern

            def _spy_load(ckey):
                seen_keys.append(ckey)
                return orig_load(ckey)

            with patch.object(prov, "_load_cached_pattern", side_effect=_spy_load), patch.object(
                prov, "_resolve_plan_multi", return_value=[]
            ):
                prov.fetch_all_for_report(
                    {
                        "titolo_esame": "RX Torace",
                        "categoria": "Imaging",
                        "media_modality": "xray",
                        "media_query_en": "pneumothorax chest xray",
                        "referto_descrittivo": "Right pneumothorax with lung collapse.",
                    },
                    lang="en",
                )
                prov.fetch_all_for_report(
                    {
                        "titolo_esame": "RX Torace",
                        "categoria": "Imaging",
                        "media_modality": "xray",
                        "media_query_en": "pneumothorax chest xray",
                        "referto_descrittivo": "Left pneumothorax with lung collapse.",
                    },
                    lang="en",
                )
                prov.fetch_all_for_report(
                    {
                        "titolo_esame": "ECG",
                        "categoria": "ECG",
                        "media_modality": "ecg",
                        "media_query_en": "stemi 12 lead ecg",
                        "referto_descrittivo": "ST elevation in inferior leads II, III, aVF.",
                    },
                    lang="en",
                )
                prov.fetch_all_for_report(
                    {
                        "titolo_esame": "ECG",
                        "categoria": "ECG",
                        "media_modality": "ecg",
                        "media_query_en": "stemi 12 lead ecg",
                        "referto_descrittivo": "ST elevation in anterior leads V1-V4.",
                    },
                    lang="en",
                )
                prov.fetch_for_physical_exam(
                    "Right facial droop", ai_query_en="facial droop clinical photo", lang="en"
                )
                prov.fetch_for_physical_exam(
                    "Left facial droop", ai_query_en="facial droop clinical photo", lang="en"
                )

            self.assertEqual(len(seen_keys), 6)
            self.assertNotEqual(seen_keys[0], seen_keys[1])
            self.assertNotEqual(seen_keys[2], seen_keys[3])
            self.assertNotEqual(seen_keys[4], seen_keys[5])

    # ------------------------------------------------------------------
    # Finding #4: Tutor never uses Web Search on cards_only / cards_rag
    # ------------------------------------------------------------------
    def test_finding_04_tutor_source_mode_gates_web_search(self):
        for sm in ("cards_only", "cards_rag"):
            fake_llm = MagicMock(spec=LLMClient)
            fake_llm.chat.return_value = "Offline tutor reply."
            fake_llm.chat_with_search.return_value = ("SHOULD NOT RUN", [])
            q = _minimal_valid_mcq(source_mode=sm)
            ans, urls = answer_ssm_tutor_chat_with_sources(
                llm=fake_llm,
                model="gemini::gemini-2.5-flash",
                question=q,
                selected_letter="A",
                chat_history=[],
                user_message="Explain",
                lang="it",
                use_web_search=True,
                source_mode=sm,
            )
            self.assertEqual(ans, "Offline tutor reply.")
            self.assertEqual(urls, [])
            fake_llm.chat_with_search.assert_not_called()
            fake_llm.chat.assert_called_once()

        # Verify qbank_window._TutorChatWorker checks question["source_mode"] before quiz_params["source_mode"]
        src = (ROOT / "clinsym_for_anki" / "ui" / "qbank_window.py").read_text(encoding="utf-8")
        self.assertIn("eff_source_mode = str(", src)
        self.assertIn('allow_web = bool(self.settings.get("gemini_web_search_enabled", True)) and eff_source_mode == "hybrid"', src)
        self.assertIn('guideline_profile=str(self.settings.get("guideline_profile", "auto"))', src)

    # ------------------------------------------------------------------
    # Finding #5: Pediatric age parsing & renderVitals defaults
    # ------------------------------------------------------------------
    def test_finding_05_pediatric_age_parsing_and_vitals_defaults(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _minimal_valid_mcq()
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card(topic="Bronchiolite")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertAlmostEqual(float(q["paziente"]["eta"]), 0.5, places=2)
        self.assertGreaterEqual(q["parametri_vitali"]["fc"], 100)
        self.assertGreaterEqual(q["parametri_vitali"]["fr"], 25)
        lbl, tone = compute_stability_label({}, lang="it", age_years=0.5)
        self.assertEqual(tone, "green", lbl)

        if not shutil.which("node"):
            self.skipTest("node not installed")
        probe = _load_js_hooks("parseAgeYears", "renderVitals") + """
var out = {
  months: H.parseAgeYears("6 mesi", 55),
  weeks: H.parseAgeYears("4 weeks", 55),
  days: H.parseAgeYears("10 giorni", 55),
  infantHtml: H.renderVitals({}, 0.5)
};
console.log(JSON.stringify(out));
"""
        proc = subprocess.run(["node", "-"], input=probe, capture_output=True, text=True, timeout=10, check=True)
        res = json.loads(proc.stdout)
        self.assertAlmostEqual(res["months"], 0.5, places=3)
        self.assertAlmostEqual(res["weeks"], 4 / 52, places=3)
        self.assertAlmostEqual(res["days"], 10 / 365, places=3)
        self.assertNotIn("CRITICO", res["infantHtml"])
        self.assertNotIn("ALTERATO", res["infantHtml"])

    # ------------------------------------------------------------------
    # Finding #6: Laboratorio blocks clinical_photo
    # ------------------------------------------------------------------
    def test_finding_06_laboratorio_blocks_clinical_photo(self):
        lab_rep = {
            "titolo_esame": "Esami ematochimici",
            "categoria": "Laboratorio",
            "media_modality": "clinical_photo",
            "valori_tabella": [{"parametro": "PCR", "valore": "35", "unita": "mg/L", "range_rif": "<5", "flag": "H"}],
        }
        self.assertTrue(_is_media_forbidden_for_report(lab_rep, "clinical_photo"))
        issues = inspect_exam_structure_issues([lab_rep])
        self.assertTrue(any("clinical_photo" in i for i in issues), issues)
        norm, meta = normalize_and_split_exam_reports([lab_rep], lang="it", raw_meta_list=[{}])
        self.assertEqual(norm[0]["media_modality"], "none")
        self.assertTrue(meta[0].get("force_no_media"))

    # ------------------------------------------------------------------
    # Finding #7: Multilingual flag normalized before numeric reconciliation
    # ------------------------------------------------------------------
    def test_finding_07_reconcile_lab_row_normalizes_multilingual_flag_first(self):
        r_alto = _reconcile_lab_row_flag({"parametro": "Sodio", "valore": "140", "range_rif": "135-145", "flag": "ALTO"})
        self.assertEqual(r_alto["flag"], "N")
        r_high = _reconcile_lab_row_flag({"parametro": "Potassio", "valore": "4.0", "range_rif": "3.5-5.0", "flag": "HIGH"})
        self.assertEqual(r_high["flag"], "N")
        r_basso = _reconcile_lab_row_flag({"parametro": "Glucosio", "valore": "90", "range_rif": "70-100", "flag": "BASSO"})
        self.assertEqual(r_basso["flag"], "N")

    # ------------------------------------------------------------------
    # Finding #8: Nested Anki Cloze deletions
    # ------------------------------------------------------------------
    def test_finding_08_nested_cloze_strip_and_extract(self):
        raw = "First-line for {{c1::Heart failure {{c2::with reduced EF}}}} is ACEi + BB."
        self.assertEqual(
            strip_anki_html(raw),
            "First-line for Heart failure with reduced EF is ACEi + BB.",
        )
        self.assertEqual(extract_cloze_targets({"Text": raw}, active_ord=0), ["Heart failure with reduced EF"])
        self.assertEqual(extract_cloze_targets({"Text": raw}, active_ord=1), ["with reduced EF"])
        self.assertEqual(
            extract_cloze_targets({"Text": raw}, active_ord=None),
            ["Heart failure with reduced EF", "with reduced EF"],
        )

    # ------------------------------------------------------------------
    # Finding #9: Cooldown enforcement & interruptible ThreadPoolExecutor
    # ------------------------------------------------------------------
    def test_finding_09_thumb_cooldown_and_interruptible_parallel_search(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            with prov._lock:
                prov._thumb_cooldown_until = time.time() + 60.0
            with patch.object(prov._session, "get") as m_get:
                self.assertIsNone(prov._download_image("https://upload.wikimedia.org/wikipedia/commons/test.png"))
                self.assertIsNone(
                    prov._download_image_bytes_for_vision("https://upload.wikimedia.org/wikipedia/commons/test.png")
                )
                m_get.assert_not_called()

            # _resolve_plan_multi exits promptly when stop_event is set during parallel search
            stop = threading.Event()

            def _slow_commons(*_a, **_kw):
                time.sleep(2.0)
                return []

            def _slow_openi(*_a, **_kw):
                time.sleep(0.05)
                stop.set()
                return []

            with patch.object(prov, "_search_wikipedia_images", return_value=[]), patch.object(
                prov, "_search_commons", side_effect=_slow_commons
            ), patch.object(prov, "_search_openi", side_effect=_slow_openi):
                t0 = time.monotonic()
                res = prov._resolve_plan_multi(
                    {
                        "modality": "xray",
                        "search_query_en": "pneumonia chest xray",
                        "wiki_hint": "",
                        "required_concepts": [["pneumonia"]],
                        "forbidden_terms": [],
                    },
                    stop_event=stop,
                )
                elapsed = time.monotonic() - t0
            self.assertEqual(res, [])
            self.assertLess(elapsed, 0.8)

    # ------------------------------------------------------------------
    # Finding #10: Transient error does not poison shared models cache
    # ------------------------------------------------------------------
    def test_finding_10_transient_status_error_does_not_poison_shared_cache(self):
        key = "AIzaSyFinding10TestKey123456789012"
        c1 = LLMClient(gemini_api_key=key)
        c1.invalidate_status_caches()
        with patch.object(c1._session, "get", side_effect=ConnectionError("transient blip")):
            st1 = c1.check_gemini_status(force_refresh=True)
        self.assertFalse(st1["online"])

        c2 = LLMClient(gemini_api_key=key)
        ok_payload = {
            "models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]
        }
        with patch.object(c2._session, "get", return_value=HttpResponse(200, json.dumps(ok_payload).encode("utf-8"))) as m_get:
            st2 = c2.check_gemini_status(force_refresh=False)
        self.assertTrue(st2["online"])
        m_get.assert_called_once()

    # ------------------------------------------------------------------
    # Finding #11: splitInlineStyleAtoms, resolveReportCat, VBG fallback rows
    # ------------------------------------------------------------------
    def test_finding_11_inline_styles_report_cat_and_vbg_fallback(self):
        vbg = {
            "titolo_esame": "Emogasanalisi venosa",
            "categoria": "Emogasanalisi",
            "valori_tabella": [],
            "dati_grafico": {"ega_ph": 7.31, "ega_paco2": 48, "ega_lattati": 3.4},
        }
        norm_vbg = normalize_exam_reports([vbg], lang="it")
        self.assertEqual(len(norm_vbg), 1)
        self.assertEqual(norm_vbg[0]["tipo_grafico"], "none")
        self.assertEqual(len(norm_vbg[0]["valori_tabella"]), 3)

        if not shutil.which("node"):
            self.skipTest("node not installed")
        probe = _load_js_hooks("splitInlineStyleAtoms", "resolveReportCat") + """
var atoms = H.splitInlineStyleAtoms([{type: "text", text: "GB 45 * 10^9/L e PLT 14.2 * 10^9/L con *corsivo*"}]);
var out = {
  styles: atoms.map(function(a){ return [a.text, a.style || ""]; }),
  cats: {
    rx: H.resolveReportCat({titolo_esame: "Radiografia del torace"}),
    eco: H.resolveReportCat({titolo_esame: "Ecografia addominale"}),
    ecoc: H.resolveReportCat({titolo_esame: "Ecocardiogramma transtoracico"}),
    spiro: H.resolveReportCat({titolo_esame: "Spirometria globale"}),
    biops: H.resolveReportCat({titolo_esame: "Biopsia renale"}),
    isto: H.resolveReportCat({titolo_esame: "Esame istologico"}),
    roent: H.resolveReportCat({titolo_esame: "Röntgenaufnahme Thorax"})
  }
};
console.log(JSON.stringify(out));
"""
        proc = subprocess.run(["node", "-"], input=probe, capture_output=True, text=True, timeout=10, check=True)
        res = json.loads(proc.stdout)
        em_chunks = [txt for txt, st in res["styles"] if st == "em"]
        self.assertEqual(em_chunks, ["corsivo"])
        self.assertEqual(res["cats"]["rx"], "imaging")
        self.assertEqual(res["cats"]["eco"], "imaging")
        self.assertEqual(res["cats"]["ecoc"], "imaging")
        self.assertEqual(res["cats"]["spiro"], "functional")
        self.assertEqual(res["cats"]["biops"], "microscopy")
        self.assertEqual(res["cats"]["isto"], "microscopy")
        self.assertEqual(res["cats"]["roent"], "imaging")

    # ------------------------------------------------------------------
    # Finding #12: Standalone clinical finding cloze terms not scrubbed
    # ------------------------------------------------------------------
    def test_finding_12_finding_cloze_not_treated_as_diagnosis_spoiler(self):
        c1 = _card(cid=1, topic="Sarcoidosis", cloze=["ipercalcemia"])
        payload = _minimal_valid_mcq(
            question_category="diagnosis",
            domanda="Qual è la diagnosi più probabile?",
            paziente={
                "iniziali": "L.B.",
                "eta": 38,
                "sesso": "F",
                "peso_kg": 64,
                "altezza_cm": 168,
                "reparto": "Ambulatorio di Pneumologia",
                "codice_triage": "Verde",
                "motivo_ingresso": "Tosse secca persistente",
                "aspetto_generale": "Vigile, collaborante",
                "postura_decubito": "Seduta",
                "stato_coscienza": "Vigile",
                "colorito_cute": "Roseo",
            },
            presentazione_e_anamnesi="Donna di 38 anni con tosse secca, eritema nodoso e ipercalcemia lieve agli esami.",
            opzioni=[
                {"testo": "Sarcoidosi", "corretta": True, "spiegazione": "Quadro tipico."},
                {"testo": "Tubercolosi", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Linfoma di Hodgkin", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Silicosi", "corretta": False, "spiegazione": "Nessuna esposizione."},
                {"testo": "Aspergillosi broncopolmonare", "corretta": False, "spiegazione": "Meno probabile."},
            ],
            key_clues=["eritema nodoso"],
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = payload
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[c1],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 1)
        self.assertIn("ipercalcemia", q["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

    # ------------------------------------------------------------------
    # Finding #13: patient_svg, http_client decompress, config.md, slide guard
    # ------------------------------------------------------------------
    def test_finding_13_minor_fixes(self):
        # Post-nominal renal ptosis does not render eyelid ptosis droop
        svg = render_patient_svg(
            {"eta": 42, "sesso": "F"},
            {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 76, "fr": 16, "spo2": 98, "tc": 36.6, "gcs": 15},
            {"presentazione_e_anamnesi": "Ptosi renale destra nota in anamnesi.", "esame_obiettivo": "Pupille isocoriche normoreagenti."},
            is_dark=False,
            lang="it",
        )
        self.assertNotIn("id=\"eye-ptosis", svg)
        self.assertNotIn("ptosis", svg.lower())

        # Boundary equality on fc/fr matches visuals.py (not critical at exact crit_high=130 / fr=26)
        svg_border = render_patient_svg(
            {"eta": 40, "sesso": "M"},
            {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 130, "fr": 26, "spo2": 96, "tc": 36.8, "gcs": 15},
            {"presentazione_e_anamnesi": "Controllo ambulatoriale.", "esame_obiettivo": "Normale."},
            is_dark=False,
            lang="it",
        )
        lbl, tone = compute_stability_label(
            {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 130, "fr": 26, "spo2": 96, "tc": 36.8, "gcs": 15},
            lang="it",
            age_years=40,
        )
        self.assertEqual(tone, "amber", lbl)
        self.assertNotIn("id=\"telemetry-leads\"", svg_border)

        # _bounded_decompress handles x-gzip and deflate (both zlib-wrapped and raw)
        payload = b"hello ClinSym compressed"
        import gzip
        self.assertEqual(_bounded_decompress(gzip.compress(payload), 1024, "x-gzip"), payload)
        self.assertEqual(_bounded_decompress(zlib.compress(payload), 1024, "deflate"), payload)
        co = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        raw_def = co.compress(payload) + co.flush()
        self.assertEqual(_bounded_decompress(raw_def, 1024, "deflate"), payload)

        # slide guard recognizes full English stems (histology / biopsy / microscopy)
        prov = OpenAccessMediaProvider()
        sc = prov.score_candidate(
            {
                "title": "Histology slide lung adenocarcinoma",
                "description": "Biopsy microscopy specimen",
                "meta_blob": "histology slide lung adenocarcinoma biopsy microscopy",
            },
            [["lung"]],
            [],
            "clinical_photo",
        )
        self.assertGreater(sc, 0)

        # config.md documents real keyboard shortcuts
        cfg_md = (ROOT / "clinsym_for_anki" / "config.md").read_text(encoding="utf-8")
        self.assertIn("`A`–`E`", cfg_md)
        self.assertIn("`K`", cfg_md)
        self.assertIn("`V`", cfg_md)

        # qbank_window preserves "auto" guideline profile and uses cluesActive
        tmpl = (ROOT / "clinsym_for_anki" / "ui" / "qbank_template.py").read_text(encoding="utf-8")
        self.assertIn("renderReports(q.esami_effettuati, revealed, q.key_clues, cluesActive)", tmpl)
        qb_win = (ROOT / "clinsym_for_anki" / "ui" / "qbank_window.py").read_text(encoding="utf-8")
        self.assertIn("def _settings_for_ai_worker(self)", qb_win)
        self.assertIn("_ega_plotted_keys", qb_win)


if __name__ == "__main__":
    unittest.main()
