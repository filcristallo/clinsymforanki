"""Regression tests for critical question-quality audit findings (C1–C7)."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.http_client import HttpResponse
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core import open_access_media
from clinsym_for_anki.core.open_access_media import (
    OpenAccessMediaProvider,
    _deterministic_eo_plan,
    _sanitize_spoiler_caption,
)
from clinsym_for_anki.core import ssm_generator
from clinsym_for_anki.core.ssm_generator import (
    SSM_QUESTION_RESPONSE_SCHEMA,
    _detect_pre_answer_spoilers,
    _remap_option_letter_refs,
    _sanitize_spoiler,
    _split_inline_rationale,
    finalize_ssm_options,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


def _sample_card(topic: str = "Embolia polmonare", front: str = "PE: diagnosi e gestione?", back: str = "Angio-TC polmonare") -> ExtractedCard:
    return ExtractedCard(
        cid=1001,
        nid=2001,
        deck_name="Medicina Interna",
        model_name="Basic",
        tags=["Pneumologia::PE"],
        front_text=front,
        back_text=back,
        full_text=f"Fronte: {front}\nRetro: {back}",
        topic_hint=topic,
    )


def _make_payload(
    *,
    question_category: str = "diagnosis",
    domanda: str = "Qual è la diagnosi più probabile?",
    options: list[dict] | None = None,
    vignetta: str = "Uomo di 58 anni giunge in PS per dispnea improvvisa e dolore toracico pleuritico dopo un lungo volo aereo.",
    eo: str = "Tachipnea, polpaccio destro caldo e tumefatto, auscultazione polmonare normotrasmessa.",
    esami: list[dict] | None = None,
    reparto: str = "Pronto Soccorso",
    specialita: str = "Pneumologia",
    ritmo_polso: str = "Regolare",
    o2: str = "aria ambiente",
    attending_tip: str = "Valuta i fattori di rischio tromboembolici e i segni agli arti inferiori.",
    key_clues: list[str] | None = None,
    sintesi: str = "Confermare con imaging mirato e avviare terapia anticoagulante.",
    perla: str = "La dispnea acuta con Rx torace negativo orienta verso patologia vascolare polmonare.",
) -> dict:
    return {
        "question_category": question_category,
        "domanda": domanda,
        "opzioni": options
        if options is not None
        else [
            {"testo": "Embolia polmonare acuta submassiva", "corretta": True, "spiegazione": "Compatibile con dispnea acuta e TVP."},
            {"testo": "Polmonite lobare batterica", "corretta": False, "spiegazione": "Assenti febbre e addensamento."},
            {"testo": "Pneumotorace spontaneo primario", "corretta": False, "spiegazione": "Murmure vescicolare conservato."},
            {"testo": "Pericardite acuta virale", "corretta": False, "spiegazione": "Dolore non posizionale."},
            {"testo": "Infarto miocardico anteriore", "corretta": False, "spiegazione": "ECG non tipico."},
        ],
        "titolo_catalogo": "Dispnea improvvisa dopo volo intercontinentale",
        "specialita": specialita,
        "paziente": {
            "iniziali": "Sig. L. B.",
            "eta": 58,
            "sesso": "M",
            "peso_kg": 82,
            "altezza_cm": 176,
            "reparto": reparto,
            "codice_triage": "Arancione",
            "motivo_ingresso": "Dispnea acuta e dolore pleuritico",
            "aspetto_generale": "Paziente tachipnoico e lievemente ansioso.",
            "postura_decubito": "Semiseduto",
            "stato_coscienza": "Vigile e orientato",
            "colorito_cute": "Roseo",
        },
        "parametri_vitali": {
            "pa_sistolica": 114,
            "pa_diastolica": 72,
            "fc": 116,
            "ritmo_polso": ritmo_polso,
            "fr": 26,
            "spo2": 91,
            "ossigenoterapia_ingresso": o2,
            "tc": 36.9,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": vignetta,
        "esame_obiettivo": eo,
        "physical_exam_media_query_en": "",
        "key_clues": key_clues if key_clues is not None else ["dispnea improvvisa", "polpaccio destro caldo e tumefatto"],
        "attending_tip": attending_tip,
        "esami_effettuati": esami if esami is not None else [],
        "sintesi_diagnostico_terapeutica": sintesi,
        "perla_clinica": perla,
        "collegamento_flashcard": "Richiama il percorso diagnostico clinico.",
        "spiegazione_fonti_integrata": "",
    }


class TestQuestionQualityCriticalFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # C1: Schema order, minItems/maxItems=5, category rules, corrective retry
    # ------------------------------------------------------------------
    def test_c1_schema_order_constraints_and_corrective_retry_on_spoiler(self):
        prop_keys = list(SSM_QUESTION_RESPONSE_SCHEMA["properties"].keys())
        req_keys = list(SSM_QUESTION_RESPONSE_SCHEMA["required"])
        for key_list in (prop_keys, req_keys):
            self.assertLess(key_list.index("question_category"), key_list.index("presentazione_e_anamnesi"))
            self.assertLess(key_list.index("domanda"), key_list.index("presentazione_e_anamnesi"))
            self.assertLess(key_list.index("opzioni"), key_list.index("presentazione_e_anamnesi"))
            self.assertLess(key_list.index("opzioni"), key_list.index("esami_effettuati"))

        opt_schema = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["opzioni"]
        self.assertEqual(opt_schema.get("minItems"), 5)
        self.assertEqual(opt_schema.get("maxItems"), 5)

        # Attempt 1 leaks the diagnosis inside vignette & lab table; Attempt 2 is clean
        leaky_payload = _make_payload(
            vignetta="Uomo di 58 anni giunge in PS con sospetta embolia polmonare dopo un lungo volo aereo.",
            esami=[
                {
                    "titolo_esame": "Esami ematici",
                    "unita_operativa": "Laboratorio Analisi",
                    "categoria": "Laboratorio",
                    "valori_tabella": [
                        {"parametro": "Conferma embolia polmonare", "valore": "Positiva", "unita": "", "range_rif": "Neg", "flag": "POS"}
                    ],
                    "referto_descrittivo": "Quadro compatibile.",
                }
            ],
        )
        clean_payload = _make_payload()

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [leaky_payload, clean_payload]

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card()],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 2, "C1: leaky draft must trigger 1 corrective retry")
        first_kw = fake_llm.chat_json.call_args_list[0].kwargs
        retry_kw = fake_llm.chat_json.call_args_list[1].kwargs
        self.assertEqual(first_kw["temperature"], 0.65)
        self.assertEqual(retry_kw["temperature"], 0.35)
        sys_p = next(m["content"] for m in first_kw["messages"] if m["role"] == "system")
        self.assertIn("`workup`: NEVER include the target diagnostic test", sys_p)
        self.assertIn("NEVER refer to options by letter", sys_p)
        retry_user_last = retry_kw["messages"][-1]["content"]
        self.assertIn("presentazione_e_anamnesi", retry_user_last)
        self.assertIn("valori_tabella", retry_user_last)
        # Final accepted case is clean without destructive placeholders
        self.assertNotIn("quadro clinico in studio", q["vignetta_clinica"]["presentazione_e_anamnesi"])
        self.assertNotIn("embolia polmonare", q["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

        # Workup spoiler detector flags when target exam is already inside esami_effettuati
        workup_leaky = _make_payload(
            question_category="workup",
            domanda="Qual è l'esame diagnostico di scelta?",
            options=[
                {"testo": "Angio-TC polmonare con mezzo di contrasto", "corretta": True, "spiegazione": "Gold standard."},
                {"testo": "Scintigrafia ossea", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "Spirometria globale", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "Broncoscopia", "corretta": False, "spiegazione": "Non indicata."},
                {"testo": "Ecografia addome", "corretta": False, "spiegazione": "Non indicata."},
            ],
            esami=[
                {
                    "titolo_esame": "Angio-TC torace urgente",
                    "unita_operativa": "Radiologia",
                    "categoria": "Imaging",
                    "valori_tabella": [],
                    "referto_descrittivo": "Eseguita Angio-TC torace.",
                }
            ],
        )
        hits = _detect_pre_answer_spoilers(workup_leaky, "Angio-TC polmonare con mezzo di contrasto", "workup")
        self.assertIn("esami_effettuati[0].titolo_esame", hits)

    # ------------------------------------------------------------------
    # C2: _sanitize_spoiler edge cases + ALL 7 previously missed pre-answer fields
    # ------------------------------------------------------------------
    def test_c2_sanitize_spoiler_variants_and_all_pre_answer_fields(self):
        # 1. Subtypes / modifiers
        s1 = _sanitize_spoiler("Il paziente presenta embolia polmonare.", "Embolia polmonare acuta submassiva", lang="it", question_category="diagnosis")
        self.assertNotIn("embolia polmonare", s1.lower())

        # 2. 2-letter uppercase acronyms redacted case-sensitively without breaking lowercase Italian words
        s2 = _sanitize_spoiler("All'ECG si osserva FA ad alta risposta; il paziente fa uso di FANS.", "Fibrillazione atriale (FA)", lang="it", question_category="diagnosis")
        self.assertNotRegex(s2, r"\bFA\b")
        self.assertIn("il paziente fa uso di FANS", s2)

        # 3. Long parenthetical synonyms
        s3 = _sanitize_spoiler("Si rileva deficit di cianocobalamina.", "Deficit di vitamina B12 (cianocobalamina)", lang="it", question_category="diagnosis")
        self.assertNotIn("cianocobalamina", s3.lower())

        # 4. Leading action prefixes + dosages
        s4 = _sanitize_spoiler("In PS è stato somministrato amiodarone.", "Somministrazione di amiodarone 300 mg EV", lang="it", question_category="therapy")
        self.assertNotIn("amiodarone", s4.lower())
        self.assertIn("terapia mirata", s4.lower())

        # 5. Workup compound modality rephrasing
        s5 = _sanitize_spoiler("Eseguita Angio-TC torace urgente.", "Angio-TC polmonare con mezzo di contrasto", lang="it", question_category="workup")
        self.assertNotIn("angio-tc", s5.lower())
        self.assertIn("accertamento mirato", s5.lower())

        # 6. Closing-paren boundary bug (no doubled placeholder)
        s6 = _sanitize_spoiler("Sospetta Chetoacidosi diabetica (DKA) in corso.", "Chetoacidosi diabetica (DKA)", lang="it", question_category="diagnosis")
        self.assertNotIn("DKA", s6)
        self.assertNotIn("(quadro clinico in studio)", s6)
        self.assertEqual(s6.lower().count("quadro clinico in studio"), 1)

        # 7. Boolean precedence bug: question_category="mixed" uses diagnosis/condition placeholder, NOT workup
        s7 = _sanitize_spoiler("Paziente con sarcoidosi polmonare.", "Sarcoidosi polmonare", lang="it", question_category="mixed")
        self.assertNotIn("accertamento mirato", s7.lower())
        self.assertIn("quadro clinico in studio", s7.lower())

        # 8. All 7 previously unsanitized pre-answer fields are scrubbed in generate_ssm_question_from_cards
        dirty_payload = _make_payload(
            question_category="diagnosis",
            domanda="Nel paziente con fibrillazione atriale, qual è la diagnosi?",
            specialita="Centro Fibrillazione Atriale",
            reparto="Ambulatorio Fibrillazione Atriale",
            ritmo_polso="Fibrillazione atriale",
            o2="CPAP per fibrillazione atriale",
            options=[
                {"testo": "Fibrillazione atriale (FA)", "corretta": True, "spiegazione": "Assenza onde P."},
                {"testo": "Flutter atriale tipico", "corretta": False, "spiegazione": "Onde a dente di sega."},
                {"testo": "Tachicardia sinusale", "corretta": False, "spiegazione": "Onde P presenti."},
                {"testo": "Tachicardia sopraventricolare", "corretta": False, "spiegazione": "Ritmo regolare."},
                {"testo": "Blocco atrioventricolare", "corretta": False, "spiegazione": "Dissociazione AV."},
            ],
            esami=[
                {
                    "titolo_esame": "ECG 12 derivazioni",
                    "unita_operativa": "U.O. Fibrillazione Atriale",
                    "categoria": "ECG",
                    "valori_tabella": [
                        {"parametro": "Ritmo FA", "valore": "Fibrillazione atriale", "unita": "", "range_rif": "Sinusale", "flag": "POS"}
                    ],
                    "referto_descrittivo": "Ritmo irregolarmente irregolare.",
                }
            ],
        )
        dirty_payload["paziente"]["postura_decubito"] = "Semiseduto con FA"
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = dirty_payload

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card(topic="Fibrillazione atriale")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertNotIn("fibrillazione atriale", q["domanda"].lower())
        self.assertNotIn("fibrillazione atriale", q["specialita"].lower())
        self.assertEqual(q["specialita"], "Medicina Clinica")
        self.assertNotIn("fibrillazione atriale", q["paziente"]["reparto"].lower())
        self.assertEqual(q["paziente"]["reparto"], "Area Clinica")
        self.assertNotRegex(q["paziente"]["postura_decubito"], r"\bFA\b")
        self.assertNotIn("fibrillazione atriale", q["parametri_vitali"]["ritmo_polso"].lower())
        self.assertNotIn("fibrillazione atriale", q["parametri_vitali"]["ossigenoterapia_ingresso"].lower())
        rep0 = q["esami_effettuati"][0]
        self.assertNotIn("fibrillazione atriale", rep0["unita_operativa"].lower())
        self.assertNotRegex(rep0["valori_tabella"][0]["parametro"], r"\bFA\b")
        self.assertNotIn("fibrillazione atriale", rep0["valori_tabella"][0]["valore"].lower())

    # ------------------------------------------------------------------
    # C3: UI hides source_page_url before reveal & media receives both answer + topic
    # ------------------------------------------------------------------
    def test_c3_ui_source_link_gated_on_reveal_and_multi_term_caption_sanitization(self):
        html_doc = QBANK_SCRIPT_JS
        # Both renderReports and eoMediaHtml must gate source_page_url behind `revealed &&`
        gated_matches = re.findall(r"var\s+srcUrl\s*=\s*\(revealed\s*&&\s*/\^https:", html_doc)
        ungated_matches = re.findall(r"var\s+srcUrl\s*=\s*/\^https:", html_doc)
        self.assertEqual(len(gated_matches), 2, "C3: expected both renderReports and eoMediaHtml to gate srcUrl on revealed")
        self.assertEqual(len(ungated_matches), 0, "C3: found ungated source_page_url rendered before reveal")

        # Multi-term caption sanitization scrubs BOTH answer and underlying diagnosis topic
        cap = _sanitize_spoiler_caption(
            "ECG showing Inferior STEMI treated with Aspirin",
            diagnosis="Aspirin 300 mg || Inferior STEMI (MI)",
            lang="en",
        )
        self.assertNotIn("Inferior STEMI", cap)
        self.assertNotIn("Aspirin", cap)

        # generate_ssm_question_from_cards forwards BOTH true_answer and topic_query to media provider
        payload = _make_payload(
            question_category="therapy",
            domanda="Qual è la terapia di prima linea?",
            options=[
                {"testo": "Eparina a basso peso molecolare", "corretta": True, "spiegazione": "Anticoagulazione immediata."},
                {"testo": "Amoxicillina", "corretta": False, "spiegazione": "Errata."},
                {"testo": "Salbutamolo", "corretta": False, "spiegazione": "Errata."},
                {"testo": "Atropina", "corretta": False, "spiegazione": "Errata."},
                {"testo": "Omeprazolo", "corretta": False, "spiegazione": "Errata."},
            ],
            esami=[
                {
                    "titolo_esame": "ECG 12 derivazioni",
                    "unita_operativa": "Cardiologia",
                    "categoria": "ECG",
                    "valori_tabella": [],
                    "referto_descrittivo": "Tachicardia sinusale.",
                    "media_modality": "ecg",
                    "media_query_en": "sinus tachycardia 12 lead ecg",
                }
            ],
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = payload
        media_mock = MagicMock()
        media_mock.fetch_all_for_report.return_value = []
        media_mock.fetch_for_physical_exam.return_value = []

        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card(topic="Embolia polmonare")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="therapy",
            question_language="it",
            media_provider=media_mock,
            use_open_media=True,
        )
        passed_secret = media_mock.fetch_all_for_report.call_args.kwargs["secret_diagnosis"]
        self.assertIn("Eparina a basso peso molecolare", passed_secret)
        self.assertIn("Embolia polmonare", passed_secret)

    # ------------------------------------------------------------------
    # C4: Option-letter references remapped after shuffle, medical terms preserved
    # ------------------------------------------------------------------
    def test_c4_post_shuffle_option_letter_remapping_preserves_medical_terms(self):
        lmap = {"A": "D", "B": "A", "C": "E", "D": "B", "E": "C"}
        txt = (
            "Opzione A è corretta, a differenza delle opzioni B e C e della risposta (D). "
            "Vitamina B, Epatite A, Stanford tipo A, Child-Pugh B e la risposta a questo quesito restano invariati."
        )
        remapped = _remap_option_letter_refs(txt, lmap)
        self.assertIn("Opzione D è corretta", remapped)
        self.assertIn("opzioni A e E", remapped)
        self.assertIn("risposta (B)", remapped)
        self.assertIn("Vitamina B", remapped)
        self.assertIn("Epatite A", remapped)
        self.assertIn("Stanford tipo A", remapped)
        self.assertIn("Child-Pugh B", remapped)
        self.assertIn("risposta a questo quesito", remapped)

        # End-to-end inside finalize_ssm_options with deterministic seed
        raw_opts = [
            {"testo": "Terapia 1", "corretta": True, "spiegazione": "Opzione A è prima linea rispetto a Opzione B."},
            {"testo": "Terapia 2", "corretta": False, "spiegazione": "Inferiore a Opzione A."},
            {"testo": "Terapia 3", "corretta": False, "spiegazione": "Meno efficace di opzioni A e B."},
            {"testo": "Terapia 4", "corretta": False, "spiegazione": "Non indicata."},
            {"testo": "Terapia 5", "corretta": False, "spiegazione": "Controindicata."},
        ]
        finalized = finalize_ssm_options(raw_opts, fallback_answer="", seed=7, lang="it")
        by_title = {o["testo"]: o for o in finalized}
        l1 = by_title["Terapia 1"]["letter"]
        l2 = by_title["Terapia 2"]["letter"]
        self.assertIn(f"Opzione {l1} è prima linea rispetto a Opzione {l2}", by_title["Terapia 1"]["spiegazione"])
        self.assertIn(f"Inferiore a Opzione {l1}", by_title["Terapia 2"]["spiegazione"])
        self.assertIn(f"opzioni {l1} e {l2}", by_title["Terapia 3"]["spiegazione"])

    # ------------------------------------------------------------------
    # C5: 4-option therapy raises ValueError (no diagnosis padding) & string "false" handled safely
    # ------------------------------------------------------------------
    def test_c5_rejects_four_options_and_parses_string_booleans_safely(self):
        # 1. 4-option therapy payload MUST raise ValueError (never silently pad with sepsis diagnosis)
        four_opt_payload = _make_payload(
            question_category="therapy",
            domanda="Qual è la terapia di prima linea?",
            options=[
                {"testo": "Atropina 0.5 mg EV", "corretta": True, "spiegazione": "Prima linea."},
                {"testo": "Amiodarone 300 mg EV", "corretta": False, "spiegazione": "Errato."},
                {"testo": "Furosemide 40 mg EV", "corretta": False, "spiegazione": "Errato."},
                {"testo": "Propranololo EV", "corretta": False, "spiegazione": "Controindicato."},
            ],
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = four_opt_payload

        with self.assertRaises(ValueError, msg="C5: 4-option MCQ must be rejected instead of padded with diagnosis fallback"):
            generate_ssm_question_from_cards(
                llm=fake_llm,
                model="gemini::gemini-2.5-flash",
                cards=[_sample_card()],
                settings={"ui_language": "it", "guideline_profile": "it_eu"},
                source_mode="cards_only",
                question_type="therapy",
                use_open_media=False,
            )

        # 2. String booleans ("true" / "false") must NOT invert correctness or trigger false ValueError
        str_bool_opts = [
            {"testo": "Atropina 0.5 mg EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Amiodarone 300 mg EV", "corretta": "true", "spiegazione": "Corretto."},
            {"testo": "Furosemide 40 mg EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Propranololo EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Adenosina 6 mg EV", "corretta": "false", "spiegazione": "Errato."},
        ]
        fin = finalize_ssm_options(str_bool_opts, fallback_answer="", seed=1, lang="it")
        correct_items = [o for o in fin if o["corretta"]]
        self.assertEqual(len(correct_items), 1)
        self.assertEqual(correct_items[0]["testo"], "Amiodarone 300 mg EV")

        str_bool_payload = _make_payload(
            question_category="therapy",
            domanda="Qual è il farmaco antiaritmico indicato?",
            options=str_bool_opts,
        )
        fake_llm.chat_json.return_value = str_bool_payload
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_sample_card()],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="therapy",
            use_open_media=False,
        )
        self.assertEqual(q["correct_text"], "Amiodarone 300 mg EV")

    # ------------------------------------------------------------------
    # C6: _split_inline_rationale preserves clinical regimens/doses/subtypes
    # ------------------------------------------------------------------
    def test_c6_split_inline_rationale_preserves_clinical_specifications(self):
        preserved_cases = [
            "Terapia antibiotica empirica (ceftriaxone 2 g EV + azitromicina 500 mg EV)",
            "Terapia medica ottimizzata (beta-bloccante + ACE-inibitore + MRA + SGLT2i)",
            "Sindrome coronarica acuta (infarto miocardico con sopraslivellamento ST)",
            "Angio-TC torace (con mezzo di contrasto endovenoso in fase arteriosa)",
            "Biopsia escissionale (valutazione diagnostica linfonodale)",
            "Somministrazione di insulina (infusione EV continua a 0.1 U/kg/h)",
            "Dissezione aortica (Stanford tipo A)",
        ]
        for opt in preserved_cases:
            title, rat = _split_inline_rationale(opt)
            self.assertEqual(title, opt, f"C6: clinical specification was wrongly amputated: {opt!r} -> {title!r}")
            self.assertEqual(rat, "")

        # Genuine leaked rationale IS still stripped
        leaked = "Dissezione aortica (corretta perché il paziente presenta dolore toracico lacerante e polsi asimmetrici)"
        title_l, rat_l = _split_inline_rationale(leaked)
        self.assertEqual(title_l, "Dissezione aortica")
        self.assertIn("corretta perché", rat_l)

    # ------------------------------------------------------------------
    # C7: Open-Access media AND-group scoring, modality gates, laterality, EO rules, fail-closed Vision cache
    # ------------------------------------------------------------------
    def test_c7_open_access_media_scoring_gates_eo_rules_and_vision_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))

            # 1. Subdural hematoma query MUST reject epidural hematoma CT
            plan_sdh, mod_sdh, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "ct", "media_query_en": "subdural hematoma brain CT", "titolo_esame": "TC Encefalo"},
                "ct",
                lang="it",
            )
            self.assertIsNotNone(plan_sdh)
            epidural_cand = {
                "title": "Epidural hematoma brain CT.png",
                "description": "Non-contrast brain CT showing biconvex epidural hematoma.",
                "meta_blob": "epidural hematoma brain ct non-contrast biconvex",
            }
            subdural_cand = {
                "title": "Subdural hemorrhage brain CT.png",
                "description": "Brain CT showing crescentic acute subdural hemorrhage.",
                "meta_blob": "subdural hemorrhage brain ct crescentic acute",
            }
            self.assertLess(
                prov.score_candidate(epidural_cand, plan_sdh["required_concepts"], plan_sdh["forbidden_terms"], mod_sdh),
                0.0,
                "C7: epidural hematoma CT passed subdural hematoma query!",
            )
            self.assertGreater(
                prov.score_candidate(subdural_cand, plan_sdh["required_concepts"], plan_sdh["forbidden_terms"], mod_sdh),
                0.0,
            )

            # 2. CT pulmonary embolism query MUST reject normal chest CT
            plan_pe, mod_pe, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "ct", "media_query_en": "CT pulmonary embolism", "titolo_esame": "Angio-TC Torace"},
                "ct",
                lang="it",
            )
            normal_ct = {
                "title": "Normal chest CT.png",
                "description": "CT showing normal pulmonary parenchyma without filling defects.",
                "meta_blob": "normal chest ct pulmonary parenchyma",
            }
            self.assertLess(
                prov.score_candidate(normal_ct, plan_pe["required_concepts"], plan_pe["forbidden_terms"], mod_pe),
                0.0,
                "C7: normal chest CT passed pulmonary embolism query!",
            )

            # 3. Erythema migrans MUST reject erythema nodosum
            em_tokens = [w for w in re.findall(r"[a-z]{4,}", "erythema migrans") if w not in {"clinical", "photo"}]
            em_req = open_access_media._build_required_concept_groups(em_tokens)
            en_cand = {
                "title": "Erythema nodosum legs.jpg",
                "description": "Tender erythematous nodules of erythema nodosum.",
                "meta_blob": "erythema nodosum legs tender erythematous nodules",
            }
            self.assertLess(
                prov.score_candidate(en_cand, em_req, [], "clinical_photo"),
                0.0,
                "C7: erythema nodosum passed erythema migrans query!",
            )

            # 4. Ultrasound and microscopy modality gates reject unrelated modalities
            self.assertLess(
                prov.score_candidate(
                    {"title": "Gallstones CT.png", "description": "CT abdomen showing gallstones", "meta_blob": "gallstones ct abdomen"},
                    [["gallst"]],
                    [],
                    "ultrasound",
                ),
                0.0,
            )
            self.assertLess(
                prov.score_candidate(
                    {"title": "Schistocytes diagram.png", "description": "Illustration of schistocytes", "meta_blob": "schistocytes illustration"},
                    [["schist"]],
                    [],
                    "microscopy",
                ),
                0.0,
            )

            # 5. Contralateral side rejection (right pneumothorax rejects left pneumothorax)
            plan_rp, mod_rp, _ = prov._build_plan_from_ai_media_hint(
                {
                    "media_modality": "xray",
                    "media_query_en": "right pneumothorax chest x-ray",
                    "titolo_esame": "RX Torace",
                    "referto_descrittivo": "Falda aerea apico-laterale destra.",
                },
                "xray",
                lang="it",
            )
            self.assertEqual(plan_rp["expected_side"], "right")
            left_ptx = {
                "title": "Left pneumothorax chest x-ray.png",
                "description": "Frontal chest radiograph showing left pneumothorax.",
                "meta_blob": "left pneumothorax chest x-ray radiograph frontal",
            }
            self.assertLess(
                prov.score_candidate(
                    left_ptx,
                    plan_rp["required_concepts"],
                    plan_rp["forbidden_terms"],
                    mod_rp,
                    expected_side=plan_rp["expected_side"],
                ),
                0.0,
                "C7: contralateral left pneumothorax passed right pneumothorax query!",
            )

            # 6. Tightened deterministic EO rules eliminate false positives
            self.assertIsNone(_deterministic_eo_plan("Vescicole pruriginose diffuse al tronco compatibili con varicella."))
            self.assertIsNone(_deterministic_eo_plan("Petecchie puntiformi sul palato molle in faringotonsillite."))
            self.assertIsNone(_deterministic_eo_plan("Proptosi unilaterale dolorosa sinistra con edema palpebrale."))
            self.assertIsNotNone(_deterministic_eo_plan("Esoftalmo bilaterale con retrazione palpebrale e oftalmopatia di Graves."))

            # 7. When llm_client is provided and Vision fails, fail closed (no unverified image emitted or cached for 30 days)
            fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x02" * 2048)
            vis_cand = {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/unverified_ptx.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:Unverified.png",
                "license_name": "CC BY 4.0",
                "author": "Dr X",
                "title": "Right pneumothorax chest radiograph.png",
                "description": "Chest x-ray right pneumothorax.",
                "meta_blob": "right pneumothorax chest x-ray radiograph",
                "width": 900,
                "height": 900,
                "pmcid": "",
            }
            failing_vis_llm = MagicMock(spec=LLMClient)
            failing_vis_llm.has_gemini_key = True
            failing_vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            failing_vis_llm.chat_vision_json.side_effect = RuntimeError("vision timeout")

            rep_fail = {
                "titolo_esame": "RX Torace",
                "categoria": "Imaging",
                "media_modality": "xray",
                "media_query_en": "right pneumothorax chest x-ray",
                "referto_descrittivo": "Falda aerea destra.",
            }
            with (
                patch.object(prov, "_search_wikipedia_images", return_value=[]),
                patch.object(prov, "_search_commons", return_value=[vis_cand]),
                patch.object(prov, "_search_openi", return_value=[]),
                patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)),
            ):
                res_fail = prov.fetch_all_for_report(
                    rep_fail,
                    secret_diagnosis="Pneumotorace",
                    lang="it",
                    llm_client=failing_vis_llm,
                    llm_model="gemini::gemini-2.5-pro",
                )
            self.assertEqual(res_fail, [], "C7: Vision failure must NOT emit unverified metadata-only fallback image")
            cached_files = list((Path(td) / "queries").glob("*.json")) if (Path(td) / "queries").exists() else []
            self.assertEqual(cached_files, [], "C7: Vision failure must NOT write to 30-day pattern cache")


if __name__ == "__main__":
    unittest.main()
