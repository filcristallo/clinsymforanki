"""Tests for MCQ quality gates (spoilers, lead-in, psychometrics, key clues) and Clinical Tutor chat."""

from __future__ import annotations

import time
import unittest
from unittest.mock import MagicMock

from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.ssm_generator import (
    _build_clue_searchable_corpus,
    _check_domanda_quality,
    _check_option_psychometrics,
    _clean_option_explanation,
    _detect_pre_answer_spoilers,
    _detect_two_step_diagnosis_leaks,
    _filter_and_dedupe_key_clues,
    _remap_option_letter_refs,
    _sanitize_spoiler,
    _split_inline_rationale,
    answer_ssm_tutor_chat,
    answer_ssm_tutor_chat_with_sources,
    finalize_ssm_options,
    generate_ssm_question_from_cards,
)
from tests._helpers import make_sample_card
from tests.test_ssm_generator_core import _raw_llm_mcq


class TestSpoilerGuardsAndQualityGates(unittest.TestCase):
    """Anti-spoiler detection, sanitization, corrective retry, lead-in validation, and option psychometrics."""

    def test_corrective_retry_on_spoiler_and_workup_exam_detection(self):
        leaky_payload = _raw_llm_mcq(
            vignette="Uomo di 60 anni con embolia polmonare acuta e dispnea improvvisa.",
            options=[
                {"testo": "Embolia polmonare acuta", "corretta": True, "spiegazione": "Compatibile con il quadro."},
                {"testo": "Pericardite acuta", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Pneumotorace iperteso", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Dissezione aortica", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Polmonite lobare", "corretta": False, "spiegazione": "Meno probabile."},
            ],
            esami=[
                {
                    "titolo_esame": "Esami ematochimici",
                    "unita_operativa": "Laboratorio",
                    "categoria": "Laboratorio",
                    "valori_tabella": [
                        {"parametro": "Conferma embolia polmonare", "valore": "Positiva", "unita": "", "range_rif": "Neg", "flag": "POS"}
                    ],
                    "referto_descrittivo": "Quadro compatibile.",
                }
            ],
        )
        clean_payload = _raw_llm_mcq()
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [leaky_payload, clean_payload]

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Embolia polmonare")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 2)
        self.assertEqual(fake_llm.chat_json.call_args_list[0].kwargs["temperature"], 0.45)
        self.assertEqual(fake_llm.chat_json.call_args_list[1].kwargs["temperature"], 0.35)
        retry_user_last = fake_llm.chat_json.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("presentazione_e_anamnesi", retry_user_last)
        self.assertIn("valori_tabella", retry_user_last)
        self.assertNotIn("embolia polmonare", q["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

        workup_leaky = _raw_llm_mcq(
            category="workup",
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
        self.assertIn(
            "esami_effettuati[0].titolo_esame",
            _detect_pre_answer_spoilers(workup_leaky, "Angio-TC polmonare con mezzo di contrasto", "workup"),
        )

    def test_sanitize_spoiler_variants_and_all_pre_answer_fields(self):
        self.assertNotIn("embolia polmonare", _sanitize_spoiler("Il paziente presenta embolia polmonare.", "Embolia polmonare acuta submassiva", lang="it", question_category="diagnosis").lower())

        s2 = _sanitize_spoiler("All'ECG si osserva FA ad alta risposta; il paziente fa uso di FANS.", "Fibrillazione atriale (FA)", lang="it", question_category="diagnosis")
        self.assertNotRegex(s2, r"\bFA\b")
        self.assertIn("il paziente fa uso di FANS", s2)

        self.assertNotIn("cianocobalamina", _sanitize_spoiler("Si rileva deficit di cianocobalamina.", "Deficit di vitamina B12 (cianocobalamina)", lang="it", question_category="diagnosis").lower())

        s4 = _sanitize_spoiler("In PS è stato somministrato amiodarone.", "Somministrazione di amiodarone 300 mg EV", lang="it", question_category="therapy")
        self.assertNotIn("amiodarone", s4.lower())
        self.assertIn("terapia mirata", s4.lower())

        s5 = _sanitize_spoiler("Eseguita Angio-TC torace urgente.", "Angio-TC polmonare con mezzo di contrasto", lang="it", question_category="workup")
        self.assertNotIn("angio-tc", s5.lower())
        self.assertIn("accertamento mirato", s5.lower())

        s6 = _sanitize_spoiler("Sospetta Chetoacidosi diabetica (DKA) in corso.", "Chetoacidosi diabetica (DKA)", lang="it", question_category="diagnosis")
        self.assertNotIn("DKA", s6)
        self.assertEqual(s6.lower().count("quadro clinico in studio"), 1)

        s7 = _sanitize_spoiler("Paziente con sarcoidosi polmonare.", "Sarcoidosi polmonare", lang="it", question_category="mixed")
        self.assertNotIn("accertamento mirato", s7.lower())
        self.assertIn("quadro clinico in studio", s7.lower())

        dirty_payload = _raw_llm_mcq(
            domanda="Nel paziente con fibrillazione atriale, qual è la diagnosi?",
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
        dirty_payload["specialita"] = "Centro Fibrillazione Atriale"
        dirty_payload["paziente"]["reparto"] = "Ambulatorio Fibrillazione Atriale"
        dirty_payload["paziente"]["postura_decubito"] = "Semiseduto con FA"
        dirty_payload["parametri_vitali"]["ritmo_polso"] = "Fibrillazione atriale"
        dirty_payload["parametri_vitali"]["ossigenoterapia_ingresso"] = "CPAP per fibrillazione atriale"

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = dirty_payload
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Fibrillazione atriale")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertNotIn("fibrillazione atriale", q["domanda"].lower())
        self.assertEqual(q["specialita"], "Medicina Clinica")
        self.assertEqual(q["paziente"]["reparto"], "Area Clinica")
        self.assertNotRegex(q["paziente"]["postura_decubito"], r"\bFA\b")
        self.assertNotIn("fibrillazione atriale", q["parametri_vitali"]["ritmo_polso"].lower())
        self.assertNotIn("fibrillazione atriale", q["parametri_vitali"]["ossigenoterapia_ingresso"].lower())
        rep0 = q["esami_effettuati"][0]
        self.assertNotIn("fibrillazione atriale", rep0["unita_operativa"].lower())
        self.assertNotRegex(rep0["valori_tabella"][0]["parametro"], r"\bFA\b")
        self.assertNotIn("fibrillazione atriale", rep0["valori_tabella"][0]["valore"].lower())

    def test_two_step_diagnosis_leak_all_cards_cloze_and_finding_cloze_exception(self):
        bad_workup = _raw_llm_mcq(
            category="workup",
            domanda="For suspected chronic coronary syndrome, which test is best?",
            options=[
                {"testo": "Stress imaging test", "corretta": True, "spiegazione": "Appropriate next step."},
                {"testo": "Whole-body bone scan", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Pulmonary function testing", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Head noncontrast CT scan", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Upper GI endoscopy", "corretta": False, "spiegazione": "Not indicated."},
            ],
            vignette="A 62-year-old man presents with exertional chest tightness. Suspected chronic coronary syndrome prompts evaluation.",
        )
        hits = _detect_two_step_diagnosis_leaks(bad_workup, ["chronic coronary syndrome"], "Stress imaging test", "workup")
        self.assertTrue(any("domanda" in h for h in hits))
        self.assertTrue(any("presentazione_e_anamnesi" in h for h in hits))

        neutral_pmh = _raw_llm_mcq(
            category="workup",
            domanda="Which of the following is the most appropriate next diagnostic test?",
            vignette="A 62-year-old man with a history of chronic coronary syndrome presents with acute melena.",
        )
        self.assertEqual(_detect_two_step_diagnosis_leaks(neutral_pmh, ["chronic coronary syndrome"], "Upper endoscopy", "workup"), [])

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [bad_workup, bad_workup]
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="chronic coronary syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="workup",
            question_language="en",
            use_open_media=False,
        )
        self.assertNotIn("targeted diagnostic test", q["domanda"].lower())
        self.assertNotIn("chronic coronary syndrome", q["domanda"].lower())

        # All cards' cloze targets checked
        c1 = make_sample_card(cid=1, nid=1, topic_hint="Chest pain", cloze_targets=["pericardite"])
        c2 = make_sample_card(cid=2, nid=2, topic_hint="Chest pain", cloze_targets=["tamponamento cardiaco"])
        fake_llm.chat_json.side_effect = [
            _raw_llm_mcq(vignette="Uomo di 55 anni con quadro di tamponamento cardiaco in evoluzione."),
            _raw_llm_mcq(vignette="Uomo di 55 anni con dispnea, ipotensione, turgore giugulare e toni ovattati."),
        ]
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[c1, c2],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 4)

        # Standalone clinical finding cloze ("ipercalcemia") NOT scrubbed as diagnosis spoiler
        fake_llm2 = MagicMock(spec=LLMClient)
        fake_llm2.has_gemini_key = True
        fake_llm2.chat_json.return_value = _raw_llm_mcq(
            vignette="Donna di 38 anni con tosse secca, eritema nodoso e ipercalcemia lieve agli esami.",
            options=[
                {"testo": "Sarcoidosi", "corretta": True, "spiegazione": "Quadro tipico."},
                {"testo": "Tubercolosi", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Linfoma di Hodgkin", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Silicosi", "corretta": False, "spiegazione": "Meno probabile."},
                {"testo": "Aspergillosi broncopolmonare", "corretta": False, "spiegazione": "Meno probabile."},
            ],
            key_clues=["eritema nodoso"],
        )
        q_find = generate_ssm_question_from_cards(
            llm=fake_llm2,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Sarcoidosis", cloze_targets=["ipercalcemia"])],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        self.assertEqual(fake_llm2.chat_json.call_count, 1)
        self.assertIn("ipercalcemia", q_find["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

    def test_domanda_lead_in_validator_retry_assistant_turn_and_exam_structure_label(self):
        self.assertTrue(any("recaps" in e for e in _check_domanda_quality("Alla luce del quadro clinico e degli esami, qual è la diagnosi?", "diagnosis")))
        self.assertTrue(any("multiple sentences" in e for e in _check_domanda_quality("The patient has dyspnea. Which test should be ordered?", "workup")))
        self.assertTrue(any("negative stem" in e for e in _check_domanda_quality("Tutte le seguenti condizioni sono cause possibili, ECCETTO:", "diagnosis")))
        self.assertTrue(any("Cover-the-Options" in e for e in _check_domanda_quality("Which of the following statements is true?", "diagnosis")))
        for cat in ("workup", "therapy", "mechanism"):
            self.assertTrue(any(cat in m for m in _check_domanda_quality("Qual è la diagnosi più probabile?", cat)))
            self.assertTrue(any(cat in m for m in _check_domanda_quality("Which of the following is the most likely diagnosis?", cat)))
        self.assertEqual(_check_domanda_quality("Which of the following is the most appropriate next diagnostic test?", "workup"), [])
        self.assertEqual(_check_domanda_quality("Qual è la diagnosi più probabile?", "diagnosis"), [])

        # Category-specific default stem when domanda is empty
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _raw_llm_mcq(category="workup", domanda="")
        q_def = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Undifferentiated dyspnea")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="workup",
            question_language="en",
            use_open_media=False,
        )
        self.assertIn("diagnostic test", q_def["domanda"].lower())

        # Retry includes assistant turn and rejects spoiler regression
        draft1 = _raw_llm_mcq(
            domanda="Alla luce del quadro clinico e degli esami, qual è la diagnosi più probabile?",
            options=[
                {"testo": "Acute decompensated heart failure", "corretta": True, "spiegazione": "Correct rationale."},
                {"testo": "Always fatal bacterial lobar pneumonia", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Acute bronchial asthma exacerbation triggered by allergen", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Submassive pulmonary embolism with right heart strain", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Chronic obstructive pulmonary disease acute exacerbation", "corretta": False, "spiegazione": "Excluded."},
            ],
        )
        draft2 = _raw_llm_mcq(
            vignette="A 61-year-old man presents with acute decompensated heart failure and dyspnea.",
            options=[
                {"testo": "Acute decompensated heart failure", "corretta": True, "spiegazione": "Correct rationale."},
                {"testo": "Acute bacterial lobar pneumonia", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Acute bronchial asthma exacerbation", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Submassive pulmonary embolism", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Chronic obstructive pulmonary disease exacerbation", "corretta": False, "spiegazione": "Excluded."},
            ],
        )
        fake_llm.chat_json.side_effect = [draft1, draft2]
        q_reg = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Congestive syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        retry_msgs = fake_llm.chat_json.call_args_list[-1].kwargs["messages"]
        self.assertEqual([m["role"] for m in retry_msgs], ["system", "user", "assistant", "user"])
        self.assertIn("LEAD-IN QUESTION FLAWS:", retry_msgs[-1]["content"])
        self.assertIn("OPTION PSYCHOMETRIC FLAWS:", retry_msgs[-1]["content"])
        self.assertNotIn("acute decompensated heart failure", q_reg["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

        # Exam structure flaws get dedicated EXAM STRUCTURE FLAWS label
        draft_bad_exam = _raw_llm_mcq(
            esami=[
                {
                    "titolo_esame": "Chest X-ray",
                    "unita_operativa": "Radiology",
                    "categoria": "Imaging",
                    "valori_tabella": [{"parametro": "CRP", "valore": "120", "unita": "mg/L", "range_rif": "<5", "flag": "H"}],
                    "referto_descrittivo": "Technique: PA and lateral views. Findings: diffuse bilateral opacities.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "none",
                    "media_query_en": "",
                    "desired_views": [],
                    "dati_grafico": {},
                }
            ]
        )
        fake_llm2 = MagicMock(spec=LLMClient)
        fake_llm2.has_gemini_key = True
        fake_llm2.chat_json.side_effect = [draft_bad_exam, _raw_llm_mcq()]
        generate_ssm_question_from_cards(
            llm=fake_llm2,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Congestive syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        last_msg = fake_llm2.chat_json.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("EXAM STRUCTURE FLAWS:", last_msg)
        self.assertNotIn("OPTION PSYCHOMETRIC FLAWS:", last_msg)

    def test_option_validation_remapping_and_rationale_cleanup(self):
        # Rejects 4 options, 0 correct, and >1 correct
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        for bad_opts in (
            [
                {"testo": "Atropina 0.5 mg EV", "corretta": True, "spiegazione": "ok"},
                {"testo": "Amiodarone", "corretta": False, "spiegazione": "no"},
                {"testo": "Furosemide", "corretta": False, "spiegazione": "no"},
                {"testo": "Propranololo", "corretta": False, "spiegazione": "no"},
            ],
            [
                {"testo": f"Opt {i}", "corretta": False, "spiegazione": "no"}
                for i in range(5)
            ],
            [
                {"testo": "Furosemide 40 mg EV", "corretta": True, "spiegazione": "ok"},
                {"testo": "Torasemide 20 mg EV", "corretta": True, "spiegazione": "ok"},
                {"testo": "Propranololo EV", "corretta": False, "spiegazione": "no"},
                {"testo": "Atropina EV", "corretta": False, "spiegazione": "no"},
                {"testo": "Amoxicillina", "corretta": False, "spiegazione": "no"},
            ],
        ):
            fake_llm.chat_json.return_value = _raw_llm_mcq(category="therapy", domanda="Qual è la terapia di prima linea?", options=bad_opts)
            with self.assertRaises(ValueError):
                generate_ssm_question_from_cards(
                    llm=fake_llm,
                    model="gemini::gemini-2.5-flash",
                    cards=[make_sample_card()],
                    settings={"ui_language": "it", "guideline_profile": "it_eu"},
                    source_mode="cards_only",
                    question_type="therapy",
                    use_open_media=False,
                )

        # String booleans handled safely
        str_bool_opts = [
            {"testo": "Atropina 0.5 mg EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Amiodarone 300 mg EV", "corretta": "true", "spiegazione": "Corretto."},
            {"testo": "Furosemide 40 mg EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Propranololo EV", "corretta": "false", "spiegazione": "Errato."},
            {"testo": "Adenosina 6 mg EV", "corretta": "false", "spiegazione": "Errato."},
        ]
        fin = finalize_ssm_options(str_bool_opts, fallback_answer="", seed=1, lang="it")
        self.assertEqual([o["testo"] for o in fin if o["corretta"]], ["Amiodarone 300 mg EV"])

        # Post-shuffle letter remapping preserves medical terms
        lmap = {"A": "D", "B": "A", "C": "E", "D": "B", "E": "C"}
        remapped = _remap_option_letter_refs(
            "Opzione A è corretta, a differenza delle opzioni B e C e della risposta (D). "
            "Vitamina B, Epatite A, Stanford tipo A, Child-Pugh B e la risposta a questo quesito restano invariati.",
            lmap,
        )
        self.assertIn("Opzione D è corretta", remapped)
        self.assertIn("opzioni A e E", remapped)
        self.assertIn("risposta (B)", remapped)
        self.assertIn("Vitamina B", remapped)
        self.assertIn("Epatite A", remapped)
        self.assertIn("Stanford tipo A", remapped)
        self.assertIn("Child-Pugh B", remapped)

        # Inline rationale splitting preserves clinical specifications but strips leaked rationales
        for opt in (
            "Terapia antibiotica empirica (ceftriaxone 2 g EV + azitromicina 500 mg EV)",
            "Dissezione aortica (Stanford tipo A)",
        ):
            self.assertEqual(_split_inline_rationale(opt), (opt, ""))
        title_l, rat_l = _split_inline_rationale(
            "Dissezione aortica (corretta perché il paziente presenta dolore toracico lacerante e polsi asimmetrici)"
        )
        self.assertEqual(title_l, "Dissezione aortica")
        self.assertIn("corretta perché", rat_l)

        # Numbered prompt artifacts stripped without harming inline parentheticals
        self.assertEqual(
            _clean_option_explanation("(1) Escluso qui. (2) Sarebbe corretta altrove."),
            "Escluso qui. Sarebbe corretta altrove.",
        )
        inline = "L'anemia di tipo (1) o (2) non spiega il quadro."
        self.assertEqual(_clean_option_explanation(inline), inline)

    def test_option_psychometrics_catches_bias_meta_and_duplicates(self):
        # Psychometrics catches meta-options, near-duplicates, length bias, and absolute cues
        self.assertTrue(
            any(
                "meta-option" in w
                for w in _check_option_psychometrics(
                    [
                        {"testo": "Furosemide EV", "corretta": True},
                        {"testo": "Propranololo EV", "corretta": False},
                        {"testo": "Atropina EV", "corretta": False},
                        {"testo": "Amiodarone EV", "corretta": False},
                        {"testo": "Tutte le precedenti", "corretta": False},
                    ]
                )
            )
        )
        self.assertTrue(
            any(
                "near-duplicate" in w
                for w in _check_option_psychometrics(
                    [
                        {"testo": "Amiodarone 300 mg EV", "corretta": True},
                        {"testo": "Amiodarone endovenoso", "corretta": False},
                        {"testo": "Atropina 0.5 mg EV", "corretta": False},
                        {"testo": "Furosemide 40 mg EV", "corretta": False},
                        {"testo": "Adenosina 6 mg EV", "corretta": False},
                    ]
                )
            )
        )
        warns_short = _check_option_psychometrics(
            [
                {"testo": "Start empiric high-dose dual antiplatelet therapy without any further diagnostic testing", "corretta": False},
                {"testo": "Discharge home immediately without further evaluation or outpatient cardiology follow-up", "corretta": False},
                {"testo": "Urgent invasive coronary angiography is mandatory as the initial step in this patient", "corretta": False},
                {"testo": "Stress imaging test", "corretta": True},
                {"testo": "Repeat resting electrocardiogram in six months without performing additional testing", "corretta": False},
            ]
        )
        self.assertTrue(any("too short/generic" in w for w in warns_short))
        self.assertTrue(any("absolute testwiseness cue" in w for w in warns_short))

    def test_key_clues_filtering_and_corpus_alignment(self):
        paz = {
            "motivo_ingresso": "Dolore toracico pleuritico",
            "aspetto_generale": "Using accessory muscles of respiration.",
        }
        reps = [
            {
                "titolo_esame": "Chest X-ray",
                "categoria": "Imaging",
                "referto_descrittivo": "Technique: PA view. Findings: patient’s right-sided consolidation with $O_2$ support.",
                "dati_grafico": {"imaging_segni_chiave": ["Right lower lobe air bronchogram"]},
            }
        ]
        corpus = _build_clue_searchable_corpus(
            "Uomo di 54 anni giunge in PS con dolore toracico pleuritico da 2 giorni.",
            "Rantoli crepitanti basali destri.",
            paz,
            reps,
        )
        filtered = _filter_and_dedupe_key_clues(
            [
                "uomo di 54 anni",
                "giunge in PS",
                "dolore toracico pleuritico",
                "Right lower lobe air bronchogram",
                "indizio inventato inesistente",
            ],
            corpus,
            lambda s: s,
        )
        self.assertIn("dolore toracico pleuritico", filtered)
        self.assertIn("Right lower lobe air bronchogram", filtered)
        self.assertNotIn("uomo di 54 anni", filtered)
        self.assertNotIn("indizio inventato inesistente", filtered)


class TestClinicalTutorChat(unittest.TestCase):
    """Tutor context completeness, >4 exams + EGA dati_grafico, multilang priming, and link stripping."""

    def test_tutor_context_completeness_multilang_and_all_exams(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _raw_llm_mcq(
            esami=[
                {"titolo_esame": f"Esame #{i}", "categoria": "Laboratorio", "referto_descrittivo": f"Reperto unico #{i}", "valori_tabella": []}
                for i in range(1, 6)
            ]
            + [
                {
                    "titolo_esame": "Emogasanalisi Arteriosa",
                    "categoria": "EGA",
                    "referto_descrittivo": "Acidosi metabolica.",
                    "valori_tabella": [],
                    "dati_grafico": {"ega_ph": 7.21, "ega_paco2": 29, "ega_hco3": 11.5, "ega_lattati": 5.4},
                }
            ]
        )
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(back_text="Amiodarone EV prima linea")],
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
        sys_msg, usr_msg, asst_msg = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]
        self.assertIn("76.0 kg", usr_msg)
        self.assertIn("179.0 cm", usr_msg)
        self.assertIn("Regolare", usr_msg)
        self.assertIn("Amiodarone EV", usr_msg)
        self.assertIn("Reperto unico #5", usr_msg)
        self.assertIn("7.21", usr_msg)
        self.assertIn("5.4", usr_msg)
        self.assertIn("Anki-Karte", sys_msg)
        self.assertIn("Leitlinien", asst_msg)

    def test_tutor_iterative_markdown_link_stripping_and_verified_urls(self):
        q = {
            "titolo_catalogo": "Shock settico",
            "specialita": "Medicina d'Urgenza",
            "domanda": "Qual è il primo intervento?",
            "correct_letter": "A",
            "correct_text": "Antibiotici EV + cristalloidi",
            "vignetta_clinica": {"presentazione_e_anamnesi": "Paziente settico.", "esame_obiettivo": "Ipotensione."},
            "opzioni": [{"letter": "A", "testo": "Antibiotici EV + cristalloidi", "corretta": True, "spiegazione": "ok"}],
            "esami_effettuati": [],
        }
        nested_payload = (
            "Consulta [[Linee Guida ESC 2025](https://a.example)](https://evil-phish.example/steal) per dettagli. "
            "Triplo [[[ESC](https://a.example)](https://b.example)](https://evil.example/c). "
            "Lungo [" + ("A" * 300) + "](https://evil.example/long). "
            "Parentesi [Shock](https://evil.example/wiki/Shock_(circulatory)) e [X](https://evil.example/a((b))c). "
            "Multipli [see [a](https://a.example) and [b](https://b.example)](https://evil.example/x)."
        )

        fake_llm_no_web = MagicMock(spec=LLMClient)
        fake_llm_no_web.chat.return_value = nested_payload
        ans_no_web = answer_ssm_tutor_chat(
            llm=fake_llm_no_web, model="gemini::gemini-2.5-flash", question=q,
            selected_letter="A", chat_history=[], user_message="Dettagli?", lang="it", use_web_search=False,
        )
        for bad_tok in ("evil-phish.example", "evil.example", "a.example", "b.example", "](https://"):
            self.assertNotIn(bad_tok, ans_no_web)
        self.assertIn("Linee Guida ESC 2025", ans_no_web)
        self.assertIn("Triplo ESC.", ans_no_web)
        self.assertIn("Parentesi Shock e X.", ans_no_web)
        self.assertIn("Multipli see a and b.", ans_no_web)

        ans_nw2, urls_nw2 = answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_no_web, model="gemini::gemini-2.5-flash", question=q,
            selected_letter="A", chat_history=[], user_message="Dettagli?", lang="it", use_web_search=False,
        )
        self.assertEqual(urls_nw2, [])
        self.assertNotIn("evil-phish.example", ans_nw2)

        fake_llm_web = MagicMock(spec=LLMClient)
        fake_llm_web.chat_with_search.return_value = (
            nested_payload,
            [
                {"title": "Shock (circulatory)", "url": "https://en.wikipedia.org/wiki/Shock_(circulatory)", "domain": "en.wikipedia.org"},
                {"title": "Insecure HTTP", "url": "http://insecure.example/page", "domain": "insecure.example"},
            ],
        )
        ans_web, urls_web = answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_web, model="gemini::gemini-2.5-flash", question=q,
            selected_letter="A", chat_history=[], user_message="Dettagli?", lang="it", use_web_search=True,
        )
        self.assertEqual(urls_web, ["https://en.wikipedia.org/wiki/Shock_%28circulatory%29"])
        self.assertNotIn("evil-phish.example", ans_web)
        self.assertNotIn("insecure.example", ans_web)
        self.assertIn("[Shock (circulatory)](https://en.wikipedia.org/wiki/Shock_%28circulatory%29)", ans_web)

        # Anti-ReDoS sanity check
        fake_llm_redos = MagicMock(spec=LLMClient)
        fake_llm_redos.chat.return_value = "[a](https://" + ("a" * 5000)
        t0 = time.monotonic()
        answer_ssm_tutor_chat(
            llm=fake_llm_redos, model="gemini::gemini-2.5-flash", question=q,
            selected_letter="A", chat_history=[], user_message="ReDoS?", lang="en", use_web_search=False,
        )
        self.assertLess(time.monotonic() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
