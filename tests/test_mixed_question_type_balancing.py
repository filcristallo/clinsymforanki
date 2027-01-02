"""Unit tests for card-aware and session-balanced `question_type='mixed'` resolution."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.ssm_generator import (
    CONCRETE_QUESTION_CATEGORIES,
    QUESTION_TYPE_SPECS,
    _check_domanda_quality,
    _clean_option_explanation,
    _extract_previous_categories,
    _resolve_mixed_question_category,
    finalize_ssm_options,
    generate_ssm_question_from_cards,
)


def _make_card(
    cid: int = 1,
    nid: int = 10,
    deck: str = "Medicina",
    tags: list[str] | None = None,
    front: str = "Scheda clinica",
    back: str = "Nozione generale",
    extra: str = "",
    topic: str = "Condizione X",
    cloze: list[str] | None = None,
) -> ExtractedCard:
    return ExtractedCard(
        cid=cid,
        nid=nid,
        deck_name=deck,
        model_name="Basic",
        tags=list(tags or []),
        front_text=front,
        back_text=back,
        extra_text=extra,
        full_text=f"Fronte: {front}\nRetro: {back}",
        topic_hint=topic,
        cloze_targets=list(cloze or []),
    )


def _make_valid_payload(category: str = "therapy", domanda: str | None = None) -> dict:
    default_q = {
        "diagnosis": "Qual è la diagnosi più probabile?",
        "workup": "Qual è il prossimo esame diagnostico più appropriato?",
        "therapy": "Qual è la terapia di prima linea più appropriata?",
        "mechanism": "Quale meccanismo fisiopatologico spiega meglio questo quadro clinico?",
    }
    return {
        "question_category": category,
        "domanda": domanda or default_q[category],
        "opzioni": [
            {"testo": "Opzione Alfa", "corretta": True, "spiegazione": "Scelta corretta in base alle evidenze cliniche."},
            {"testo": "Opzione Beta", "corretta": False, "spiegazione": "Non indicata qui; appropriata in altro quadro."},
            {"testo": "Opzione Gamma", "corretta": False, "spiegazione": "Esclusa dal decorso; utile in stadio diverso."},
            {"testo": "Opzione Delta", "corretta": False, "spiegazione": "Non pertinente; indicata per altra eziologia."},
            {"testo": "Opzione Epsilon", "corretta": False, "spiegazione": "Inappropriata in urgenza; valida in cronico."},
        ],
        "titolo_catalogo": "Quadro acuto in adulto",
        "specialita": "Medicina Interna",
        "paziente": {
            "iniziali": "Sig. L. P.",
            "eta": 48,
            "sesso": "M",
            "peso_kg": 75,
            "altezza_cm": 176,
            "reparto": "Pronto Soccorso",
            "codice_triage": "Giallo",
            "motivo_ingresso": "Dispnea e malessere",
            "aspetto_generale": "Vigile, lievemente sofferente.",
            "postura_decubito": "Semiseduto",
            "stato_coscienza": "Vigile e orientato",
            "colorito_cute": "Roseo",
        },
        "parametri_vitali": {
            "pa_sistolica": 124,
            "pa_diastolica": 78,
            "fc": 96,
            "ritmo_polso": "Regolare",
            "fr": 20,
            "spo2": 96,
            "ossigenoterapia_ingresso": "aria ambiente",
            "tc": 37.2,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": "Uomo di 48 anni giunge per dispnea ingravescente e lieve astenia da due giorni.",
        "esame_obiettivo": "Polmoni con murmure vescicolare ridotto alle basi bilateralmente.",
        "physical_exam_media_query_en": "",
        "key_clues": ["dispnea ingravescente", "lieve astenia", "murmure vescicolare ridotto"],
        "attending_tip": "Considera l'integrazione dei reperti clinici principali.",
        "esami_effettuati": [],
        "sintesi_diagnostico_terapeutica": "Gestione secondo linee guida aggiornate.",
        "perla_clinica": "Riconoscere precocemente il quadro migliora l'esito.",
        "collegamento_flashcard": "Richiama il concetto chiave della scheda.",
        "spiegazione_fonti_integrata": "",
    }


class TestMixedQuestionTypeBalancing(unittest.TestCase):
    def test_q1_picks_matching_category_from_multilingual_cues(self):
        cases = [
            (
                "therapy",
                _make_card(
                    front="Qual è la terapia di prima linea?",
                    back="Somministrare amoxicillina 500 mg PO",
                    topic="Faringite streptococcica",
                ),
            ),
            (
                "therapy",
                _make_card(
                    front="What is the first-line treatment and dosage?",
                    back="Administer IV antibiotic therapy immediately",
                    topic="Sepsis",
                ),
            ),
            (
                "workup",
                _make_card(
                    front="Qual è il gold standard diagnostico?",
                    back="Eseguire angio-TC torace urgente",
                    topic="Embolia polmonare",
                ),
            ),
            (
                "workup",
                _make_card(
                    front="What is the next best diagnostic step?",
                    back="Confirmatory test is lumbar puncture",
                    topic="Meningitis",
                ),
            ),
            (
                "mechanism",
                _make_card(
                    front="Qual è il meccanismo fisiopatologico e il recettore coinvolto?",
                    back="Mutazione enzimatica con danno istologico",
                    topic="Enzimopatia",
                ),
            ),
            (
                "mechanism",
                _make_card(
                    front="Explain the pathophysiology and mutation pathway",
                    back="Autoantibody-mediated toxicity and adverse effect",
                    topic="Autoimmune disorder",
                ),
            ),
            (
                "diagnosis",
                _make_card(
                    front="Qual è la diagnosi più probabile con questa triade?",
                    back="Segno patognomonico tipico del quadro clinico",
                    topic="Sindrome rara",
                ),
            ),
            (
                "diagnosis",
                _make_card(
                    front="What is the most likely diagnosis given this classic triad?",
                    back="Pathognomonic clinical presentation",
                    topic="Rare syndrome",
                ),
            ),
        ]
        for expected_cat, card in cases:
            got = _resolve_mixed_question_category(
                cards=[card],
                topic_info={"topic_query": card.topic_hint, "core_concept": ""},
                previous_stems=[],
                question_index=0,
            )
            self.assertEqual(got, expected_cat, f"Expected {expected_cat!r} for {card.front_text!r}, got {got!r}")

    def test_terapia_intensiva_does_not_false_match_therapy(self):
        icu_card = _make_card(
            front="Paziente ricoverato in Terapia Intensiva: qual è la diagnosi più probabile?",
            back="Quadro clinico con triade classica",
            tags=["Terapia Intensiva"],
            topic="Shock",
        )
        got = _resolve_mixed_question_category(
            cards=[icu_card],
            topic_info={"topic_query": "Shock", "core_concept": "Ricovero in Terapia Intensiva"},
            previous_stems=[],
            question_index=0,
        )
        self.assertEqual(got, "diagnosis")

        # Also ensure a purely neutral card in Terapia Intensiva does NOT get forced to therapy
        icu_neutral = _make_card(
            front="Monitoraggio in Terapia Intensiva del caso X",
            back="Controllo parametri generali",
            tags=["Terapia Intensiva"],
            topic="Caso X",
        )
        from clinsym_for_anki.core.ssm_generator import _MIXED_CATEGORY_CUES
        therapy_hits = sum(
            1 for p in _MIXED_CATEGORY_CUES["therapy"] if p.search(icu_neutral.front_text) or p.search(icu_neutral.back_text)
        )
        self.assertEqual(therapy_hits, 0)

    def test_eight_neutral_cards_balanced_and_no_consecutive_repeats(self):
        previous_stems: list[str] = []
        cats: list[str] = []
        for idx in range(8):
            card = _make_card(
                cid=100 + idx,
                nid=200 + idx,
                front=f"Concetto clinico neutro numero {idx}",
                back=f"Descrizione sintetica {idx}",
                topic=f"Argomento {idx}",
            )
            cat = _resolve_mixed_question_category(
                cards=[card],
                topic_info={"topic_query": card.topic_hint, "core_concept": card.front_text},
                previous_stems=previous_stems,
                question_index=idx,
            )
            cats.append(cat)
            previous_stems.append(f"Caso {idx} [patient: Sig. A.B., 50y, M] | cat={cat} | answer=X")

        for i in range(1, len(cats)):
            self.assertNotEqual(cats[i], cats[i - 1], f"Consecutive repeat at index {i}: {cats}")
        self.assertEqual(set(cats[0:4]), set(CONCRETE_QUESTION_CATEGORIES), f"Block 1 unbalanced: {cats}")
        self.assertEqual(set(cats[4:8]), set(CONCRETE_QUESTION_CATEGORIES), f"Block 2 unbalanced: {cats}")

    def test_switching_to_mixed_after_diagnosis_streak_balances_other_categories(self):
        for streak_len in (4, 8):
            previous_stems = [
                f"Caso {i} [patient: Sig. A.B., 55y, M] | cat=diagnosis | answer=Patologia {i}"
                for i in range(streak_len)
            ]
            self.assertEqual(_extract_previous_categories(previous_stems), ["diagnosis"] * streak_len)

            next_three: list[str] = []
            for offset in range(3):
                card = _make_card(
                    cid=300 + offset,
                    nid=400 + offset,
                    front="Qual è la diagnosi più probabile?",
                    back="Triade classica patognomonica",
                    topic=f"Condizione {offset}",
                )
                cat = _resolve_mixed_question_category(
                    cards=[card],
                    topic_info={"topic_query": card.topic_hint, "core_concept": ""},
                    previous_stems=previous_stems,
                    question_index=streak_len + offset,
                )
                next_three.append(cat)
                previous_stems.append(f"Caso {streak_len + offset} | cat={cat} | answer=Y")

            self.assertNotIn("diagnosis", next_three, f"diagnosis appeared too early after {streak_len}-streak: {next_three}")
            self.assertEqual(set(next_three), {"workup", "therapy", "mechanism"})

            # After the 3 non-diagnosis questions, the 4-question window has 1 of each -> diagnosis is eligible again
            diag_card = _make_card(
                cid=399,
                nid=499,
                front="Qual è la diagnosi più probabile con questa triade?",
                back="Segno patognomonico",
                topic="Condizione finale",
            )
            fourth = _resolve_mixed_question_category(
                cards=[diag_card],
                topic_info={"topic_query": diag_card.topic_hint, "core_concept": ""},
                previous_stems=previous_stems,
                question_index=streak_len + 3,
            )
            self.assertEqual(fourth, "diagnosis")

    def test_end_to_end_mixed_locks_schema_prompt_and_retry(self):
        card = _make_card(
            front="Qual è la terapia di prima linea?",
            back="Somministrare ceftriaxone 2 g EV",
            topic="Polmonite severa",
        )
        # First draft leaks a diagnosis-only lead-in question; retry fixes it
        bad_draft = _make_valid_payload(category="therapy", domanda="Qual è la diagnosi più probabile?")
        good_draft = _make_valid_payload(category="therapy", domanda="Qual è la terapia di prima linea più appropriata?")

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [bad_draft, good_draft]

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="mixed",
            question_language="it",
            previous_stems=["Caso 0 | cat=diagnosis | answer=Altra patologia"],
            use_open_media=False,
        )

        self.assertEqual(fake_llm.chat_json.call_count, 2, "Expected corrective retry on mismatched diagnosis lead-in")
        first_kw = fake_llm.chat_json.call_args_list[0].kwargs
        retry_kw = fake_llm.chat_json.call_args_list[1].kwargs
        self.assertEqual(first_kw["response_schema"]["properties"]["question_category"]["enum"], ["therapy"])
        self.assertEqual(retry_kw["response_schema"]["properties"]["question_category"]["enum"], ["therapy"])
        sys_prompt = first_kw["messages"][0]["content"]
        self.assertIn(QUESTION_TYPE_SPECS["therapy"]["instruction"], sys_prompt)
        self.assertIn(QUESTION_TYPE_SPECS["therapy"]["example_lead_in"], sys_prompt)
        self.assertEqual(q["question_category"], "therapy")

    def test_check_domanda_quality_flags_diagnosis_stem_for_other_categories(self):
        for cat in ("workup", "therapy", "mechanism"):
            it_issues = _check_domanda_quality("Qual è la diagnosi più probabile?", cat)
            en_issues = _check_domanda_quality("Which of the following is the most likely diagnosis?", cat)
            self.assertTrue(any(cat in msg for msg in it_issues), f"Expected category mismatch warning for {cat} (IT): {it_issues}")
            self.assertTrue(any(cat in msg for msg in en_issues), f"Expected category mismatch warning for {cat} (EN): {en_issues}")

        # Valid category-aligned stems must produce zero issues
        self.assertEqual(_check_domanda_quality("Qual è la diagnosi più probabile?", "diagnosis"), [])
        self.assertEqual(_check_domanda_quality("Quale esame conferma la diagnosi?", "workup"), [])
        self.assertEqual(_check_domanda_quality("Qual è il prossimo esame diagnostico più appropriato?", "workup"), [])
        self.assertEqual(_check_domanda_quality("Qual è la terapia di prima linea più appropriata?", "therapy"), [])
        self.assertEqual(_check_domanda_quality("Quale meccanismo fisiopatologico spiega meglio questo quadro clinico?", "mechanism"), [])

    def test_distractor_explanation_strips_numbered_prompt_artifacts(self):
        self.assertEqual(
            _clean_option_explanation(
                "(1) Escluso per la mancanza di anamnesi. (2) Sarebbe corretta in un paziente con febbre reumatica."
            ),
            "Escluso per la mancanza di anamnesi. Sarebbe corretta in un paziente con febbre reumatica.",
        )
        self.assertEqual(
            _clean_option_explanation("(1) Escluso dal quadro; (2) Sarebbe corretta in acuto."),
            "Escluso dal quadro; Sarebbe corretta in acuto.",
        )
        self.assertEqual(
            _clean_option_explanation("(1) Escluso dal quadro.\n(2) Sarebbe corretta in acuto."),
            "Escluso dal quadro. Sarebbe corretta in acuto.",
        )
        # Legitimate inline medical parentheticals must remain untouched
        inline = "L'anemia di tipo (1) o (2) non spiega il quadro."
        self.assertEqual(_clean_option_explanation(inline), inline)

        raw_opts = [
            {"testo": "Opzione corretta", "corretta": True, "spiegazione": "Supportata dai reperti."},
            {"testo": "Distrattore 1", "corretta": False, "spiegazione": "(1) Escluso qui. (2) Utile altrove."},
            {"testo": "Distrattore 2", "corretta": False, "spiegazione": inline},
            {"testo": "Distrattore 3", "corretta": False, "spiegazione": "(1) Non indicato.\n(2) Valido in cronico."},
            {"testo": "Distrattore 4", "corretta": False, "spiegazione": "Escluso dalla clinica."},
        ]
        finalized = finalize_ssm_options(raw_opts, fallback_answer="Opzione corretta", seed=42, lang="it")
        by_title = {o["testo"]: o["spiegazione"] for o in finalized}
        self.assertEqual(by_title["Distrattore 1"], "Escluso qui. Utile altrove.")
        self.assertEqual(by_title["Distrattore 2"], inline)
        self.assertEqual(by_title["Distrattore 3"], "Non indicato. Valido in cronico.")

        # Prompts sent to Gemini must no longer instruct literal (1)/(2) formatting
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _make_valid_payload(category="diagnosis")
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_make_card(front="Triade classica?", back="Segno patognomonico", topic="Caso test")],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=False,
        )
        sys_p = fake_llm.chat_json.call_args.kwargs["messages"][0]["content"]
        usr_p = fake_llm.chat_json.call_args.kwargs["messages"][1]["content"]
        self.assertNotIn("state (1)", sys_p)
        self.assertNotIn("(1) Why excluded", usr_p)


if __name__ == "__main__":
    unittest.main()
