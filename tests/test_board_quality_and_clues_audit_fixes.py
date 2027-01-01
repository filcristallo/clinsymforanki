"""Tests for board-style question quality, pure lead-in domanda, flashcard fusion, and key clues."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from unittest.mock import MagicMock

from clinsym_for_anki.core import i18n
from clinsym_for_anki.core.card_extractor import ExtractedCard, _cards_share_specific_topic
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.ssm_generator import (
    SSM_QUESTION_RESPONSE_SCHEMA,
    _build_clue_searchable_corpus,
    _check_domanda_quality,
    _check_option_psychometrics,
    _detect_two_step_diagnosis_leaks,
    _filter_and_dedupe_key_clues,
    _sanitize_spoiler,
    generate_ssm_question_from_cards,
)
from clinsym_for_anki.ui.qbank_template import QBANK_HEAD_CSS, QBANK_SCRIPT_JS


def _card(
    cid: int = 1,
    nid: int = 10,
    deck: str = "Cardiology",
    tags: list[str] | None = None,
    front: str = "Stable angina: second-line diagnostic test?",
    back: str = "Stress imaging test",
    topic: str = "Chronic coronary syndrome",
    cloze: list[str] | None = None,
) -> ExtractedCard:
    return ExtractedCard(
        cid=cid,
        nid=nid,
        deck_name=deck,
        model_name="Basic",
        tags=tags if tags is not None else [],
        front_text=front,
        back_text=back,
        full_text=f"{front}\n{back}",
        topic_hint=topic,
        cloze_targets=cloze if cloze is not None else [],
    )


def _valid_payload(
    *,
    category: str = "diagnosis",
    domanda: str = "Which of the following is the most likely diagnosis?",
    options: list[dict] | None = None,
    vignette: str = (
        "A 61-year-old man presents with 2 weeks of progressive exertional dyspnea and orthopnea. "
        "He denies chest pain or fever. Past medical history includes hypertension."
    ),
    eo: str = "Bibasilar inspiratory crackles and bilateral pitting lower-extremity edema are present.",
    aspetto: str = "Alert but using accessory muscles of respiration.",
    motivo: str = "Progressive exertional dyspnea",
    key_clues: list[str] | None = None,
    esami: list[dict] | None = None,
    titolo_catalogo: str = "Progressive dyspnea in an older adult",
) -> dict:
    return {
        "question_category": category,
        "domanda": domanda,
        "opzioni": options
        if options is not None
        else [
            {
                "testo": "Acute decompensated heart failure",
                "corretta": True,
                "spiegazione": "Orthopnea, crackles, and pitting edema reflect elevated left- and right-sided filling pressures.",
            },
            {
                "testo": "Acute bacterial lobar pneumonia",
                "corretta": False,
                "spiegazione": "Excluded by absence of fever; would present with productive cough and focal consolidation.",
            },
            {
                "testo": "Acute exacerbation of bronchial asthma",
                "corretta": False,
                "spiegazione": "Excluded by lack of wheezing; would present with episodic expiratory dyspnea and wheezes.",
            },
            {
                "testo": "Submassive pulmonary embolism",
                "corretta": False,
                "spiegazione": "Less likely with symmetric crackles and chronic orthopnea; would show sudden pleuritic dyspnea.",
            },
            {
                "testo": "Interstitial idiopathic pulmonary fibrosis",
                "corretta": False,
                "spiegazione": "Chronic dry cough and Velcro crackles without pitting edema would favor this diagnosis.",
            },
        ],
        "titolo_catalogo": titolo_catalogo,
        "specialita": "Cardiology",
        "paziente": {
            "iniziali": "Mr. J.D.",
            "eta": 61,
            "sesso": "M",
            "peso_kg": 82,
            "altezza_cm": 176,
            "reparto": "Emergency Department",
            "codice_triage": "Yellow",
            "motivo_ingresso": motivo,
            "aspetto_generale": aspetto,
            "postura_decubito": "Semi-recumbent",
            "stato_coscienza": "Alert and oriented",
            "colorito_cute": "Mildly pale",
        },
        "parametri_vitali": {
            "pa_sistolica": 148,
            "pa_diastolica": 88,
            "fc": 102,
            "ritmo_polso": "Regular",
            "fr": 24,
            "spo2": 92,
            "ossigenoterapia_ingresso": "room air",
            "tc": 36.8,
            "gcs": 15,
        },
        "presentazione_e_anamnesi": vignette,
        "esame_obiettivo": eo,
        "physical_exam_media_query_en": "",
        "esami_effettuati": esami if esami is not None else [],
        "key_clues": key_clues
        if key_clues is not None
        else [
            "progressive exertional dyspnea",
            "using accessory muscles of respiration",
            "denies chest pain or fever",
            "Bibasilar inspiratory crackles",
        ],
        "attending_tip": "Integrate the absence of fever with symmetric basilar crackles and volume overload.",
        "sintesi_diagnostico_terapeutica": "Perform bedside echocardiography and initiate loop diuretics.",
        "perla_clinica": "Bilateral crackles, orthopnea, and pitting edema without fever strongly favor volume overload over infection.",
        "collegamento_flashcard": "Reinforces bedside recognition of congestive syndromes.",
        "spiegazione_fonti_integrata": "",
    }


class TestBoardQualityAndCluesAuditFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Pure lead-in domanda validation & category-specific default_stem
    # ------------------------------------------------------------------
    def test_domanda_lead_in_validator_rejects_recap_multi_long_negative_vague(self):
        # Exact clinical_question.png bad example (long + recap + guidelines)
        bad_screenshot_stem = (
            "Based on the clinical presentation, symptom stability, and current guidelines for the evaluation "
            "of suspected chronic coronary syndrome, which of the following is the most appropriate "
            "second-level diagnostic test in this patient?"
        )
        errs = _check_domanda_quality(bad_screenshot_stem, "workup")
        self.assertTrue(any("too long" in e for e in errs), errs)
        self.assertTrue(any("recaps" in e for e in errs), errs)

        # Italian recap preamble
        errs_it = _check_domanda_quality("Alla luce del quadro clinico e degli esami, qual è la diagnosi?", "diagnosis")
        self.assertTrue(any("recaps" in e for e in errs_it), errs_it)

        # Multi-sentence stem
        errs_multi = _check_domanda_quality("The patient has dyspnea. Which test should be ordered?", "workup")
        self.assertTrue(any("multiple sentences" in e for e in errs_multi), errs_multi)

        # Negative stem
        errs_neg = _check_domanda_quality("Tutte le seguenti condizioni sono cause possibili, ECCETTO:", "diagnosis")
        self.assertTrue(any("negative stem" in e for e in errs_neg), errs_neg)

        # Vague open stem violating Cover-the-Options
        errs_vague = _check_domanda_quality("Which of the following statements is true?", "diagnosis")
        self.assertTrue(any("Cover-the-Options" in e for e in errs_vague), errs_vague)

        # Clean board-style lead-ins pass with zero warnings
        self.assertEqual(_check_domanda_quality("Which of the following is the most appropriate next diagnostic test?", "workup"), [])
        self.assertEqual(_check_domanda_quality("Qual è la diagnosi più probabile?", "diagnosis"), [])

    def test_default_stem_is_category_specific_and_not_generic(self):
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload(category="workup", domanda="")

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card(topic="Undifferentiated dyspnea")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="workup",
            question_language="en",
            use_open_media=False,
        )
        self.assertIn("diagnostic test", q["domanda"].lower())
        self.assertNotIn("most appropriate answer", q["domanda"].lower())

    # ------------------------------------------------------------------
    # 2. Schema order (key_clues AFTER esami_effettuati) & board-style prompt
    # ------------------------------------------------------------------
    def test_schema_order_and_board_prompt_requirements(self):
        props = list(SSM_QUESTION_RESPONSE_SCHEMA["properties"].keys())
        reqs = list(SSM_QUESTION_RESPONSE_SCHEMA["required"])
        for seq in (props, reqs):
            self.assertLess(seq.index("question_category"), seq.index("presentazione_e_anamnesi"))
            self.assertLess(seq.index("domanda"), seq.index("presentazione_e_anamnesi"))
            self.assertLess(seq.index("opzioni"), seq.index("presentazione_e_anamnesi"))
            self.assertLess(seq.index("esami_effettuati"), seq.index("key_clues"))
            self.assertLess(seq.index("esami_effettuati"), seq.index("attending_tip"))

        kc_schema = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["key_clues"]
        self.assertEqual(kc_schema.get("minItems"), 3)
        self.assertEqual(kc_schema.get("maxItems"), 6)

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = _valid_payload()
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card()],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        msgs = fake_llm.chat_json.call_args.kwargs["messages"]
        sys_p = next(m["content"] for m in msgs if m["role"] == "system")
        usr_p = next(m["content"] for m in msgs if m["role"] == "user")
        self.assertIn("high-stakes medical licensing", sys_p)
        for brand in ("uworld", "amboss", "usmle", "nbme"):
            self.assertNotIn(brand, sys_p.lower())
            self.assertNotIn(brand, usr_p.lower())
        self.assertIn("LEAD-IN QUESTION ONLY", sys_p)
        self.assertIn("NO diagnostic Impression or Conclusion", usr_p)
        self.assertNotIn("Findings / Impression", sys_p)
        self.assertLess(usr_p.index('"esami_effettuati"'), usr_p.index('"key_clues"'))

    # ------------------------------------------------------------------
    # 3. Retry uses assistant turn + lexicographic spoiler weighting + split labels
    # ------------------------------------------------------------------
    def test_retry_includes_assistant_turn_and_rejects_spoiler_regression(self):
        # Draft 1 has 0 spoilers, 2 soft warnings (recap domanda + length bias)
        draft1 = _valid_payload(
            domanda="Alla luce del quadro clinico e degli esami, qual è la diagnosi più probabile?",
            options=[
                {"testo": "Acute decompensated heart failure", "corretta": True, "spiegazione": "Correct rationale."},
                {"testo": "Acute lobar bacterial pneumonia with pleural effusion", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Acute bronchial asthma exacerbation triggered by allergen", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Submassive pulmonary embolism with right heart strain", "corretta": False, "spiegazione": "Excluded."},
                {"testo": "Chronic obstructive pulmonary disease acute exacerbation", "corretta": False, "spiegazione": "Excluded."},
            ],
        )
        # Draft 1 has recap warning + no clues? No, clues are fine, let's add an absolute cue word in option 2
        draft1["opzioni"][1]["testo"] = "Always fatal bacterial lobar pneumonia"

        # Draft 2 fixes domanda & option cue, BUT introduces a critical spoiler in vignette!
        draft2 = _valid_payload(
            vignette="A 61-year-old man presents with acute decompensated heart failure and progressive exertional dyspnea."
        )

        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [draft1, draft2]

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card(topic="Congestive syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 2)
        retry_msgs = fake_llm.chat_json.call_args_list[1].kwargs["messages"]
        roles = [m["role"] for m in retry_msgs]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertIn("LEAD-IN QUESTION FLAWS:", retry_msgs[-1]["content"])
        self.assertIn("OPTION PSYCHOMETRIC FLAWS:", retry_msgs[-1]["content"])
        # Draft 2 introduced a spoiler so it must NOT have been adopted!
        self.assertNotIn("acute decompensated heart failure", q["vignetta_clinica"]["presentazione_e_anamnesi"].lower())

    def test_exam_structure_flaws_have_dedicated_retry_label(self):
        draft_bad_exam = _valid_payload(
            esami=[
                {
                    "titolo_esame": "Chest X-ray",
                    "unita_operativa": "Radiology",
                    "categoria": "Imaging",
                    "valori_tabella": [
                        {"parametro": "CRP", "valore": "120", "unita": "mg/L", "range_rif": "<5", "flag": "H"}
                    ],
                    "referto_descrittivo": "Technique: PA and lateral views. Findings: diffuse bilateral opacities.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "none",
                    "media_query_en": "",
                    "desired_views": [],
                    "dati_grafico": {},
                }
            ]
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [draft_bad_exam, _valid_payload()]
        generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card(topic="Congestive syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="en",
            use_open_media=False,
        )
        self.assertEqual(fake_llm.chat_json.call_count, 2)
        last_msg = fake_llm.chat_json.call_args_list[1].kwargs["messages"][-1]["content"]
        self.assertIn("EXAM STRUCTURE FLAWS:", last_msg)
        self.assertNotIn("OPTION PSYCHOMETRIC FLAWS:", last_msg)

    # ------------------------------------------------------------------
    # 4. 2-step diagnosis leak detection (separate from repl_gen!)
    # ------------------------------------------------------------------
    def test_two_step_diagnosis_leak_never_corrupts_with_targeted_diagnostic_test(self):
        bad_workup = _valid_payload(
            category="workup",
            domanda="For suspected chronic coronary syndrome, which test is best?",
            options=[
                {"testo": "Stress imaging test", "corretta": True, "spiegazione": "Appropriate next step."},
                {"testo": "Whole-body bone scan", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Pulmonary function testing", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Head noncontrast CT scan", "corretta": False, "spiegazione": "Not indicated."},
                {"testo": "Upper GI endoscopy", "corretta": False, "spiegazione": "Not indicated."},
            ],
            vignette=(
                "A 62-year-old man with chronic kidney disease presents with exertional chest tightness. "
                "Suspected chronic coronary syndrome prompts further evaluation."
            ),
        )
        hits = _detect_two_step_diagnosis_leaks(
            bad_workup,
            ["chronic coronary syndrome"],
            "Stress imaging test",
            "workup",
        )
        self.assertTrue(any("domanda" in h for h in hits), hits)
        self.assertTrue(any("presentazione_e_anamnesi" in h for h in hits), hits)

        # Even if a comorbidity is mentioned neutrally in PMH, no false positive
        neutral_pmh = _valid_payload(
            category="workup",
            domanda="Which of the following is the most appropriate next diagnostic test?",
            vignette="A 62-year-old man with a history of chronic coronary syndrome presents with acute melena.",
        )
        self.assertEqual(
            _detect_two_step_diagnosis_leaks(neutral_pmh, ["chronic coronary syndrome"], "Upper endoscopy", "workup"),
            [],
        )

        # Verify fallback sanitization in generate_ssm_question_from_cards NEVER emits "targeted diagnostic test" for the disease
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [bad_workup, bad_workup]
        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[_card(topic="chronic coronary syndrome")],
            settings={"ui_language": "en", "guideline_profile": "intl_who"},
            source_mode="cards_only",
            question_type="workup",
            question_language="en",
            use_open_media=False,
        )
        self.assertNotIn("targeted diagnostic test", q["domanda"].lower())
        self.assertNotIn("chronic coronary syndrome", q["domanda"].lower())
        # Confirm _sanitize_spoiler with workup still replaces the test answer (sanity check)
        self.assertIn(
            "targeted diagnostic test",
            _sanitize_spoiler("Order stress imaging test now.", "stress imaging test", lang="en", question_category="workup").lower(),
        )

    def test_diagnosis_spoiler_check_uses_all_cards_cloze_targets(self):
        c1 = _card(cid=1, nid=1, topic="Chest pain", cloze=["pericardite"])
        c2 = _card(cid=2, nid=2, topic="Chest pain", cloze=["tamponamento cardiaco"])
        leaky_c2 = _valid_payload(
            vignette="Uomo di 55 anni giunge con dolore toracico e quadro di tamponamento cardiaco in evoluzione."
        )
        clean = _valid_payload(
            vignette="Uomo di 55 anni giunge con dispnea, ipotensione, turgore giugulare e toni cardiaci ovattati."
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.side_effect = [leaky_c2, clean]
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
        self.assertEqual(fake_llm.chat_json.call_count, 2)
        self.assertIn("PRE-ANSWER SPOILERS", fake_llm.chat_json.call_args_list[1].kwargs["messages"][-1]["content"])

    # ------------------------------------------------------------------
    # 5. Bidirectional length bias & absolute cues in psychometrics
    # ------------------------------------------------------------------
    def test_psychometrics_catches_short_correct_and_absolute_cues(self):
        # Modeled on clinical_question.png
        opts = [
            {"testo": "Start empiric high-dose dual antiplatelet therapy without any further diagnostic testing", "corretta": False, "spiegazione": "x"},
            {"testo": "Discharge home immediately without further evaluation or outpatient cardiology follow-up", "corretta": False, "spiegazione": "x"},
            {"testo": "Urgent invasive coronary angiography is mandatory as the initial step in this patient", "corretta": False, "spiegazione": "x"},
            {"testo": "Stress imaging test", "corretta": True, "spiegazione": "x"},
            {"testo": "Repeat resting electrocardiogram in six months without performing additional testing", "corretta": False, "spiegazione": "x"},
        ]
        warns = _check_option_psychometrics(opts)
        self.assertTrue(any("too short/generic" in w for w in warns), warns)
        self.assertTrue(any("absolute testwiseness cue" in w for w in warns), warns)

    # ------------------------------------------------------------------
    # 6. Flashcard fusion blocks macro-specialty hierarchical tags
    # ------------------------------------------------------------------
    def test_cards_share_specific_topic_blocks_macro_tags_allows_leaf_disease(self):
        a_uni = _card(cid=1, nid=1, deck="Uni::Malattie_cardiovascolari", tags=["Uni::Malattie_cardiovascolari"], topic="Valvola tricuspide")
        b_uni = _card(cid=2, nid=2, deck="Uni::Malattie_cardiovascolari", tags=["Uni::Malattie_cardiovascolari"], topic="Sindrome coronarica cronica")
        self.assertFalse(_cards_share_specific_topic(a_uni, b_uni))

        a_ak = _card(cid=3, nid=3, deck="AnKing", tags=["#AK_Step2_v12::Cardiology"], topic="Tricuspid valve")
        b_ak = _card(cid=4, nid=4, deck="AnKing", tags=["#AK_Step2_v12::Cardiology"], topic="Chronic coronary syndrome")
        self.assertFalse(_cards_share_specific_topic(a_ak, b_ak))

        a_bb = _card(cid=5, nid=5, deck="Step 2", tags=["B&B::Cardiology"], topic="Aortic stenosis")
        b_bb = _card(cid=6, nid=6, deck="Step 2", tags=["B&B::Cardiology"], topic="Atrial fibrillation")
        self.assertFalse(_cards_share_specific_topic(a_bb, b_bb))

        # Specific shared leaf disease tag SHOULD still combine
        a_spec = _card(cid=7, nid=7, deck="AnKing", tags=["Cardiology::Acute_Pericarditis"], topic="Acute pericarditis")
        b_spec = _card(cid=8, nid=8, deck="AnKing", tags=["Cardiology::Acute_Pericarditis"], topic="Pericarditis ECG")
        self.assertTrue(_cards_share_specific_topic(a_spec, b_spec))

    # ------------------------------------------------------------------
    # 7. Python key_clues filtering (imaging_segni_chiave, filler, placeholders, dedup)
    # ------------------------------------------------------------------
    def test_python_key_clues_filtering_and_corpus_alignment(self):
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
        raw_clues = [
            "uomo di 54 anni",  # demographic filler -> drop
            "giunge in PS",  # arrival filler -> drop
            "terapia mirata",  # simulated anti-spoiler replacement -> drop
            "Using accessory muscles of respiration",  # aspetto_generale -> keep
            "Right lower lobe air bronchogram",  # imaging_segni_chiave -> keep
            "patient's right-sided consolidation",  # curly apostrophe normalization -> keep
            "dolore toracico",  # strict substring of longer clue -> dedupe
            "dolore toracico pleuritico",  # longer clue -> keep
            "a" * 110,  # > 95 chars -> drop
            "***Rantoli crepitanti basali destri***",  # markdown strip -> keep
        ]
        kept = _filter_and_dedupe_key_clues(
            raw_clues,
            corpus,
            lambda s: "terapia mirata" if s == "terapia mirata" else s,
        )
        # Verify anti-spoiler trigger actually rejects modified clue
        kept2 = _filter_and_dedupe_key_clues(
            raw_clues + ["furosemide"],
            corpus + " furosemide",
            lambda s: "terapia mirata" if s == "furosemide" else s,
        )
        self.assertIn("Using accessory muscles of respiration", kept)
        self.assertIn("Right lower lobe air bronchogram", kept)
        self.assertIn("patient's right-sided consolidation", kept)
        self.assertIn("dolore toracico pleuritico", kept)
        self.assertIn("Rantoli crepitanti basali destri", kept)
        self.assertNotIn("uomo di 54 anni", kept)
        self.assertNotIn("giunge in PS", kept)
        self.assertNotIn("dolore toracico", kept)
        self.assertNotIn("furosemide", kept2)
        self.assertNotIn("terapia mirata", kept2)

    def test_i18n_key_clues_empty_present_in_all_languages(self):
        for lang in ("it", "en", "es", "fr", "de"):
            s = i18n.get_qbank_ui_strings(lang)
            self.assertTrue(str(s.get("key_clues_empty") or "").strip(), f"Missing key_clues_empty for {lang}")

    # ------------------------------------------------------------------
    # 8. Node.js verification: boundaries, typography, ***, overlap, patchKeyClues, specialita kept visible
    # ------------------------------------------------------------------
    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_js_key_clues_matching_overlap_patch_and_specialty_badge_visible(self):
        self.assertIn("mark.key-clue.user-hl", QBANK_HEAD_CSS)
        js_harness = r"""
let appHtml = "";
let renderCount = 0;
const elementsBySel = {};

function makeEl(selKey) {
  const clsSet = new Set();
  const attrs = {};
  const el = {
    _html: "",
    disabled: false,
    tagName: "DIV",
    classList: {
      add(c) { clsSet.add(c); },
      remove(c) { clsSet.delete(c); },
      contains(c) { return clsSet.has(c); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    focus() {},
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
  };
  Object.defineProperty(el, "innerHTML", {
    configurable: true,
    get() { return el._html; },
    set(v) { el._html = String(v); },
  });
  elementsBySel[selKey] = el;
  return el;
}

const appEl = makeEl("#app");
Object.defineProperty(appEl, "innerHTML", {
  get() { return appHtml; },
  set(v) { appHtml = String(v); renderCount++; },
});

const selKeys = [
  '[data-focus-id="btn-key-clues"]',
  '[data-clue-field="pres"]',
  '[data-clue-field="eo"]',
  '[data-clue-field="motivo"]',
  '[data-clue-field="aspetto"]',
  '[data-clue-field="report-desc-0"]',
  '[data-clue-field="imaging-sign-0-0"]',
];
selKeys.forEach((k) => makeEl(k));

global.window = { addEventListener() {}, scrollTo() {}, getSelection() { return ""; } };
global.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  activeElement: null,
  contains() { return true; },
  getElementById(id) { return id === "app" ? appEl : null; },
  querySelector(sel) { return elementsBySel[sel] || null; },
  querySelectorAll() { return []; },
  addEventListener() {},
};
global.pycmd = function() {};
""" + QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "").replace(
            "window.ClinSymApp = {",
            "window._TestClues = { applyCluesAndHighlights: applyCluesAndHighlights, countMatchedKeyClues: countMatchedKeyClues };\n  window.ClinSymApp = {",
        ) + r"""
const TC = window._TestClues;
const App = window.ClinSymApp;

// 1. Word boundaries: "male" must NOT highlight "normale"; "asma" must NOT highlight "plasma"
const bHtml = TC.applyCluesAndHighlights(
  "Esame normale, plasma nella norma, asma bronchiale.",
  ["male", "asma"],
  true,
  [],
  "pres"
);
if (bHtml.includes("nor<mark") || bHtml.includes("pl<mark")) {
  console.error("Word boundary bug:", bHtml);
  process.exit(2);
}
if (!bHtml.includes('<mark class="key-clue">asma</mark>')) {
  console.error("Expected whole-word match for asma:", bHtml);
  process.exit(3);
}

// 2. Typographic normalization (curly apostrophe, en-dash, newline)
const tHtml = TC.applyCluesAndHighlights(
  "Patient\u2019s right\u2013sided\npain with fever.",
  ["patient's right-sided pain"],
  true,
  [],
  "pres"
);
if (!tHtml.includes('<mark class="key-clue">Patient\u2019s right\u2013sided\npain</mark>')) {
  console.error("Typography normalization bug:", tHtml);
  process.exit(4);
}

// 3. ***bold italic*** must render <strong><em>...</em></strong> with zero stray '*'
const biHtml = TC.applyCluesAndHighlights(
  "Paziente con ***dolore toracico*** acuto.",
  ["dolore toracico"],
  true,
  [],
  "pres"
);
if (!biHtml.includes("<strong><em>dolore toracico</em></strong>") || biHtml.includes("*")) {
  console.error("Bold-italic bug:", biHtml);
  process.exit(5);
}

// 4. Overlap renders combined class "key-clue user-hl"
const ovHtml = TC.applyCluesAndHighlights(
  "Patient with exertional dyspnea.",
  ["exertional dyspnea"],
  true,
  [{ field: "pres", start: 13, end: 31 }],
  "pres"
);
if (!ovHtml.includes('class="key-clue user-hl"')) {
  console.error("Overlap class bug:", ovHtml);
  process.exit(6);
}

// 5. Full render keeps specialita badge visible pre-answer & highlights aspetto_generale & shows clue count
const st = {
  ui_strings: { btn_key_clues: "Key clues", key_clues_empty: "No key clues" },
  ui_language: "en",
  is_generating: false,
  ai_status: { online: true, checking: false, model_display: "Gemini" },
  pool_stats: { total: 5, matching: 5, remaining: 4, suspended_count: 0 },
  quiz_params: { card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "en" },
  current_index: 0,
  force_summary: false,
  summary: { total_questions: 1, answered_count: 0, correct_count: 0, wrong_count: 0, revealed_count: 0, unanswered_count: 1, accuracy_pct: 0, by_specialty: [], missed_questions: [] },
  slots: [{
    index: 0,
    status: "ready",
    submitted: false,
    selected_letter: null,
    strikethrough: [],
    show_key_clues: true,
    show_attending_tip: false,
    user_highlights: [],
    tutor_chat: [],
    question: {
      specialita: "Pulmonology",
      difficolta: "Intermedio",
      _stability_tone: "green",
      _stability_label: "STABLE",
      paziente: {
        iniziali: "Mr. A.B.",
        eta: 55,
        sesso: "M",
        reparto: "ED",
        motivo_ingresso: "Shortness of breath",
        aspetto_generale: "Using accessory muscles of respiration",
      },
      parametri_vitali: { pa_sistolica: 120, pa_diastolica: 80, fc: 96, fr: 22, spo2: 93, tc: 37.0, gcs: 15 },
      vignetta_clinica: { presentazione_e_anamnesi: "Acute dyspnea.", esame_obiettivo: "Wheezing bilaterally." },
      key_clues: ["accessory muscles of respiration", "Air bronchogram"],
      esami_effettuati: [{
        titolo_esame: "Chest X-ray",
        categoria: "Imaging",
        valori_tabella: [],
        referto_descrittivo: "Technique: PA view.",
        dati_grafico: { imaging_segni_chiave: ["Air bronchogram"] },
      }],
      domanda: "Which of the following is the most likely diagnosis?",
      opzioni: [
        { letter: "A", testo: "Option A", corretta: true, spiegazione: "Ok" },
        { letter: "B", testo: "Option B", corretta: false, spiegazione: "No" },
      ],
    }
  }]
};
App.updateState(st);
if (!appHtml.includes("Pulmonology")) {
  console.error("Specialty badge must remain visible pre-answer!");
  process.exit(7);
}
if (!appHtml.includes('<div class="pb-dept">ED</div>')) {
  console.error("pb-dept should show only reparto without redundant case number:", appHtml);
  process.exit(14);
}
if (!appHtml.includes('data-clue-field="aspetto"') || !appHtml.includes('<mark class="key-clue">accessory muscles of respiration</mark>')) {
  console.error("aspetto_generale clue not highlighted:", appHtml);
  process.exit(8);
}
if (!appHtml.includes("clue-count-badge")) {
  console.error("Missing clue count badge on btn-key-clues");
  process.exit(9);
}

// 6. patchKeyClues toggles in-place WITHOUT calling renderApp again
const rendersBefore = renderCount;
App.patchKeyClues(0, false);
if (renderCount !== rendersBefore) {
  console.error("patchKeyClues triggered full renderApp()!");
  process.exit(10);
}
if (elementsBySel['[data-clue-field="aspetto"]'].innerHTML.includes("key-clue")) {
  console.error("patchKeyClues(false) did not remove clue highlight from aspetto_generale");
  process.exit(11);
}
if (elementsBySel['[data-clue-field="imaging-sign-0-0"]'].innerHTML.includes("key-clue")) {
  console.error("patchKeyClues(false) did not remove clue highlight from imaging sign");
  process.exit(12);
}

// 7. 0 matched clues disables btn-key-clues
st.slots[0].question.key_clues = ["nonexistent hallucinated clue"];
st.slots[0].show_key_clues = true;
App.updateState(st);
if (!/data-focus-id="btn-key-clues"[^>]*disabled/.test(appHtml)) {
  console.error("btn-key-clues should be disabled when 0 clues match!");
  process.exit(13);
}
"""
        proc = subprocess.run(["node", "-"], input=js_harness, capture_output=True, text=True, timeout=5.0)
        self.assertEqual(proc.returncode, 0, f"JS audit test failed:\n{proc.stderr}\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
