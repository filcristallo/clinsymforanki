"""
TDD regression suite for Batch 1 (Sessione 3) remaining ALTO audit findings:
- AUD-015: WCAG 2.1 Level A keyboard & focus management in QBank WebView SPA
- AUD-016: WCAG 2.1 Level A/AA ARIA semantics, non-color indicators, non-nested controls, lang, live regions, landmarks
- AUD-018: DEFAULT_LANGUAGE = "en" and 5-language localization of hardcoded IT/EN strings + English config.md
- AUD-020: Complete verbatim GNU AGPL-3.0 license text in LICENSE and clinsym_for_anki/LICENSE
- AUD-024: .gitignore, removal of tracked generated/binary/runtime files, and GitHub Actions CI workflow
"""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

from clinsym_for_anki.core import i18n
from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.document_parser import parse_document
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from clinsym_for_anki.core.ssm_generator import finalize_ssm_options
from clinsym_for_anki.ui.qbank_template import QBANK_BODY_HTML, QBANK_SCRIPT_JS


ROOT = Path(__file__).resolve().parent.parent


class TestBatch1AuditFixesPart3(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_aud015_zoomable_images_lightbox_focus_trap_and_render_focus_restore(self):
        # 1. QBANK_BODY_HTML #imgLightbox must carry aria-labelledby="lightboxCap"
        self.assertIn('id="imgLightbox"', QBANK_BODY_HTML)
        self.assertIn('aria-labelledby="lightboxCap"', QBANK_BODY_HTML)

        # 2. Exercise rendering, lightbox open/Tab focus trap/close, and renderApp focus restoration in Node
        js_harness = r"""
let appHtml = "";
let keydownListeners = [];
let restoredFocusCalled = false;

function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "",
    tagName: "DIV",
    disabled: false,
    inert: false,
    innerHTML: "",
    textContent: "",
    value: "",
    style: {},
    focusedCount: 0,
    classList: {
      add(...cs) { cs.forEach((c) => classes.add(c)); },
      remove(...cs) { cs.forEach((c) => classes.delete(c)); },
      contains(c) { return classes.has(c); },
      toggle(c, f) { if (f === undefined ? !classes.has(c) : f) classes.add(c); else classes.delete(c); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    focus() { this.focusedCount += 1; document.activeElement = this; },
    scrollTop: 0,
    scrollHeight: 0,
  };
}

const appEl = makeEl("app");
const lbEl = makeEl("imgLightbox");
const lbImg = makeEl("lightboxImg");
const lbCap = makeEl("lightboxCap");
const lbClose = makeEl("lightboxClose");
lbClose.tagName = "BUTTON";

const triggerBtn = makeEl("triggerImgBtn");
triggerBtn.tagName = "BUTTON";
triggerBtn.setAttribute("data-focus-id", "trigger-img");

const keyCluesBtnAfterRender = makeEl("");
keyCluesBtnAfterRender.tagName = "BUTTON";
keyCluesBtnAfterRender.setAttribute("data-focus-id", "btn-key-clues");
keyCluesBtnAfterRender.focus = function() {
  restoredFocusCalled = true;
  document.activeElement = this;
};

lbEl.querySelector = function(sel) {
  if (sel === ".lightbox-close") return lbClose;
  return null;
};
lbEl.querySelectorAll = function(sel) {
  if (sel && sel.includes("button")) return [lbClose];
  return [];
};

Object.defineProperty(appEl, "innerHTML", {
  get() { return appHtml; },
  set(v) { appHtml = String(v); },
});
appEl.querySelector = function(sel) {
  if (sel === '[data-focus-id="btn-key-clues"]') return keyCluesBtnAfterRender;
  return null;
};
appEl.querySelectorAll = function() { return []; };

global.window = { addEventListener() {}, scrollTo() {}, getSelection() { return ""; } };
global.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  activeElement: triggerBtn,
  contains(node) { return node === triggerBtn || node === lbClose || node === keyCluesBtnAfterRender; },
  getElementById(id) {
    if (id === "app") return appEl;
    if (id === "imgLightbox") return lbEl;
    if (id === "lightboxImg") return lbImg;
    if (id === "lightboxCap") return lbCap;
    return null;
  },
  querySelector(sel) {
    if (sel === "#imgLightbox .lightbox-close") return lbClose;
    if (sel === '[data-focus-id="btn-key-clues"]') return keyCluesBtnAfterRender;
    return null;
  },
  querySelectorAll() { return []; },
  addEventListener(ev, fn) { if (ev === "keydown") keydownListeners.push(fn); },
};
global.pycmd = function() {};
""" + QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "") + r"""
const ClinSymApp = window.ClinSymApp;
const sampleState = {
  ui_strings: { click_zoom: "click to enlarge", close_image: "Close image" },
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
    show_key_clues: false,
    show_attending_tip: false,
    user_highlights: [],
    tutor_chat: [],
    question: {
      specialita: "Cardiology",
      difficolta: "Intermedio",
      _stability_tone: "green",
      _stability_label: "STABLE",
      paziente: { iniziali: "Mr. A. B.", eta: 64, sesso: "M", reparto: "ED", motivo_ingresso: "Dyspnea" },
      parametri_vitali: { pa_sistolica: 120, pa_diastolica: 80, fc: 75, fr: 16, spo2: 98, tc: 36.8, gcs: 15 },
      vignetta_clinica: { presentazione_e_anamnesi: "Vignette.", esame_obiettivo: "Exam." },
      physical_exam_media: [
        { _data_uri: "data:image/png;base64,iVBORw0KGgo=", caption_neutral: "Rash finding", source_name: "Wikimedia", license_name: "CC BY 4.0" }
      ],
      esami_effettuati: [
        {
          titolo_esame: "ABG + CXR",
          unita_operativa: "Radiology",
          _ega_svg_uri: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
          _media_gallery: [
            { uri: "data:image/png;base64,iVBORw0KGgo=", caption_neutral: "CXR PA", source_name: "Wikimedia", license_name: "CC BY-SA 4.0" }
          ],
          valori_tabella: [],
          referto_descrittivo: "Cardiomegaly."
        }
      ],
      domanda: "Next step?",
      opzioni: [
        { letter: "A", testo: "Option A", corretta: true, spiegazione: "Ok" },
        { letter: "B", testo: "Option B", corretta: false, spiegazione: "No" }
      ],
    }
  }]
};

ClinSymApp.updateState(sampleState);

// A. Zero <img ... onclick=...> in rendered HTML; all 3 zoomable images wrapped in <button type="button" class="img-zoom-btn" ... aria-label="...">
if (/<img\b[^>]*\bonclick=/i.test(appHtml)) {
  console.error("AUD-015 failed: found <img onclick=...> instead of <button>");
  process.exit(2);
}
const zoomBtns = appHtml.match(/<button\s+type="button"\s+class="img-zoom-btn"[^>]*aria-label="[^"]+"[^>]*>/g) || [];
if (zoomBtns.length < 3) {
  console.error("AUD-015 failed: expected >= 3 accessible .img-zoom-btn buttons, got", zoomBtns.length);
  process.exit(3);
}

// B. openLightbox sets inert + aria-hidden on #app, traps Tab/Shift+Tab, and closeLightbox restores #app & trigger focus
document.activeElement = triggerBtn;
ClinSymApp.openLightbox("data:image/png;base64,iVBORw0KGgo=", "CXR PA");
if (appEl.inert !== true || appEl.getAttribute("aria-hidden") !== "true") {
  console.error("AUD-015 failed: #app not marked inert/aria-hidden on openLightbox", { inert: appEl.inert, ah: appEl.getAttribute("aria-hidden") });
  process.exit(4);
}
let tabPrevented = false;
let shiftTabPrevented = false;
keydownListeners.forEach((fn) => fn({ key: "Tab", shiftKey: false, target: lbClose, preventDefault() { tabPrevented = true; } }));
keydownListeners.forEach((fn) => fn({ key: "Tab", shiftKey: true, target: lbClose, preventDefault() { shiftTabPrevented = true; } }));
if (!tabPrevented || !shiftTabPrevented) {
  console.error("AUD-015 failed: Lightbox did not trap Tab / Shift+Tab", { tabPrevented, shiftTabPrevented });
  process.exit(5);
}
ClinSymApp.closeLightbox();
if (appEl.inert !== false || appEl.getAttribute("aria-hidden") !== null || document.activeElement !== triggerBtn) {
  console.error("AUD-015 failed: closeLightbox did not restore #app inert/aria-hidden or trigger focus");
  process.exit(6);
}

// C. renderApp() restores focus via data-focus-id across re-render
const prevKeyClues = makeEl("");
prevKeyClues.setAttribute("data-focus-id", "btn-key-clues");
document.activeElement = prevKeyClues;
restoredFocusCalled = false;
ClinSymApp.updateState(sampleState);
if (!restoredFocusCalled) {
  console.error("AUD-015 failed: renderApp did not restore focus via data-focus-id");
  process.exit(7);
}
"""
        proc = subprocess.run(["node", "-"], input=js_harness, capture_output=True, text=True, timeout=5.0)
        self.assertEqual(proc.returncode, 0, f"AUD-015 failed: {proc.stderr}")

    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_aud016_aria_semantics_q_pills_non_nested_strike_lang_live_regions_landmarks(self):
        # 1. All new accessibility i18n keys must exist and be non-empty across all 5 languages
        required_keys = (
            "aria_q_rail",
            "aria_options_group",
            "aria_strike_opt",
            "aria_status_correct",
            "aria_status_wrong",
            "aria_status_revealed",
            "aria_status_generating",
            "aria_status_error",
            "aria_status_pending",
        )
        for lang_code in ("it", "en", "es", "fr", "de"):
            s_map = i18n.get_qbank_ui_strings(lang_code)
            for k in required_keys:
                self.assertTrue(str(s_map.get(k) or "").strip(), f"Missing {k} for lang={lang_code}")

        # 2. Verify ARIA semantics, landmarks, non-color badges, non-nested strike buttons, lang & live regions in Node
        js_harness = r"""
let appHtml = "";
function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "",
    disabled: false,
    innerHTML: "",
    textContent: "",
    value: "",
    style: {},
    classList: {
      add(...cs) { cs.forEach((c) => classes.add(c)); },
      remove(...cs) { cs.forEach((c) => classes.delete(c)); },
      contains(c) { return classes.has(c); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    focus() {},
  };
}
const htmlEl = makeEl("html");
const appEl = makeEl("app");
Object.defineProperty(appEl, "innerHTML", {
  get() { return appHtml; },
  set(v) { appHtml = String(v); },
});

// Trackable option & strike elements for patchOptionState check
const optA = makeEl("optA"); optA.setAttribute("data-letter", "A");
const optB = makeEl("optB"); optB.setAttribute("data-letter", "B");
const rowA = makeEl("rowA"); optA.closest = (s) => s === ".opt-row" ? rowA : null;
const rowB = makeEl("rowB"); optB.closest = (s) => s === ".opt-row" ? rowB : null;
const strikeA = makeEl("strikeA"); strikeA.setAttribute("data-letter", "A");
const strikeB = makeEl("strikeB"); strikeB.setAttribute("data-letter", "B");

global.window = { addEventListener() {}, scrollTo() {}, getSelection() { return ""; } };
global.document = {
  body: makeEl("body"),
  documentElement: htmlEl,
  activeElement: null,
  getElementById(id) { return id === "app" ? appEl : makeEl(id); },
  querySelector() { return null; },
  querySelectorAll(sel) {
    if (sel === ".opt-item[data-letter]") return [optA, optB];
    if (sel === ".strike-btn[data-letter]") return [strikeA, strikeB];
    return [];
  },
  addEventListener() {},
};
global.pycmd = function() {};
""" + QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "") + r"""
const ClinSymApp = window.ClinSymApp;
const frStrings = {
  aria_q_rail: "Navigation des questions",
  aria_options_group: "Options de réponse",
  aria_strike_opt: "Barrer l'option",
  aria_status_correct: "Correcte",
  aria_status_wrong: "Incorrecte",
  aria_status_revealed: "Solution consultée",
  aria_status_generating: "En génération",
  aria_status_error: "Erreur",
  aria_status_pending: "En attente",
  tutor_placeholder: "Posez une question au Tuteur",
};
const baseQ = {
  specialita: "Kardiologie",
  difficolta: "Intermedio",
  _stability_tone: "green",
  _stability_label: "STABIL",
  paziente: { iniziali: "Hr. K.", eta: 55, sesso: "M", reparto: "ZNA", motivo_ingresso: "Brustschmerz" },
  parametri_vitali: { pa_sistolica: 120, pa_diastolica: 80, fc: 75, fr: 16, spo2: 98, tc: 36.8, gcs: 15 },
  vignetta_clinica: { presentazione_e_anamnesi: "Anamnese.", esame_obiettivo: "Befund." },
  esami_effettuati: [],
  domanda: "Welche Diagnose?",
  correct_letter: "A",
  correct_text: "Option A",
  opzioni: [
    { letter: "A", testo: "Option A", corretta: true, spiegazione: "Richtig" },
    { letter: "B", testo: "Option B", corretta: false, spiegazione: "Falsch" }
  ],
};

// Render unsubmitted question with multiple slot statuses
ClinSymApp.updateState({
  ui_strings: frStrings,
  ui_language: "fr",
  question_language_resolved: "de",
  is_generating: false,
  ai_status: { online: true, checking: false, model_display: "Gemini" },
  pool_stats: { total: 5, matching: 5, remaining: 4, suspended_count: 0 },
  quiz_params: { card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "de" },
  current_index: 2,
  force_summary: false,
  summary: { total_questions: 4, answered_count: 2, correct_count: 1, wrong_count: 1, revealed_count: 0, unanswered_count: 2, accuracy_pct: 50, by_specialty: [], missed_questions: [] },
  slots: [
    { index: 0, status: "ready", submitted: true, is_correct: true, revealed_without_answer: false },
    { index: 1, status: "ready", submitted: true, is_correct: false, revealed_without_answer: false },
    { index: 2, status: "ready", submitted: false, selected_letter: "A", strikethrough: ["B"], show_key_clues: false, show_attending_tip: false, user_highlights: [], tutor_chat: [], question: baseQ },
    { index: 3, status: "error", submitted: false, error_message: "Timeout" }
  ]
});

// 1. lang attributes
if (htmlEl.getAttribute("lang") !== "fr") {
  console.error("AUD-016 failed: documentElement lang expected 'fr', got", htmlEl.getAttribute("lang"));
  process.exit(2);
}
if (!/<article[^>]*class="case-article"[^>]*lang="de"/.test(appHtml)) {
  console.error("AUD-016 failed: missing lang='de' on case container when question_language !== ui_language");
  process.exit(3);
}

// 2. Semantic landmarks
for (const tag of ["<header", "<nav", "<main", "<footer"]) {
  if (!appHtml.includes(tag)) {
    console.error("AUD-016 failed: missing semantic landmark", tag);
    process.exit(4);
  }
}

// 3. q-pill non-color indicators + aria-label + aria-current="step"
if (!/class="q-pill correct"[^>]*aria-label="[^"]+"[^>]*>[\s\S]*?✓[\s\S]*?<\/button>/.test(appHtml)) {
  console.error("AUD-016 failed: .q-pill.correct missing ✓ or aria-label");
  process.exit(5);
}
if (!/class="q-pill wrong"[^>]*aria-label="[^"]+"[^>]*>[\s\S]*?✗[\s\S]*?<\/button>/.test(appHtml)) {
  console.error("AUD-016 failed: .q-pill.wrong missing ✗ or aria-label");
  process.exit(6);
}
if (!/class="q-pill current"[^>]*aria-current="step"/.test(appHtml)) {
  console.error("AUD-016 failed: active .q-pill missing aria-current='step'");
  process.exit(7);
}

// 4. Radiogroup + non-nested strike button as sibling inside .opt-row + localized aria-label/aria-pressed
if (!/<div class="opt-list" role="radiogroup" aria-label="[^"]+">/.test(appHtml)) {
  console.error("AUD-016 failed: .opt-list missing role='radiogroup' or aria-label");
  process.exit(8);
}
if (!/class="opt-item selected"[^>]*role="radio"[^>]*aria-checked="true"/.test(appHtml)) {
  console.error("AUD-016 failed: selected .opt-item missing role='radio' aria-checked='true'");
  process.exit(9);
}
// Ensure strike-btn is NOT nested inside .opt-item (opt-item closes before <button ... class="strike-btn")
const optRowMatches = appHtml.match(/<div class="opt-row[^"]*">[\s\S]*?<\/button><\/div>/g) || [];
if (optRowMatches.length !== 2) {
  console.error("AUD-016 failed: expected 2 .opt-row wrappers with sibling .strike-btn, got", optRowMatches.length);
  process.exit(10);
}
if (!/class="strike-btn"[^>]*aria-label="Barrer l&#39;option B"[^>]*aria-pressed="true"/.test(appHtml)) {
  console.error("AUD-016 failed: .strike-btn missing localized aria-label or aria-pressed='true'");
  process.exit(11);
}

// 5. patchOptionState updates aria-checked and aria-pressed
ClinSymApp.patchOptionState(2, "B", ["A"]);
if (optA.getAttribute("aria-checked") !== "false" || optB.getAttribute("aria-checked") !== "true") {
  console.error("AUD-016 failed: patchOptionState did not update aria-checked");
  process.exit(12);
}
if (strikeA.getAttribute("aria-pressed") !== "true" || strikeB.getAttribute("aria-pressed") !== "false") {
  console.error("AUD-016 failed: patchOptionState did not update aria-pressed on strike-btn");
  process.exit(13);
}

// 6. aria-expanded on Parameters button
if (!/onclick="ClinSymApp\.toggleParams\(\)"[^>]*aria-expanded="(?:true|false)"/.test(appHtml) &&
    !/aria-expanded="(?:true|false)"[^>]*onclick="ClinSymApp\.toggleParams\(\)"/.test(appHtml)) {
  console.error("AUD-016 failed: Parameters toggle button missing aria-expanded");
  process.exit(14);
}

// 7. Submitted state live regions + tutor input aria-label
ClinSymApp.updateState({
  ui_strings: frStrings,
  ui_language: "fr",
  question_language_resolved: "fr",
  is_generating: false,
  ai_status: { online: true, checking: false, model_display: "Gemini" },
  pool_stats: { total: 5, matching: 5, remaining: 4, suspended_count: 0 },
  quiz_params: { card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "auto" },
  current_index: 0,
  force_summary: false,
  summary: { total_questions: 1, answered_count: 1, correct_count: 1, wrong_count: 0, revealed_count: 0, unanswered_count: 0, accuracy_pct: 100, by_specialty: [], missed_questions: [] },
  slots: [{
    index: 0, status: "ready", submitted: true, selected_letter: "A", is_correct: true, revealed_without_answer: false,
    strikethrough: [], show_key_clues: false, show_attending_tip: false, user_highlights: [], tutor_chat: [], question: baseQ
  }]
});
if (!/class="result-banner ok"[^>]*role="status"[^>]*aria-live="polite"/.test(appHtml)) {
  console.error("AUD-016 failed: .result-banner missing role='status' aria-live='polite'");
  process.exit(15);
}
if (!/id="tutorChatLog"[^>]*role="log"[^>]*aria-live="polite"/.test(appHtml)) {
  console.error("AUD-016 failed: #tutorChatLog missing role='log' aria-live='polite'");
  process.exit(16);
}
if (!/id="tutorChatInput"[^>]*aria-label="Posez une question au Tuteur"/.test(appHtml)) {
  console.error("AUD-016 failed: #tutorChatInput missing aria-label");
  process.exit(17);
}

// 8. Error & Generating live regions
ClinSymApp.updateState({
  ui_strings: frStrings, ui_language: "fr", is_generating: true,
  ai_status: { online: true, checking: false }, pool_stats: { total: 1, matching: 1, remaining: 1 },
  quiz_params: {}, current_index: 0, slots: [{ index: 0, status: "generating", status_message: "Wait..." }]
});
if (!/class="center-state"[^>]*role="status"[^>]*aria-live="polite"/.test(appHtml)) {
  console.error("AUD-016 failed: generating state missing role='status' aria-live='polite'");
  process.exit(18);
}

ClinSymApp.updateState({
  ui_strings: frStrings, ui_language: "fr", is_generating: false,
  ai_status: { online: true, checking: false }, pool_stats: { total: 1, matching: 1, remaining: 1 },
  quiz_params: {}, current_index: 0, slots: [{ index: 0, status: "error", error_message: "Boom" }]
});
if (!/class="center-state"[^>]*role="alert"/.test(appHtml)) {
  console.error("AUD-016 failed: error state missing role='alert'");
  process.exit(19);
}
"""
        proc = subprocess.run(["node", "-"], input=js_harness, capture_output=True, text=True, timeout=5.0)
        self.assertEqual(proc.returncode, 0, f"AUD-016 failed: {proc.stderr}")

    def test_aud018_default_language_en_and_full_5_lang_localization(self):
        # 1. DEFAULT_LANGUAGE must be "en" and unknown/auto codes must fall back to "en"
        self.assertEqual(i18n.DEFAULT_LANGUAGE, "en")
        self.assertEqual(i18n.normalize_lang("auto"), "en")
        self.assertEqual(i18n.normalize_lang("ja"), "en")
        self.assertEqual(i18n.resolve_question_language("auto", "auto"), "en")

        # 2. finalize_ssm_options localized across ES, FR, DE (not English fallback)
        opts_en = finalize_ssm_options([], fallback_answer="", seed=42, lang="en")
        en_texts = {o["testo"] for o in opts_en}
        en_expls = {o["spiegazione"] for o in opts_en}
        for code in ("es", "fr", "de", "it"):
            opts = finalize_ssm_options([], fallback_answer="", seed=42, lang=code)
            self.assertEqual(len(opts), 5)
            self.assertTrue(
                {o["testo"] for o in opts}.isdisjoint(en_texts),
                f"finalize_ssm_options(lang={code!r}) leaked English fallback option titles",
            )
            self.assertTrue(
                {o["spiegazione"] for o in opts}.isdisjoint(en_expls),
                f"finalize_ssm_options(lang={code!r}) leaked English fallback rationales",
            )

        # 3. document_parser error messages localized by lang
        with self.assertRaises(ValueError) as cm_de:
            parse_document("bad.xyz", b"abc", lang="de")
        self.assertNotIn("Formato file non supportato", str(cm_de.exception))
        self.assertIn("nicht unterstütz", str(cm_de.exception).lower())

        with self.assertRaises(ValueError) as cm_fr:
            parse_document("enc.pdf", b"%PDF-1.4\n/Encrypt /Standard\n", lang="fr")
        self.assertNotIn("protetto da password", str(cm_fr.exception))
        self.assertIn("mot de passe", str(cm_fr.exception).lower())

        # 4. rag_engine.index_file status callbacks localized by lang
        with tempfile.TemporaryDirectory() as tmp:
            rag = LocalRAGEngine(llm_client=LLMClient(), cache_dir=Path(tmp))
            md_bytes = (
                b"# Cardiology\nHeart failure management with ACEi, beta-blockers, MRA, SGLT2i and NT-proBNP.\n\n" * 6
            )
            msgs_en: list[str] = []
            rag.index_file(
                "guide.md",
                md_bytes,
                embed_model="bm25_only",
                status_callback=lambda _f, m: msgs_en.append(m),
                lang="en",
            )
            joined_en = " | ".join(msgs_en)
            self.assertTrue(msgs_en)
            for it_word in ("Lettura", "Indicizzato", "sezioni"):
                self.assertNotIn(it_word, joined_en, f"Italian word {it_word!r} leaked in EN RAG status: {joined_en}")

            msgs_de: list[str] = []
            rag.index_file(
                "guide2.md",
                md_bytes + b"\nExtra German test note.",
                embed_model="bm25_only",
                status_callback=lambda _f, m: msgs_de.append(m),
                lang="de",
            )
            joined_de = " | ".join(msgs_de)
            self.assertNotIn("Lettura", joined_de)
            self.assertNotIn("Indicizzato", joined_de)
            self.assertTrue(
                any(w in joined_de for w in ("Seiten", "Indiziert", "Abschnitte", "Cache")),
                f"Expected German RAG progress messages, got: {joined_de}",
            )

        # 5. QBankSession multi-deck titles and compute_summary fallbacks localized in all 5 languages
        c1 = ExtractedCard(
            cid=1, nid=10, deck_name="DeckA", model_name="Basic", tags=[],
            front_text="Q1", back_text="A1", full_text="Q1 A1", topic_hint="Cardio",
        )
        c2 = ExtractedCard(
            cid=2, nid=20, deck_name="DeckB", model_name="Basic", tags=[],
            front_text="Q2", back_text="A2", full_text="Q2 A2", topic_hint="Pulmo",
        )
        expected_titles = {
            "it": "2 mazzi",
            "en": "2 decks",
            "es": "2 mazos",
            "fr": "2 paquets",
            "de": "2 Stapel",
        }
        for code, expected_sub in expected_titles.items():
            sess = QBankSession.create_from_cards([c1, c2], settings={"ui_language": code})
            self.assertIn(expected_sub, sess.title, f"Unexpected multi-deck title for lang={code}: {sess.title!r}")

        sess_de = QBankSession.create_from_cards([c1, c2], settings={"ui_language": "de"})
        sess_de.slots.append(
            SessionQuestionSlot(
                index=0,
                status="ready",
                question={"correct_letter": "A", "correct_text": "Opt A", "opzioni": [{"letter": "A", "corretta": True}]},
                selected_letter="B",
                submitted=True,
                is_correct=False,
            )
        )
        summary_de = sess_de.compute_summary(lang="de")
        self.assertEqual(summary_de["by_specialty"][0]["specialty"], "Klinische Medizin")
        self.assertIn("Fall #1", summary_de["missed_questions"][0]["title"])

        # 6. LLMClient user-facing errors localized by ui_language
        llm_es = LLMClient()
        llm_es.configure_from_settings({"ui_language": "es", "gemini_api_key": ""})
        st_es = llm_es.check_status()
        self.assertFalse(st_es["online"])
        self.assertIn("clave", str(st_es["error"]).lower())
        with self.assertRaises(RuntimeError) as cm_emb_es:
            llm_es.embed_texts(["test"])
        self.assertIn("clave", str(cm_emb_es.exception).lower())

        # 7. clinsym_for_anki/config.md translated to English
        cfg_md = (ROOT / "clinsym_for_anki" / "config.md").read_text(encoding="utf-8")
        self.assertIn("Configuration", cfg_md)
        self.assertIn("Main parameters", cfg_md)
        self.assertNotIn("Configurazione", cfg_md)
        self.assertNotIn("Parametri principali", cfg_md)

    def test_aud020_full_gnu_agpl3_license_in_root_and_addon(self):
        root_lic = ROOT / "LICENSE"
        addon_lic = ROOT / "clinsym_for_anki" / "LICENSE"
        root_txt = root_lic.read_text(encoding="utf-8")
        addon_txt = addon_lic.read_text(encoding="utf-8")
        self.assertEqual(root_txt, addon_txt, "Root LICENSE and clinsym_for_anki/LICENSE must be identical")
        self.assertGreaterEqual(len(root_txt.splitlines()), 650, "LICENSE is missing the full GNU AGPL-3.0 text")
        self.assertGreaterEqual(len(root_txt.encode("utf-8")), 34000, "LICENSE byte length too short for full AGPL-3.0")
        for marker in (
            "GNU AFFERO GENERAL PUBLIC LICENSE",
            "Version 3, 19 November 2007",
            "TERMS AND CONDITIONS",
            "13. Remote Network Interaction",
            "END OF TERMS AND CONDITIONS",
            "AGPL-3.0-or-later",
            "https://github.com/filcristallo/clinsymforanki",
            "MEDICAL / EDUCATIONAL DISCLAIMER",
        ):
            self.assertIn(marker, root_txt, f"Missing expected LICENSE marker: {marker!r}")

    def test_aud024_gitignore_untracked_artifacts_and_ci_workflow(self):
        # 1. .gitignore exists and ignores generated/runtime/secret files without ignoring legit project files
        gitignore = ROOT / ".gitignore"
        self.assertTrue(gitignore.is_file(), "Missing root .gitignore")

        must_ignore = [
            "__pycache__/x.pyc",
            "clinsym_for_anki/core/__pycache__/i18n.cpython-311.pyc",
            ".DS_Store",
            "clinsym_for_anki/.DS_Store",
            "ClinSym_for_Anki.ankiaddon",
            "clinsym_for_anki/user_files/settings.json",
            "clinsym_for_anki/user_files/session_history.json",
            "meta.json",
            ".env",
            "secret.key",
            "cert.pem",
        ]
        for rel_p in must_ignore:
            proc = subprocess.run(
                ["git", "check-ignore", "--no-index", "-q", rel_p],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertEqual(proc.returncode, 0, f".gitignore must ignore {rel_p!r}")

        must_not_ignore = [
            "clinsym_for_anki/user_files/.gitkeep",
            "clinsym_for_anki/config.json",
            "README.md",
        ]
        for rel_p in must_not_ignore:
            proc = subprocess.run(
                ["git", "check-ignore", "--no-index", "-q", rel_p],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            self.assertNotEqual(proc.returncode, 0, f".gitignore must NOT ignore {rel_p!r}")

        # 2. No generated/binary/runtime artifacts tracked in git ls-files
        ls_proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=True,
        )
        tracked = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
        bad_tracked = [
            f
            for f in tracked
            if f.endswith(".pyc")
            or f.endswith(".DS_Store")
            or f.endswith(".ankiaddon")
            or f == "clinsym_for_anki/user_files/session_history.json"
        ]
        self.assertEqual(bad_tracked, [], f"Generated/binary/runtime files still tracked in git: {bad_tracked}")

        # 3. GitHub Actions CI workflow exists and checks unittest, build_addon, and repo hygiene
        ci_path = ROOT / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file(), "Missing .github/workflows/ci.yml")
        ci_txt = ci_path.read_text(encoding="utf-8")
        self.assertIn("unittest", ci_txt)
        self.assertIn("scripts/build_addon.py", ci_txt)
        self.assertIn(".pyc", ci_txt)
        self.assertIn(".DS_Store", ci_txt)

        # 4. GATE-R1-001: Execute the exact Verify repository hygiene snippet from ci.yml
        m_hygiene = re.search(
            r"name:\s*Verify repository hygiene\s+run:\s*\|\s+python\s+-B\s+-c\s+\"(.*?)\"",
            ci_txt,
            re.DOTALL,
        )
        self.assertIsNotNone(m_hygiene, "Could not extract Verify repository hygiene script from ci.yml")
        hygiene_script = textwrap.dedent(m_hygiene.group(1)).strip()

        real_proc = subprocess.run(
            [sys.executable, "-B", "-c", hygiene_script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        self.assertEqual(
            real_proc.returncode,
            0,
            f"CI Verify repository hygiene failed on tracked repo files:\nSTDOUT: {real_proc.stdout}\nSTDERR: {real_proc.stderr}",
        )
        self.assertIn("Repository hygiene OK", real_proc.stdout)

        def _run_hygiene_with_mocked_tracked(files_list: list[str]) -> subprocess.CompletedProcess:
            wrapper = (
                "import subprocess\n"
                f"_FAKE = {files_list!r}\n"
                "subprocess.check_output = lambda *a, **kw: '\\n'.join(_FAKE) + '\\n'\n"
                f"exec({hygiene_script!r}, {{}})\n"
            )
            return subprocess.run(
                [sys.executable, "-B", "-c", wrapper],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=10.0,
            )

        allowed_proc = _run_hygiene_with_mocked_tracked(
            [".vscode/settings.json", "clinsym_for_anki/user_files/.gitkeep", "README.md"]
        )
        self.assertEqual(
            allowed_proc.returncode,
            0,
            f"CI hygiene must allow .vscode/settings.json and user_files/.gitkeep: {allowed_proc.stderr}",
        )

        for forbidden_path in (
            "clinsym_for_anki/user_files/settings.json",
            "clinsym_for_anki/settings.json",
            "settings.json",
            "clinsym_for_anki/user_files/session_history.json",
            "clinsym_for_anki/meta.json",
        ):
            bad_proc = _run_hygiene_with_mocked_tracked([".vscode/settings.json", forbidden_path])
            self.assertNotEqual(
                bad_proc.returncode,
                0,
                f"CI hygiene MUST reject forbidden tracked path {forbidden_path!r}",
            )


if __name__ == "__main__":
    unittest.main()
