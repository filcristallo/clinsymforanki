"""Behavioral Node.js tests for the QBank frontend JavaScript (qbank_template.py)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from clinsym_for_anki.core import i18n
from clinsym_for_anki.ui.qbank_template import (
    QBANK_BODY_HTML,
    build_initial_qbank_bootstrap_js,
    encode_safe_js_json,
)
from tests._helpers import get_qbank_js_clean, requires_node, run_node


def _dom_preamble(*, with_hooks: tuple[str, ...] = ()) -> str:
    """Build a minimal Node.js DOM shim + full QBANK_SCRIPT_JS with optional internal hooks."""
    js = get_qbank_js_clean()
    if with_hooks:
        hook_entries = ", ".join(f"{name}: {name}" for name in with_hooks)
        hook_stmt = f"  window.__H = {{ {hook_entries}, setStrings: function(s){{ STRINGS = s; }} }};\n  window.ClinSymApp = {{"
        assert "  window.ClinSymApp = {" in js
        js = js.replace("  window.ClinSymApp = {", hook_stmt, 1)

    return r"""
let appHtml = "";
let innerHtmlSetCount = 0;
let cmds = [];
let keydownListeners = [];

function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "",
    tagName: "DIV",
    disabled: false,
    inert: false,
    title: "",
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
    closest() { return null; },
    focus() { this.focusedCount += 1; document.activeElement = this; },
    scrollTop: 0,
    scrollHeight: 0,
  };
}

const htmlEl = makeEl("html");
const bodyEl = makeEl("body");
const appEl = makeEl("app");
const lbEl = makeEl("imgLightbox");
const lbImg = makeEl("lightboxImg");
const lbCap = makeEl("lightboxCap");
const lbClose = makeEl("lightboxClose");
lbClose.tagName = "BUTTON";
lbEl.querySelector = (s) => (s === ".lightbox-close" ? lbClose : null);
lbEl.querySelectorAll = (s) => (s && s.includes("button") ? [lbClose] : []);

Object.defineProperty(appEl, "innerHTML", {
  get() { return appHtml; },
  set(v) { innerHtmlSetCount += 1; appHtml = String(v); },
});

const byId = { app: appEl, imgLightbox: lbEl, lightboxImg: lbImg, lightboxCap: lbCap };
global.window = {
  addEventListener(ev, fn) { if (ev === "keydown") keydownListeners.push(fn); },
  scrollTo() {},
  getSelection() { return ""; },
};
global.document = {
  body: bodyEl,
  documentElement: htmlEl,
  activeElement: null,
  contains() { return true; },
  getElementById(id) { return byId[id] || null; },
  querySelector(sel) {
    if (sel === "#imgLightbox .lightbox-close") return lbClose;
    return null;
  },
  querySelectorAll() { return []; },
  addEventListener(ev, fn) { if (ev === "keydown") keydownListeners.push(fn); },
};
global.pycmd = function(c) { cmds.push(String(c)); };
""" + js + "\nglobal.ClinSymApp = window.ClinSymApp;\n"


@requires_node
class TestQBankFrontendJs(unittest.TestCase):
    """Node.js behavioral tests for QBANK_SCRIPT_JS rendering, security, accessibility, and shortcuts."""

    def test_js_syntax_valid_and_safe_bootstrap_encoding(self):
        js = get_qbank_js_clean().strip()
        with tempfile.TemporaryDirectory() as td:
            js_path = Path(td) / "qbank.js"
            js_path.write_text(js, encoding="utf-8")
            proc = subprocess.run(
                ["node", "--check", str(js_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
            )
            self.assertEqual(proc.returncode, 0, f"JS syntax error: {proc.stderr}")

        enc = encode_safe_js_json({"txt": "</script><!--\u2028\u2029&>"})
        for bad in ("</script>", "<!--", "\u2028", "\u2029"):
            self.assertNotIn(bad, enc)

        boot = build_initial_qbank_bootstrap_js({"title": "Test </script> Safe", "is_dark": True})
        self.assertNotIn("</script> Safe", boot)
        self.assertIn("imgLightbox", QBANK_BODY_HTML)

        # Execute bootstrap JS directly in Node and confirm updateState + notifyReady are invoked
        boot_inner = boot.replace("<script>", "").replace("</script>", "")
        out = run_node(
            "let gotState = null, readyCalled = false;\n"
            "global.window = { ClinSymApp: { updateState(s){ gotState = s; }, notifyReady(){ readyCalled = true; } } };\n"
            "global.document = { readyState: 'complete', addEventListener(){} };\n"
            + boot_inner
            + "\nconsole.log(JSON.stringify({ title: gotState && gotState.title, ready: readyCalled }));\n"
        )
        res = json.loads(out)
        self.assertEqual(res["title"], "Test </script> Safe")
        self.assertTrue(res["ready"])

    def test_markdown_unicode_whitespace_no_hang_latex_and_phishing_link_whitelist(self):
        js = (
            _dom_preamble(with_hooks=("renderMarkdown", "renderInlineMarkdown", "formatChatText"))
            + r"""
const H = window.__H;
// 1. Unicode whitespace before list item must finish immediately (AUD-001)
const nbspMd = "\u00A0- Primo elemento\n\u2003* Secondo elemento\n\u30001. Terzo";
const renderedList = H.renderMarkdown(nbspMd);
if (!renderedList.includes("Primo elemento") || !renderedList.includes("Terzo")) {
  throw new Error("Unicode whitespace list broken: " + renderedList);
}

// 2. Reject http://, allowLinks:false, unverified https:// when allowedUrls provided, allow verified parenthesized URLs
const httpLink = H.renderInlineMarkdown("[ESC](http://evil.example/x)");
if (httpLink.includes("data-url=") || httpLink.includes("openUrl")) throw new Error("http link clickable: " + httpLink);

const disabledLinks = H.renderInlineMarkdown("[ESC](https://www.escardio.org/g)", { allowLinks: false });
if (disabledLinks.includes("data-url=") || disabledLinks.includes("openUrl")) throw new Error("allowLinks:false rendered clickable link: " + disabledLinks);

const unverified = H.renderInlineMarkdown("[ESC](https://evil.example/x)", { allowedUrls: ["https://www.escardio.org/g"] });
if (unverified.includes("data-url=") || unverified.includes("openUrl")) throw new Error("unverified https clickable: " + unverified);

const verifiedParen = H.renderInlineMarkdown(
  "[Shock](https://en.wikipedia.org/wiki/Shock_(circulatory)) and [Enc](https://en.wikipedia.org/wiki/Shock_%28circulatory%29)",
  { allowedUrls: ["https://en.wikipedia.org/wiki/Shock_(circulatory)", "https://en.wikipedia.org/wiki/Shock_%28circulatory%29"] }
);
if (!verifiedParen.includes('data-url="https://en.wikipedia.org/wiki/Shock_(circulatory)"')) {
  throw new Error("Balanced paren URL broken: " + verifiedParen);
}
if (!verifiedParen.includes('data-url="https://en.wikipedia.org/wiki/Shock_%28circulatory%29"') || verifiedParen.includes(")</a>)")) {
  throw new Error("Encoded paren URL broken: " + verifiedParen);
}

// 3. formatChatText fail-closed when verifiedUrls omitted/empty, allows whitelisted URLs when provided
const fcBlocked = H.formatChatText("See [Evil](https://evil.example/steal)", []);
if (fcBlocked.includes("data-url=") || fcBlocked.includes("openUrl")) throw new Error("formatChatText failed open: " + fcBlocked);
const fcOk = H.formatChatText("See [ESC](https://www.escardio.org/g)", ["https://www.escardio.org/g"]);
if (!fcOk.includes('data-url="https://www.escardio.org/g"')) throw new Error("formatChatText blocked verified URL: " + fcOk);

// 4. LaTeX inline rendering ($O_2$, $\Delta$)
const tex = H.renderInlineMarkdown("Valuta $PaO_2$ e $HCO_3^-$ con **grassetto**.");
if (!tex.includes("<strong>grassetto</strong>") || !tex.includes("<sub>2</sub>")) {
  throw new Error("LaTeX/bold rendering broken: " + tex);
}
console.log("OK");
"""
        )
        self.assertEqual(run_node(js, timeout=5.0).strip(), "OK")

    def test_stability_badge_vitals_thresholds_pediatric_and_plurals_decimals(self):
        ui_it = json.dumps(i18n.get_qbank_ui_strings("it"), ensure_ascii=False)
        ui_en = json.dumps(i18n.get_qbank_ui_strings("en"), ensure_ascii=False)
        js = (
            _dom_preamble(with_hooks=("getVitalThresholdsForAge", "parseAgeYears", "renderVitals"))
            + f"""
const H = window.__H;
// 1. Pediatric thresholds & age parsing (6 mesi, 4 weeks, 10 giorni, 2y toddler)
const ped2 = H.getVitalThresholdsForAge(2);
if (ped2.fc.warn_high !== 145) throw new Error("Expected toddler FC warn_high=145, got " + ped2.fc.warn_high);
const vit2 = H.renderVitals({{ pa_sistolica: 92, pa_diastolica: 58, fc: 125, fr: 30, spo2: 98, tc: 36.8, gcs: 15 }}, 2);
if (vit2.includes("crit") || vit2.includes("warn")) throw new Error("Toddler normal vitals flagged abnormal: " + vit2);
if (Math.abs(H.parseAgeYears("6 mesi", 55) - 0.5) > 0.01) throw new Error("parseAgeYears 6 mesi failed");
if (Math.abs(H.parseAgeYears("4 weeks", 55) - 4/52) > 0.01) throw new Error("parseAgeYears 4 weeks failed");
if (Math.abs(H.parseAgeYears("10 giorni", 55) - 10/365) > 0.01) throw new Error("parseAgeYears 10 giorni failed");
const vitInf = H.renderVitals({{}}, 0.5);
if (vitInf.includes("CRITICO") || vitInf.includes("ALTERATO")) throw new Error("Infant default vitals flagged abnormal");

// 2. Amber stability badge renders badge-orange + legal footer + support card + grounding notices
window.ClinSymApp.updateState({{
  ui_strings: {ui_it}, ui_language: "it", is_generating: false,
  ai_status: {{ online: true, checking: false, model_display: "Gemini" }},
  pool_stats: {{ total: 1, matching: 1, remaining: 1 }},
  quiz_params: {{ question_language: "it" }}, current_index: 0, force_summary: false,
  summary: {{ total_questions: 1, answered_count: 1, correct_count: 1, accuracy_pct: 87.5, by_specialty: [], missed_questions: [] }},
  slots: [{{
    index: 0, status: "ready", submitted: true, selected_letter: "A", is_correct: true, strikethrough: [],
    question: {{
      specialita: "Cardiologia", difficolta: "Intermedio",
      _stability_tone: "amber", _stability_label: "ATTENZIONE • VALORI ALTERATI",
      web_grounding_status: "unavailable", rag_grounding_status: "unavailable",
      paziente: {{ iniziali: "G.R.", eta: 60, sesso: "M", reparto: "PS" }},
      parametri_vitali: {{ pa_sistolica: 165, pa_diastolica: 95, fc: 112, fr: 22, spo2: 92, tc: 38.6, gcs: 14 }},
      vignetta_clinica: {{ presentazione_e_anamnesi: "Vignetta.", esame_obiettivo: "EO." }},
      esami_effettuati: [], domanda: "Diagnosi?",
      opzioni: [{{ letter: "A", testo: "Opzione A", corretta: true, spiegazione: "Ok" }}],
      sintesi_diagnostico_terapeutica: "Sintesi."
    }}
  }}]
}});
if (!appHtml.includes('class="badge badge-orange">ATTENZIONE • VALORI ALTERATI</span>')) {{
  throw new Error("Amber stability badge did not render badge-orange");
}}
if (!appHtml.includes("https://buymeacoffee.com/filippocristallo") || !appHtml.includes("https://github.com/filcristallo/clinsymforanki")) {{
  throw new Error("Legal footer / support links missing from rendered HTML");
}}
const itStrings = {ui_it};
if (!appHtml.includes(itStrings.web_grounding_unavailable) || !appHtml.includes(itStrings.rag_grounding_unavailable)) {{
  throw new Error("Web/RAG grounding unavailable notices not rendered in debrief");
}}

// 3. Summary view renders support card & locale-formatted accuracy decimal
window.ClinSymApp.updateState({{
  ui_strings: {ui_en}, ui_language: "en", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 1, matching: 1, remaining: 0 }},
  quiz_params: {{}}, current_index: 0, force_summary: true,
  summary: {{ total_questions: 1, answered_count: 1, correct_count: 1, wrong_count: 0, revealed_count: 0, unanswered_count: 0, accuracy_pct: 87.5, by_specialty: [], missed_questions: [] }},
  slots: [{{ index: 0, status: "ready", submitted: true, is_correct: true }}]
}});
if (!appHtml.includes("support-btn") || !appHtml.includes("87.5")) {{
  throw new Error("Summary support card or EN decimal missing: " + appHtml.slice(0, 400));
}}
console.log("OK");
"""
        )
        self.assertEqual(run_node(js).strip(), "OK")

    def test_render_reports_ega_dedup_vbg_source_link_reveal_gate_and_clues(self):
        ui_it = json.dumps(i18n.get_qbank_ui_strings("it"), ensure_ascii=False)
        js = (
            _dom_preamble(with_hooks=("renderReports", "isCoreEgaRow", "resolveReportCat"))
            + f"""
const H = window.__H;
H.setStrings({ui_it});

// 1. Unicode EGA subscripts, multilingual lactate, and plottedKeys exclusion
if (!H.isCoreEgaRow({{parametro: "PaCO₂"}}) || !H.isCoreEgaRow({{parametro: "PaO₂"}})) throw new Error("Unicode PaCO2/PaO2 failed");
if (!H.isCoreEgaRow({{parametro: "HCO₃⁻"}}) || !H.isCoreEgaRow({{parametro: "Lattati"}}) || !H.isCoreEgaRow({{parametro: "Lactato"}})) throw new Error("HCO3/lactate failed");
if (H.isCoreEgaRow({{parametro: "Lattati"}}, ["ph", "paco2", "pao2", "hco3", "be"])) throw new Error("OOB lactate should not be suppressed when omitted from plottedKeys");

// 2. renderReports: empty omitted, multilingual flags, EGA dedup, ECG strip, imaging pills + key clues + revealed source link gate
const reports = [
  {{
    titolo_esame: "Esami ematochimici", unita_operativa: "Lab", categoria: "Laboratorio",
    valori_tabella: [
      {{ parametro: "pH sierico", valore: "7.40", unita: "none", range_rif: "n/a", flag: "N" }},
      {{ parametro: "PCR", valore: "120", unita: "none", range_rif: "none", flag: "ÉLEVÉ" }},
      {{ parametro: "K+", valore: "2.9", unita: "none", range_rif: "null", flag: "BAJO" }}
    ],
    referto_descrittivo: "   "
  }},
  {{
    titolo_esame: "Emogasanalisi Arteriosa", unita_operativa: "POC", categoria: "Emogasanalisi",
    _ega_svg_uri: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
    valori_tabella: [
      {{ parametro: "pH", valore: "7.28", unita: "", range_rif: "7.35-7.45", flag: "L" }},
      {{ parametro: "PaCO2", valore: "30", unita: "mmHg", range_rif: "35-45", flag: "L" }},
      {{ parametro: "Potassio (K+)", valore: "3.1", unita: "mEq/L", range_rif: "3.5-5.0", flag: "L" }}
    ],
    referto_descrittivo: "Acidosi metabolica compensata."
  }},
  {{
    titolo_esame: "ECG 12 derivazioni", unita_operativa: "Cardio", categoria: "ECG",
    valori_tabella: [{{ parametro: "FC", valore: "110", unita: "bpm", range_rif: "60-100", flag: "H" }}],
    referto_descrittivo: "Tachicardia sinusale."
  }},
  {{
    titolo_esame: "RX Torace", unita_operativa: "Radio", categoria: "Imaging",
    valori_tabella: [],
    _media_gallery: [{{
      uri: "data:image/png;base64,iVBORw0KGgo=", caption_neutral: "RX Torace",
      source_name: "Wikimedia", license_name: "CC BY 4.0",
      source_page_url: "https://commons.wikimedia.org/wiki/File:Pneumothorax_spoiler.jpg"
    }}],
    dati_grafico: {{ imaging_segni_chiave: ["Addensamento basale dx", "addensamento basale dx", "Broncogramma aereo"] }},
    referto_descrittivo: "Tecnica: 2 proiezioni.\\nReperti: addensamento basale."
  }},
  {{ titolo_esame: "Vuoto", categoria: "Laboratorio", valori_tabella: [], referto_descrittivo: "  " }}
];

const htmlPre = H.renderReports(reports, false, ["Broncogramma aereo"], true);
if (!htmlPre.includes("Accertamenti eseguiti (4)")) throw new Error("Empty report not excluded from count");
if (htmlPre.includes("VALIDATO")) throw new Error("Unexpected VALIDATO badge");
if (htmlPre.toLowerCase().includes(">none<") || htmlPre.toLowerCase().includes(">n/a<")) throw new Error("Placeholder not stripped");
if (!htmlPre.includes("↑ ALTO") || !htmlPre.includes("↓ BASSO")) throw new Error("Multilingual flags missing");
if (!htmlPre.includes("metric-strip") || !htmlPre.includes("imaging-sign-pill")) throw new Error("ECG strip or imaging pill missing");
if (!htmlPre.includes("key-clue")) throw new Error("Key clue not highlighted inside exam report");
if (htmlPre.includes("Pneumothorax_spoiler.jpg")) throw new Error("Source URL leaked BEFORE answer reveal!");

const htmlPost = H.renderReports(reports, true, ["Broncogramma aereo"], true);
if (!htmlPost.includes("Pneumothorax_spoiler.jpg") || !htmlPost.includes("media-src-link")) {{
  throw new Error("Source URL not rendered AFTER answer reveal!");
}}
console.log("OK");
"""
        )
        self.assertEqual(run_node(js).strip(), "OK")

    def test_key_clues_word_boundaries_typography_overlap_and_in_place_patch(self):
        js = (
            _dom_preamble(with_hooks=("applyCluesAndHighlights",))
            + r"""
const H = window.__H;
// 1. Word boundaries, curly typography, bold-italic, and user-hl overlap
const bHtml = H.applyCluesAndHighlights("Esame normale, plasma nella norma, asma bronchiale.", ["male", "asma"], true, [], "pres");
if (bHtml.includes("nor<mark") || bHtml.includes("pl<mark") || !bHtml.includes('<mark class="key-clue">asma</mark>')) {
  throw new Error("Word boundary bug: " + bHtml);
}
const tHtml = H.applyCluesAndHighlights("Patient\u2019s right\u2013sided\npain with fever.", ["patient's right-sided pain"], true, [], "pres");
if (!tHtml.includes('<mark class="key-clue">Patient\u2019s right\u2013sided\npain</mark>')) {
  throw new Error("Typography bug: " + tHtml);
}
const biHtml = H.applyCluesAndHighlights("Paziente con ***dolore toracico*** acuto.", ["dolore toracico"], true, [], "pres");
if (!biHtml.includes("<strong><em>dolore toracico</em></strong>") || biHtml.includes("*")) {
  throw new Error("Bold-italic bug: " + biHtml);
}
const ovHtml = H.applyCluesAndHighlights("Patient with exertional dyspnea.", ["exertional dyspnea"], true, [{ field: "pres", start: 13, end: 31 }], "pres");
if (!ovHtml.includes('class="key-clue user-hl"')) throw new Error("Overlap class bug: " + ovHtml);

// 2. patchKeyClues toggles in-place without full redraw; specialty badge stays visible pre-answer
const els = {};
for (const sel of ['[data-focus-id="btn-key-clues"]', '[data-clue-field="pres"]', '[data-clue-field="eo"]', '[data-clue-field="motivo"]', '[data-clue-field="aspetto"]', '[data-clue-field="report-desc-0"]', '[data-clue-field="imaging-sign-0-0"]']) {
  els[sel] = makeEl(sel);
}
document.querySelector = (s) => els[s] || null;

const st = {
  ui_strings: { btn_key_clues: "Key clues", key_clues_empty: "No key clues" },
  ui_language: "en", is_generating: false,
  ai_status: { online: true, checking: false, model_display: "Gemini" },
  pool_stats: { total: 5, matching: 5, remaining: 4 },
  quiz_params: { question_language: "en" }, current_index: 0, force_summary: false,
  summary: { total_questions: 1, answered_count: 0, correct_count: 0, wrong_count: 0, revealed_count: 0, unanswered_count: 1, accuracy_pct: 0, by_specialty: [], missed_questions: [] },
  slots: [{
    index: 0, status: "ready", submitted: false, selected_letter: null, strikethrough: [],
    show_key_clues: true, show_attending_tip: false, user_highlights: [], tutor_chat: [],
    question: {
      specialita: "Pulmonology", difficolta: "Intermedio", _stability_tone: "green", _stability_label: "STABLE",
      paziente: { iniziali: "Mr. A.B.", eta: 55, sesso: "M", reparto: "ED", motivo_ingresso: "Shortness of breath", aspetto_generale: "Using accessory muscles of respiration" },
      parametri_vitali: { pa_sistolica: 120, pa_diastolica: 80, fc: 96, fr: 22, spo2: 93, tc: 37.0, gcs: 15 },
      vignetta_clinica: { presentazione_e_anamnesi: "Acute dyspnea.", esame_obiettivo: "Wheezing bilaterally." },
      key_clues: ["accessory muscles of respiration", "Air bronchogram"],
      esami_effettuati: [{ titolo_esame: "Chest X-ray", categoria: "Imaging", valori_tabella: [], referto_descrittivo: "Technique: PA view.", dati_grafico: { imaging_segni_chiave: ["Air bronchogram"] } }],
      domanda: "Which of the following is the most likely diagnosis?",
      opzioni: [{ letter: "A", testo: "Option A", corretta: true, spiegazione: "Ok" }, { letter: "B", testo: "Option B", corretta: false, spiegazione: "No" }],
    }
  }]
};
window.ClinSymApp.updateState(st);
if (!appHtml.includes("Pulmonology") || !appHtml.includes('<div class="pb-dept">ED</div>')) throw new Error("Header badge/dept bug");
if (!appHtml.includes('<mark class="key-clue">accessory muscles of respiration</mark>')) throw new Error("aspetto clue not highlighted");

const rendersBefore = innerHtmlSetCount;
window.ClinSymApp.patchKeyClues(0, false);
if (innerHtmlSetCount !== rendersBefore) throw new Error("patchKeyClues caused full redraw");
if (els['[data-clue-field="aspetto"]'].innerHTML.includes("key-clue")) throw new Error("patchKeyClues(false) left clue highlight");

// 0 matched clues disables btn-key-clues
st.slots[0].question.key_clues = ["nonexistent hallucinated clue"];
window.ClinSymApp.updateState(st);
if (!/data-focus-id="btn-key-clues"[^>]*disabled/.test(appHtml)) throw new Error("btn-key-clues not disabled when 0 clues match");
console.log("OK");
"""
        )
        self.assertEqual(run_node(js).strip(), "OK")

    def test_incremental_patches_lightbox_focus_trap_and_aria_semantics(self):
        ui_en = json.dumps(i18n.get_qbank_ui_strings("en"), ensure_ascii=False)
        js = (
            _dom_preamble()
            + f"""
const genMsgEl = makeEl("genStatusMsg");
genMsgEl.setAttribute("data-slot-index", "0");
const btnNext = makeEl("btnNext"); btnNext.disabled = true;
const btnNextFooter = makeEl("btnNextFooter"); btnNextFooter.disabled = true;
const pillNew = makeEl("pillNew"); pillNew.disabled = true;
const triggerBtn = makeEl("triggerImgBtn"); triggerBtn.tagName = "BUTTON";
const keyCluesBtn = makeEl("kcBtn"); keyCluesBtn.tagName = "BUTTON"; keyCluesBtn.setAttribute("data-focus-id", "btn-key-clues");
let restoredFocus = false;
keyCluesBtn.focus = function() {{ restoredFocus = true; document.activeElement = this; }};

byId["genStatusMsg"] = genMsgEl;
document.querySelector = function(sel) {{
  if (sel === "#imgLightbox .lightbox-close") return lbClose;
  if (sel === '[data-focus-id="btn-next-q"]') return btnNext;
  if (sel === '[data-focus-id="btn-next-q-footer"]') return btnNextFooter;
  if (sel === '[data-focus-id="q-pill-new"]') return pillNew;
  if (sel === '[data-focus-id="btn-key-clues"]') return keyCluesBtn;
  return null;
}};
appEl.querySelector = document.querySelector;

// 1. patchGenerationStatus updates in-place without redraw
window.ClinSymApp.updateState({{
  ui_strings: {ui_en}, ui_language: "en", is_generating: true,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 5, matching: 5, remaining: 4 }},
  quiz_params: {{}}, current_index: 0, force_summary: false, summary: {{}},
  slots: [{{ index: 0, status: "generating", status_message: "Init..." }}]
}});
const rGen = innerHtmlSetCount;
window.ClinSymApp.patchGenerationStatus(0, "Step 2: Synthesis");
if (innerHtmlSetCount !== rGen || genMsgEl.textContent !== "Step 2: Synthesis") throw new Error("patchGenerationStatus failed");

// 2. Ready state with zoomable images + ARIA + focus trap + render focus restore + patchAiStatus updating footer button
function readyState() {{
  return {{
    ui_strings: {ui_en}, ui_language: "en", is_generating: false, single_key_shortcuts: false,
    ai_status: {{ online: false, checking: true }},
    pool_stats: {{ total: 5, matching: 5, remaining: 4 }},
    quiz_params: {{ question_language: "en" }}, current_index: 0, force_summary: false, collapse_params: true, summary: {{}},
    slots: [{{
      index: 0, status: "ready", submitted: false, selected_letter: null, strikethrough: [],
      question: {{
        specialita: "Cardiology", _stability_tone: "green", _stability_label: "STABLE",
        paziente: {{ iniziali: "Mr. A.B.", eta: 64, sesso: "M", reparto: "ED" }},
        parametri_vitali: {{ pa_sistolica: 120, pa_diastolica: 80, fc: 75, fr: 16, spo2: 98, tc: 36.8, gcs: 15 }},
        vignetta_clinica: {{ presentazione_e_anamnesi: "Vignette.", esame_obiettivo: "Exam." }},
        physical_exam_media: [{{ _data_uri: "data:image/png;base64,iVBORw0KGgo=", caption_neutral: "Rash", source_name: "Wiki", license_name: "CC BY 4.0" }}],
        esami_effettuati: [{{
          titolo_esame: "ABG + CXR", _ega_svg_uri: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
          _media_gallery: [{{ uri: "data:image/png;base64,iVBORw0KGgo=", caption_neutral: "CXR", source_name: "Wiki", license_name: "CC BY 4.0" }}],
          valori_tabella: [], referto_descrittivo: "Normal."
        }}],
        domanda: "Next step?",
        opzioni: [{{ letter: "A", testo: "Option A", corretta: true }}, {{ letter: "B", testo: "Option B", corretta: false }}],
      }}
    }}, {{ index: 1, status: "ready", submitted: false }}]
  }};
}}

window.ClinSymApp.updateState(readyState());
if (/<img\\b[^>]*\\bonclick=/i.test(appHtml)) throw new Error("Found <img onclick=...>");
const zoomBtns = appHtml.match(/<button\\s+type="button"\\s+class="img-zoom-btn"[^>]*aria-label="[^"]+"[^>]*>/g) || [];
if (zoomBtns.length < 3) throw new Error("Expected >=3 accessible zoom buttons, got " + zoomBtns.length);
if (htmlEl.getAttribute("lang") !== "en") throw new Error("html lang attribute not set");

// patchAiStatus updates header AND footer next-question buttons in place without redraw
const rReady = innerHtmlSetCount;
window.ClinSymApp.patchAiStatus({{ online: true, checking: false, model_display: "Gemini" }});
if (innerHtmlSetCount !== rReady) throw new Error("patchAiStatus caused full redraw");
if (btnNext.disabled !== false || pillNew.disabled !== false || btnNextFooter.disabled !== false) {{
  throw new Error("patchAiStatus failed to enable next buttons including footer");
}}

// Lightbox focus trap & inert
document.activeElement = triggerBtn;
window.ClinSymApp.openLightbox("data:image/png;base64,iVBORw0KGgo=", "CXR");
if (appEl.inert !== true || appEl.getAttribute("aria-hidden") !== "true") throw new Error("openLightbox inert failed");
let tabPrevented = false;
keydownListeners.forEach((fn) => fn({{ key: "Tab", shiftKey: false, target: lbClose, preventDefault() {{ tabPrevented = true; }} }}));
if (!tabPrevented) throw new Error("Lightbox did not trap Tab");
window.ClinSymApp.closeLightbox();
if (appEl.inert !== false || document.activeElement !== triggerBtn) throw new Error("closeLightbox restore failed");

// Focus restoration across re-render via data-focus-id
const prevBtn = makeEl(""); prevBtn.setAttribute("data-focus-id", "btn-key-clues");
document.activeElement = prevBtn;
restoredFocus = false;
window.ClinSymApp.updateState(readyState());
if (!restoredFocus) throw new Error("renderApp did not restore focus via data-focus-id");
console.log("OK");
"""
        )
        self.assertEqual(run_node(js).strip(), "OK")

    def test_keyboard_shortcuts_single_key_toggle_double_v_and_enter_submit(self):
        ui_en = json.dumps(i18n.get_qbank_ui_strings("en"), ensure_ascii=False)
        js = (
            _dom_preamble()
            + f"""
const hintEl = makeEl("revealConfirmHint");
byId["revealConfirmHint"] = hintEl;

function readyState(shortcutsOn, selLetter) {{
  return {{
    ui_strings: {ui_en}, ui_language: "en", is_generating: false, single_key_shortcuts: shortcutsOn,
    ai_status: {{ online: true, checking: false }},
    pool_stats: {{ total: 5, matching: 5, remaining: 4 }},
    quiz_params: {{ question_language: "en" }}, current_index: 0, force_summary: false, summary: {{}},
    slots: [{{
      index: 0, status: "ready", submitted: false, selected_letter: selLetter || null, strikethrough: [],
      question: {{
        specialita: "Cardiology", _stability_tone: "green", _stability_label: "STABLE",
        paziente: {{ iniziali: "Mr. A.B.", eta: 64, sesso: "M", reparto: "ED" }},
        parametri_vitali: {{ pa_sistolica: 120, pa_diastolica: 80, fc: 75, fr: 16, spo2: 98, tc: 36.8, gcs: 15 }},
        vignetta_clinica: {{ presentazione_e_anamnesi: "Vignette.", esame_obiettivo: "Exam." }},
        esami_effettuati: [], domanda: "Next step?",
        opzioni: [{{ letter: "A", testo: "Option A", corretta: true }}, {{ letter: "B", testo: "Option B", corretta: false }}],
      }}
    }}, {{ index: 1, status: "ready", submitted: false }}]
  }};
}}

function fireKey(key) {{
  keydownListeners.forEach((fn) => fn({{ key, ctrlKey: false, metaKey: false, altKey: false, target: bodyEl, preventDefault() {{}} }}));
}}

// Single-key shortcuts OFF: a/1/k/h/v ignored, ArrowRight still works
window.ClinSymApp.updateState(readyState(false, null));
cmds = [];
["a", "1", "k", "h", "v", "v", "p"].forEach(fireKey);
if (cmds.length !== 0) throw new Error("Single-key shortcuts fired while disabled: " + JSON.stringify(cmds));
fireKey("ArrowRight");
if (!cmds.some((c) => c.startsWith("goto::"))) throw new Error("ArrowRight failed while single-key shortcuts disabled");

// Single-key shortcuts ON: V requires double-press; Enter submits when option selected
window.ClinSymApp.updateState(readyState(true, "A"));
cmds = [];
hintEl.textContent = "";
fireKey("v");
if (cmds.some((c) => c.startsWith("reveal_solution"))) throw new Error("First V press revealed immediately");
fireKey("v");
if (!cmds.some((c) => c.startsWith("reveal_solution"))) throw new Error("Second V press did not emit reveal_solution");

cmds = [];
fireKey("Enter");
if (!cmds.some((c) => c.startsWith("submit_answer"))) throw new Error("Enter on selected option did not emit submit_answer");
console.log("OK");
"""
        )
        self.assertEqual(run_node(js).strip(), "OK")


if __name__ == "__main__":
    unittest.main()
