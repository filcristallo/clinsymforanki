"""
TDD regression suite for Batch 2 (Sessione 3) MEDIO audit findings:
- AUD-041: Parenthesized URLs (e.g. Wikipedia) in Markdown renderer and Tutor references
- AUD-042: theme.is_dark_mode() respects explicit Anki theme_manager.night_mode = False
- AUD-043: SourcesDialog partial batch upload reloads list & RAG exposes redacted BM25 fallback reason
- AUD-044: _on_slot_status skips full redraw for background slots & uses incremental DOM patchGenerationStatus / patchAiStatus
- AUD-045: WCAG 1.4.11 focus indicator contrast (var(--accent)) & WCAG 1.4.3 struck option text contrast (no opacity 0.72)
- AUD-046: Single-key QBank shortcuts disable setting & V double-press confirmation before reveal_solution
- AUD-047: ClinSymQBankWindow screen clamping, History/Sources resizeEvent row hints, QTabBar scroll buttons, wrapping Tutor chips & ai-chip ellipsis
- AUD-048: Welcome screen Settings CTA + legal footer, Settings Tab 1 AI Studio link + privacy note, cancel_generation auto-discards slot
- AUD-051: .vscode/settings.json unittest path ./tests, TestClinSymForAnki setUp isolation, explicit @unittest.skipUnless for Node tests
- AUD-052: scripts/build_addon.py EXCLUDE_DIRS before symlink check, EXDEV-safe mkstemp dir, deterministic reproducible zip
"""

from __future__ import annotations

import ast
import atexit as _atexit
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _BATCH2_P3_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_BATCH2_P3_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _BATCH2_P3_TMP_DIR.name

from clinsym_for_anki.core import i18n, rag_engine, ssm_generator, storage
from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from clinsym_for_anki.ui.qbank_template import QBANK_HEAD_CSS, QBANK_SCRIPT_JS


def _patch_storage_dirs(tmp_path: Path):
    return patch.multiple(
        storage,
        USER_FILES_DIR=tmp_path,
        SETTINGS_FILE=tmp_path / "settings.json",
        SESSIONS_DIR=tmp_path / "sessions",
        HISTORY_FILE=tmp_path / "session_history.json",
        MEDIA_CACHE_DIR=tmp_path / "open_media_cache",
        RAG_CACHE_DIR=tmp_path / "rag_cache",
    )


def _make_aqt_stubs_with_real_pyqt6():
    """Build stub `aqt` modules backed by real PyQt6 widgets for headless offscreen testing."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtCore, QtGui, QtWidgets

    fake_aqt = types.ModuleType("aqt")
    fake_qt = types.ModuleType("aqt.qt")
    fake_hooks = types.ModuleType("aqt.gui_hooks")
    fake_utils = types.ModuleType("aqt.utils")
    fake_theme = types.ModuleType("aqt.theme")
    fake_webview = types.ModuleType("aqt.webview")

    for mod in (QtCore, QtGui, QtWidgets):
        for attr in dir(mod):
            if not attr.startswith("__"):
                setattr(fake_qt, attr, getattr(mod, attr))

    class _StubWebView(QtWidgets.QWidget):
        def __init__(self, parent=None, *args, **kwargs):
            super().__init__(parent)
            self.eval_calls: list[str] = []

        def set_bridge_command(self, fn, ctx):
            self._bridge_fn = fn

        def stdHtml(self, *args, **kwargs):
            pass

        def eval(self, js):
            self.eval_calls.append(js)

        def cleanup(self):
            pass

    fake_webview.AnkiWebView = _StubWebView

    class _HookList(list):
        pass

    fake_hooks.browser_menus_did_init = _HookList()
    fake_hooks.browser_will_show_context_menu = _HookList()
    fake_hooks.browser_sidebar_will_show_context_menu = _HookList()
    fake_hooks.theme_did_change = _HookList()
    fake_hooks.profile_will_close = _HookList()

    fake_theme.theme_manager = MagicMock(night_mode=False)
    fake_utils.openLink = MagicMock()
    fake_utils.askUser = MagicMock(return_value=True)
    fake_utils.showInfo = MagicMock()
    fake_utils.showWarning = MagicMock()
    fake_utils.tooltip = MagicMock()

    fake_mw = MagicMock()
    fake_mw._clinsym_tools_menu_added = False
    fake_mw.col = None
    fake_aqt.mw = fake_mw
    fake_aqt.gui_hooks = fake_hooks
    fake_aqt.dialogs = MagicMock()
    fake_aqt.qt = fake_qt
    fake_aqt.utils = fake_utils
    fake_aqt.theme = fake_theme
    fake_aqt.webview = fake_webview

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


def _qbank_js_clean() -> str:
    return QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")


def _run_node(js_code: str) -> str:
    proc = subprocess.run(
        ["node", "-"],
        input=js_code,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node.js harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


class TestBatch2AuditFixesPart3(unittest.TestCase):
    # ------------------------------------------------------------------
    # AUD-041: Parenthesized URLs in Markdown & Tutor references
    # ------------------------------------------------------------------
    def test_aud041_parenthesized_urls_in_markdown_and_tutor(self):
        fake_llm = MagicMock(spec=LLMClient)
        wiki_url = "https://en.wikipedia.org/wiki/Shock_(circulatory)"
        fake_llm.chat_with_search.return_value = (
            "Distributive shock results from systemic vasodilation.",
            [
                {
                    "title": "Shock (circulatory)",
                    "url": wiki_url,
                    "domain": "en.wikipedia.org",
                }
            ],
        )
        sample_q = {
            "vignetta_clinica": {"presentazione_e_anamnesi": "Patient with hypotension", "esame_obiettivo": "Warm skin"},
            "parametri_vitali": {"pa_sistolica": 80, "pa_diastolica": 45, "fc": 115},
            "domanda": "Most likely shock type?",
            "opzioni": [{"letter": "A", "testo": "Septic shock", "corretta": True, "spiegazione": "Distributive"}],
            "correct_letter": "A",
            "correct_text": "Septic shock",
            "perla_clinica": "Early fluid resuscitation",
            "source_cards": [],
            "sources": [],
        }
        ans = ssm_generator.answer_ssm_tutor_chat(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            question=sample_q,
            selected_letter="A",
            chat_history=[],
            user_message="Explain shock",
            use_web_search=True,
            lang="en",
        )
        self.assertIn(
            "[Shock (circulatory)](https://en.wikipedia.org/wiki/Shock_%28circulatory%29)",
            ans,
            f"AUD-041: Tutor dropped or failed to percent-encode parenthesized URL:\n{ans}",
        )

        if shutil.which("node"):
            js_code = r"""
let appHtml = "";
function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "", tagName: "DIV", disabled: false, innerHTML: "", textContent: "", value: "", style: {},
    classList: { add(...c){c.forEach(x=>classes.add(x));}, remove(...c){c.forEach(x=>classes.delete(x));}, contains(c){return classes.has(c);} },
    setAttribute(k, v){ attrs[k] = String(v); }, getAttribute(k){ return attrs[k] ?? null; }, removeAttribute(k){ delete attrs[k]; },
    querySelector(){ return null; }, querySelectorAll(){ return []; }, focus(){},
  };
}
const appEl = makeEl("app");
Object.defineProperty(appEl, "innerHTML", { get(){ return appHtml; }, set(v){ appHtml = String(v); } });
global.window = { addEventListener(){}, scrollTo(){}, getSelection(){ return ""; } };
global.document = {
  body: makeEl("body"), documentElement: makeEl("html"), activeElement: null,
  getElementById(id){ return id === "app" ? appEl : null; },
  querySelector(){ return null; }, querySelectorAll(){ return []; }, addEventListener(){},
};
global.pycmd = function(){};
""" + _qbank_js_clean() + r"""
const sampleState = {
  ui_strings: {}, ui_language: "en", is_generating: false,
  ai_status: { online: true, checking: false },
  pool_stats: { total: 1, matching: 1, remaining: 1 },
  quiz_params: { card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "en" },
  current_index: 0, force_summary: false, summary: {},
  slots: [{
    index: 0, status: "ready", submitted: true, selected_letter: "A", is_correct: true, strikethrough: [],
    tutor_chat: [{
      q: "Shock?",
      a: "See [Shock raw](https://en.wikipedia.org/wiki/Shock_(circulatory)) and [Shock enc](https://en.wikipedia.org/wiki/Shock_%28circulatory%29).",
      verified_urls: [
        "https://en.wikipedia.org/wiki/Shock_(circulatory)",
        "https://en.wikipedia.org/wiki/Shock_%28circulatory%29"
      ]
    }],
    question: {
      paziente: { iniziali: "A.B.", eta: 50, sesso: "M" }, parametri_vitali: {}, vignetta_clinica: {},
      opzioni: [{ letter: "A", testo: "Opt A", corretta: true }], correct_letter: "A", correct_text: "Opt A",
      sources: [], source_cards: [],
    }
  }]
};
window.ClinSymApp.updateState(sampleState);
console.log(appHtml);
"""
            rendered = _run_node(js_code)
            self.assertIn(
                'data-url="https://en.wikipedia.org/wiki/Shock_(circulatory)"',
                rendered,
                "AUD-041: raw balanced-parenthesis URL was truncated by renderInlineMarkdown",
            )
            self.assertIn(
                'data-url="https://en.wikipedia.org/wiki/Shock_%28circulatory%29"',
                rendered,
                "AUD-041: percent-encoded URL failed to render as link",
            )
            self.assertNotIn(")</a>)", rendered)

    # ------------------------------------------------------------------
    # AUD-042: theme.is_dark_mode() respects explicit Anki night_mode = False
    # ------------------------------------------------------------------
    def test_aud042_is_dark_mode_respects_anki_night_mode_false(self):
        mods, fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
            importlib.reload(theme_mod)

            dark_col = MagicMock()
            dark_col.isValid.return_value = True
            dark_col.lightness.return_value = 20
            dark_pal = MagicMock()
            dark_pal.color.return_value = dark_col
            fake_app = MagicMock()
            fake_app.palette.return_value = dark_pal
            fake_qapp_cls = types.SimpleNamespace(instance=staticmethod(lambda: fake_app))
            fake_aqt.qt.QApplication = fake_qapp_cls

            # Explicit Anki Light Mode (night_mode=False) MUST win over dark OS palette
            fake_aqt.theme.theme_manager = types.SimpleNamespace(night_mode=False)
            self.assertFalse(
                theme_mod.is_dark_mode({"theme_mode": "auto"}),
                "AUD-042: is_dark_mode() ignored theme_manager.night_mode=False and fell back to OS dark palette",
            )
            dark_pal.color.assert_not_called()

            # Explicit Anki Dark Mode (night_mode=True)
            fake_aqt.theme.theme_manager = types.SimpleNamespace(night_mode=True)
            self.assertTrue(theme_mod.is_dark_mode({"theme_mode": "auto"}))

            # Fallback to Qt palette ONLY when theme_manager has no night_mode attribute
            fake_aqt.theme.theme_manager = types.SimpleNamespace()
            self.assertTrue(theme_mod.is_dark_mode({"theme_mode": "auto"}))
            dark_pal.color.assert_called_once()

    # ------------------------------------------------------------------
    # AUD-043: SourcesDialog partial batch reload & RAG BM25 fallback reason
    # ------------------------------------------------------------------
    def test_aud043_sources_partial_batch_reloads_list_and_exposes_bm25_fallback_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            secret_key = "AIzaSySecretRagKey998877665544"
            fake_llm = LLMClient(gemini_api_key=secret_key)

            rag = LocalRAGEngine(fake_llm, cache_dir=tmp_path / "rag_cache")
            statuses: list[tuple[float, str]] = []
            with patch.object(fake_llm, "embed_texts", side_effect=RuntimeError(f"429 quota exceeded for {secret_key}")):
                meta = rag.index_file(
                    "cardio.md",
                    b"# Scompenso\n\nLa furosemide e' un diuretico dell'ansa usato nell'edema polmonare acuto.\n",
                    embed_model="gemini::gemini-embedding-001",
                    status_callback=lambda frac, msg: statuses.append((frac, msg)),
                    lang="en",
                )
            self.assertEqual(meta["embed_model"], "bm25_only")
            reason = str(meta.get("embed_fallback_reason") or "")
            self.assertTrue(reason, "AUD-043: meta['embed_fallback_reason'] must explain BM25 fallback")
            self.assertNotIn(secret_key, reason, "AUD-043: fallback reason leaked API key")
            self.assertIn("[REDACTED]", reason)
            self.assertTrue(
                any("429" in msg and secret_key not in msg for _, msg in statuses),
                f"AUD-043: final status_callback did not mention redacted fallback reason: {statuses}",
            )

            # Headless SourcesDialog partial batch error reloads list & activates already-indexed file
            mods, _fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings({"ui_language": "en", "active_doc_hashes": []})
                ui_mod = importlib.import_module("clinsym_for_anki.ui")
                sd_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
                importlib.reload(sd_mod)

                fake_svc = MagicMock()
                fake_svc.rag = rag
                with patch.object(sd_mod, "get_services", return_value=fake_svc), patch.object(
                    ui_mod.SERVICES, "notify_settings_changed"
                ) as mock_notify:
                    dlg = sd_mod.SourcesDialog()
                    try:
                        # Clear list visually as if upload started when empty, then simulate partial batch error
                        dlg.list_docs.clear()
                        fake_worker = MagicMock()
                        fake_worker.indexed_hashes = [meta["doc_hash"]]
                        dlg._worker = fake_worker
                        dlg._on_index_err("File #2 unreadable")

                        self.assertEqual(dlg.list_docs.count(), 1, "AUD-043: _on_index_err did not reload already-indexed file")
                        item0 = dlg.list_docs.item(0)
                        row_w = dlg.list_docs.itemWidget(item0)
                        self.assertIsNotNone(row_w, "AUD-043: indexed document row widget missing after partial batch failure")
                        lbls = row_w.findChildren(mods["aqt.qt"].QLabel)
                        self.assertTrue(
                            any("429" in lbl.toolTip() and secret_key not in lbl.toolTip() for lbl in lbls),
                            "AUD-043: fallback reason missing from document tooltip",
                        )
                        reloaded_cfg = storage.load_settings()
                        self.assertIn(meta["doc_hash"], reloaded_cfg["active_doc_hashes"])
                        mock_notify.assert_called()
                        fake_utils.showWarning.assert_called()
                    finally:
                        dlg.close()

    # ------------------------------------------------------------------
    # AUD-044: _on_slot_status skips redraw & incremental DOM patches
    # ------------------------------------------------------------------
    def test_aud044_slot_status_skips_full_redraw_and_uses_incremental_patch(self):
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            win = qw_mod.ClinSymQBankWindow.__new__(qw_mod.ClinSymQBankWindow)
            win._closing = False
            win._web_ready = True
            win._gen_req_id = 7
            win._gen_worker = MagicMock()
            win._probe_req_id = 3
            win._probe_worker = MagicMock()
            win._ai_status = {"online": False, "checking": True, "model": "", "model_display": "..."}
            win.web = MagicMock()
            win._push_state_to_web = MagicMock()
            win._eval_web_patch = MagicMock()

            s0 = SessionQuestionSlot(index=0, status="ready", status_message="Ready")
            s1 = SessionQuestionSlot(index=1, status="generating", status_message="Starting...")
            win.session = MagicMock()
            win.session.current_index = 0
            win.session.get_slot.side_effect = lambda i: {0: s0, 1: s1}.get(i)

            # 1. Status update for non-active slot MUST NOT push or eval JS
            win._on_slot_status(7, 1, "Searching web...")
            self.assertEqual(s1.status_message, "Searching web...")
            win._push_state_to_web.assert_not_called()
            win._eval_web_patch.assert_not_called()

            # 2. Status update for active generating slot MUST use patchGenerationStatus, NOT _push_state_to_web
            win.session.current_index = 1
            win._on_slot_status(7, 1, "Building clinical case...")
            self.assertEqual(s1.status_message, "Building clinical case...")
            win._push_state_to_web.assert_not_called()
            win._eval_web_patch.assert_called_once()
            js_call = win._eval_web_patch.call_args[0][0]
            self.assertIn("patchGenerationStatus(1,", js_call)
            self.assertIn("Building clinical case...", js_call)

            # 3. _on_ai_probed uses patchAiStatus instead of unconditional _push_state_to_web
            win._eval_web_patch.reset_mock()
            win._on_ai_probed(3, {"online": True, "checking": False, "model": "gemini::gemini-2.5-flash", "model_display": "Gemini 2.5 Flash"})
            win._push_state_to_web.assert_not_called()
            win._eval_web_patch.assert_called_once()
            self.assertIn("patchAiStatus(", win._eval_web_patch.call_args[0][0])

        if shutil.which("node"):
            js_code = r"""
let appHtml = "";
let innerHtmlSetCount = 0;
function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "", tagName: "DIV", disabled: false, title: "", innerHTML: "", textContent: "", value: "", style: {},
    classList: { add(...c){c.forEach(x=>classes.add(x));}, remove(...c){c.forEach(x=>classes.delete(x));}, contains(c){return classes.has(c);} },
    setAttribute(k, v){ attrs[k] = String(v); }, getAttribute(k){ return attrs[k] ?? null; }, removeAttribute(k){ delete attrs[k]; },
    querySelector(){ return null; }, querySelectorAll(){ return []; }, focus(){},
  };
}
const appEl = makeEl("app");
const genMsgEl = makeEl("genStatusMsg");
genMsgEl.setAttribute("data-slot-index", "0");
const btnNext = makeEl("btnNext");
btnNext.disabled = true;
const pillNew = makeEl("pillNew");
pillNew.disabled = true;

Object.defineProperty(appEl, "innerHTML", {
  get(){ return appHtml; },
  set(v){ innerHtmlSetCount += 1; appHtml = String(v); }
});
global.window = { addEventListener(){}, scrollTo(){}, getSelection(){ return ""; } };
global.document = {
  body: makeEl("body"), documentElement: makeEl("html"), activeElement: null,
  getElementById(id){
    if (id === "app") return appEl;
    if (id === "genStatusMsg") return genMsgEl;
    return null;
  },
  querySelector(sel){
    if (sel === '[data-focus-id="btn-next-q"]') return btnNext;
    if (sel === '[data-focus-id="q-pill-new"]') return pillNew;
    return null;
  },
  querySelectorAll(){ return []; }, addEventListener(){},
};
global.pycmd = function(){};
""" + _qbank_js_clean() + r"""
window.ClinSymApp.updateState({
  ui_strings: {}, ui_language: "en", is_generating: true,
  ai_status: { online: true, checking: false },
  pool_stats: { total: 5, matching: 5, remaining: 4 },
  quiz_params: {}, current_index: 0, force_summary: false, summary: {},
  slots: [{ index: 0, status: "generating", status_message: "Init..." }]
});
const rendersAfterInit = innerHtmlSetCount;
if (appHtml.indexOf('id="genStatusMsg"') === -1) throw new Error("Missing #genStatusMsg in generating view");
window.ClinSymApp.patchGenerationStatus(0, "Step 2: Synthesis");
if (innerHtmlSetCount !== rendersAfterInit) throw new Error("patchGenerationStatus triggered full innerHTML redraw!");
if (genMsgEl.textContent !== "Step 2: Synthesis") throw new Error("genStatusMsg text not updated: " + genMsgEl.textContent);

// Now ready slot with params closed: patchAiStatus must update buttons in-place without redraw
window.ClinSymApp.updateState({
  ui_strings: {}, ui_language: "en", is_generating: false,
  ai_status: { online: false, checking: true },
  pool_stats: { total: 5, matching: 5, remaining: 4 },
  quiz_params: {}, current_index: 0, force_summary: false, collapse_params: true, summary: {},
  slots: [{
    index: 0, status: "ready", submitted: false, strikethrough: [],
    question: { paziente: {}, parametri_vitali: {}, vignetta_clinica: {}, opzioni: [{letter:"A", testo:"X", corretta:true}] }
  }]
});
const rendersAfterReady = innerHtmlSetCount;
window.ClinSymApp.patchAiStatus({ online: true, checking: false, model_display: "Gemini" });
if (innerHtmlSetCount !== rendersAfterReady) throw new Error("patchAiStatus triggered full innerHTML redraw on ready slot!");
if (btnNext.disabled !== false || pillNew.disabled !== false) throw new Error("patchAiStatus failed to enable next buttons");
console.log("OK");
"""
            self.assertEqual(_run_node(js_code).strip(), "OK")

    # ------------------------------------------------------------------
    # AUD-045: WCAG 1.4.11 focus contrast & WCAG 1.4.3 struck text contrast
    # ------------------------------------------------------------------
    def test_aud045_light_mode_focus_contrast_and_struck_text_opacity(self):
        # 1. No :focus / :focus-visible rule in QBANK_HEAD_CSS may use low-contrast --accent-ui
        focus_rules = re.findall(r"[^\n{}]*:focus(?:-visible)?[^{]*\{[^}]+\}", QBANK_HEAD_CSS)
        self.assertGreaterEqual(len(focus_rules), 5)
        for rule in focus_rules:
            self.assertNotIn(
                "--accent-ui",
                rule,
                f"AUD-045: focus rule uses low-contrast --accent-ui instead of --accent:\n{rule}",
            )
            self.assertNotIn(
                "outline: none",
                rule,
                f"AUD-045: focus rule suppresses outline with outline: none:\n{rule}",
            )

        # 2. .opt-item.struck .opt-text must not degrade contrast with opacity: 0.72
        m_struck = re.search(r"\.opt-item\.struck\s+\.opt-text\s*\{([^}]+)\}", QBANK_HEAD_CSS)
        self.assertIsNotNone(m_struck)
        assert m_struck is not None
        self.assertNotIn("opacity", m_struck.group(1), f"AUD-045: struck text keeps opacity degradation: {m_struck.group(0)}")
        self.assertIn("line-through", m_struck.group(1))

        # 3. Light mode QSS in theme.py uses #1B6F7B for focus and tab/checkbox selected accents
        theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
        qss_light = theme_mod.get_scoped_dialog_stylesheet(is_dark=False)
        m_tab_sel = re.search(r"QTabBar::tab:selected\s*\{([^}]+)\}", qss_light)
        self.assertIsNotNone(m_tab_sel)
        assert m_tab_sel is not None
        self.assertIn("#1B6F7B", m_tab_sel.group(1), "AUD-045: Light QTabBar::tab:selected border must use #1B6F7B")

        m_chk_on = re.search(r"QCheckBox::indicator:checked\s*\{([^}]+)\}", qss_light)
        self.assertIsNotNone(m_chk_on)
        assert m_chk_on is not None
        self.assertIn("border-color: #1B6F7B", m_chk_on.group(1), "AUD-045: Light QCheckBox::indicator:checked border must use #1B6F7B")

    # ------------------------------------------------------------------
    # AUD-046: Single-key shortcuts opt-out & V double-press confirmation
    # ------------------------------------------------------------------
    def test_aud046_single_key_shortcuts_toggle_and_v_double_press_confirmation(self):
        # 1. Config & storage defaults
        self.assertIn("single_key_shortcuts", storage.DEFAULT_SETTINGS)
        self.assertTrue(storage.DEFAULT_SETTINGS["single_key_shortcuts"])
        cfg_json = json.loads((ROOT / "clinsym_for_anki" / "config.json").read_text(encoding="utf-8"))
        self.assertIs(cfg_json.get("single_key_shortcuts"), True)
        san_off = storage._sanitize_settings({"single_key_shortcuts": False})
        self.assertIs(san_off["single_key_shortcuts"], False)

        # 2. Localized confirmation hint in all 5 languages
        for lang_code in i18n.SUPPORTED_LANGUAGES:
            ui_strs = i18n.get_qbank_ui_strings(lang_code)
            self.assertTrue(
                str(ui_strs.get("reveal_confirm_hint") or "").strip(),
                f"AUD-046: missing reveal_confirm_hint for {lang_code}",
            )

        # 3. SettingsDialog exposes chk_single_key_shortcuts and persists it
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings({"ui_language": "en", "single_key_shortcuts": True})
                sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
                importlib.reload(sd_mod)
                with patch.object(sd_mod.SettingsDialog, "_run_verify"):
                    dlg = sd_mod.SettingsDialog()
                    try:
                        self.assertTrue(hasattr(dlg, "chk_single_key_shortcuts"))
                        self.assertTrue(dlg.chk_single_key_shortcuts.isChecked())
                        dlg.chk_single_key_shortcuts.setChecked(False)
                        dlg._on_save()
                        saved = storage.load_settings()
                        self.assertIs(saved["single_key_shortcuts"], False)
                    finally:
                        dlg.close()

        # 4. Node.js runtime verification of opt-out and V double-press
        if shutil.which("node"):
            js_code = r"""
let appHtml = "";
let cmds = [];
let keydownListeners = [];
function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "", tagName: "DIV", disabled: false, innerHTML: "", textContent: "", value: "", style: {},
    classList: { add(...c){c.forEach(x=>classes.add(x));}, remove(...c){c.forEach(x=>classes.delete(x));}, contains(c){return classes.has(c);} },
    setAttribute(k, v){ attrs[k] = String(v); }, getAttribute(k){ return attrs[k] ?? null; }, removeAttribute(k){ delete attrs[k]; },
    querySelector(){ return null; }, querySelectorAll(){ return []; }, focus(){},
  };
}
const appEl = makeEl("app");
const hintEl = makeEl("revealConfirmHint");
Object.defineProperty(appEl, "innerHTML", { get(){ return appHtml; }, set(v){ appHtml = String(v); } });
global.window = { addEventListener(){}, scrollTo(){}, getSelection(){ return ""; } };
global.document = {
  body: makeEl("body"), documentElement: makeEl("html"), activeElement: null,
  getElementById(id){
    if (id === "app") return appEl;
    if (id === "revealConfirmHint") return hintEl;
    return null;
  },
  querySelector(){ return null; }, querySelectorAll(){ return []; },
  addEventListener(ev, fn){ if (ev === "keydown") keydownListeners.push(fn); },
};
global.pycmd = function(m){ cmds.push(m); };
""" + _qbank_js_clean() + r"""
global.ClinSymApp = window.ClinSymApp;
function fireKey(key) {
  let prevented = false;
  const ev = { key, metaKey: false, ctrlKey: false, altKey: false, isComposing: false, target: { tagName: "DIV" }, preventDefault(){ prevented = true; } };
  keydownListeners.forEach(fn => fn(ev));
  return prevented;
}
function baseState(shortcutsEnabled) {
  return {
    ui_strings: { reveal_confirm_hint: "Press V again within 3s to reveal the solution" },
    ui_language: "en", single_key_shortcuts: shortcutsEnabled, is_generating: false,
    ai_status: { online: true, checking: false },
    pool_stats: { total: 5, matching: 5, remaining: 4 },
    quiz_params: {}, current_index: 1, force_summary: false, collapse_params: true, summary: {},
    slots: [
      { index: 0, status: "ready", submitted: false, strikethrough: [], question: { paziente: {}, parametri_vitali: {}, vignetta_clinica: {}, opzioni: [{letter:"A", testo:"A", corretta:true}] } },
      { index: 1, status: "ready", submitted: false, strikethrough: [], question: { paziente: {}, parametri_vitali: {}, vignetta_clinica: {}, opzioni: [{letter:"A", testo:"A", corretta:true}] } },
    ]
  };
}

// A) single_key_shortcuts === false disables P, A-E, 1-5, K, H, V but keeps ArrowLeft
window.ClinSymApp.updateState(baseState(false));
cmds = [];
["a", "1", "k", "h", "v", "v", "p"].forEach(fireKey);
if (cmds.length !== 0) throw new Error("Single-key shortcuts fired while disabled: " + JSON.stringify(cmds));
fireKey("ArrowLeft");
if (!cmds.some(c => c.startsWith("goto::"))) throw new Error("ArrowLeft stopped working when single_key_shortcuts=false");

// B) single_key_shortcuts === true requires double-press on V
window.ClinSymApp.updateState(baseState(true));
cmds = [];
hintEl.textContent = "";
fireKey("v");
if (cmds.some(c => c.startsWith("reveal_solution"))) throw new Error("First V press revealed solution immediately!");
if (!hintEl.textContent.includes("Press V again")) throw new Error("First V press did not show confirmation hint: " + hintEl.textContent);
fireKey("v");
if (!cmds.some(c => c.startsWith("reveal_solution"))) throw new Error("Second V press did not emit reveal_solution!");
console.log("OK");
"""
            self.assertEqual(_run_node(js_code).strip(), "OK")

    # ------------------------------------------------------------------
    # AUD-047: QBank clamp_dialog_to_screen, resizeEvent on lists, QTabBar scroll, chip wrap
    # ------------------------------------------------------------------
    def test_aud047_qbank_screen_clamp_list_resize_tab_scroll_and_chip_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, _fake_aqt, _fake_utils, app = _make_aqt_stubs_with_real_pyqt6()
            QtCore = mods["aqt.qt"]
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings({"ui_language": "de", "ui_scale": "xlarge"})
                theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
                importlib.reload(theme_mod)
                qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
                importlib.reload(qw_mod)
                hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
                importlib.reload(hd_mod)
                sd_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
                importlib.reload(sd_mod)

                # 1. configure_tab_widget enables scroll buttons while keeping ElideNone
                tabs = mods["aqt.qt"].QTabWidget()
                theme_mod.configure_tab_widget(tabs)
                self.assertTrue(tabs.usesScrollButtons(), "AUD-047: QTabWidget must enable scroll buttons")
                self.assertTrue(tabs.tabBar().usesScrollButtons(), "AUD-047: QTabBar must enable scroll buttons")

                # 2. ClinSymQBankWindow clamps to 1280x800 screen via clamp_dialog_to_screen
                fake_screen = MagicMock()
                fake_screen.availableGeometry.return_value = QtCore.QRect(0, 0, 1280, 800)
                sess = QBankSession(
                    pool_cards=[
                        ExtractedCard(cid=1, nid=1, deck_name="D", model_name="Basic", front_text="F", back_text="B", full_text="F B").to_dict()
                    ],
                    ui_language="en",
                )
                with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"), patch.object(
                    qw_mod.ClinSymQBankWindow, "_load_initial_page"
                ), patch.object(app, "primaryScreen", return_value=fake_screen), patch.object(
                    qw_mod.ClinSymQBankWindow, "screen", return_value=fake_screen
                ):
                    win = qw_mod.ClinSymQBankWindow(sess)
                    try:
                        self.assertLessEqual(win.width(), int(1280 * 0.90), f"AUD-047: QBank width {win.width()} exceeds clamped 1280*0.9")
                        self.assertLessEqual(win.height(), int(800 * 0.88), f"AUD-047: QBank height {win.height()} exceeds clamped 800*0.88")
                    finally:
                        win.close()

                # 3. HistoryDialog & SourcesDialog define resizeEvent + _update_row_size_hints
                self.assertIn("resizeEvent", hd_mod.HistoryDialog.__dict__, "AUD-047: HistoryDialog missing resizeEvent")
                self.assertIn("resizeEvent", sd_mod.SourcesDialog.__dict__, "AUD-047: SourcesDialog missing resizeEvent")
                self.assertTrue(hasattr(hd_mod.HistoryDialog, "_update_row_size_hints"))
                self.assertTrue(hasattr(sd_mod.SourcesDialog, "_update_row_size_hints"))

                # Instantiate both at DE xlarge and trigger resize without crash
                sess.save()
                hdlg = hd_mod.HistoryDialog()
                try:
                    hdlg.resize(680, 480)
                    hdlg._update_row_size_hints()
                    self.assertGreaterEqual(hdlg.list_w.count(), 1)
                finally:
                    hdlg.close()

                fake_svc = MagicMock()
                fake_svc.rag = LocalRAGEngine(LLMClient(), cache_dir=tmp_path / "rag_cache")
                with patch.object(sd_mod, "get_services", return_value=fake_svc):
                    sdlg = sd_mod.SourcesDialog()
                    try:
                        sdlg.resize(680, 500)
                        sdlg._update_row_size_hints()
                    finally:
                        sdlg.close()

        # 4. CSS rules for wrapping tutor chips & ai-chip ellipsis
        m_tutor_chip = re.search(r"\.pill-btn\.tutor-chip\s*\{([^}]+)\}", QBANK_HEAD_CSS)
        self.assertIsNotNone(m_tutor_chip, "AUD-047: missing .pill-btn.tutor-chip CSS rule")
        assert m_tutor_chip is not None
        self.assertIn("height: auto", m_tutor_chip.group(1))
        self.assertIn("white-space: normal", m_tutor_chip.group(1))
        self.assertIn("tutor-chip", QBANK_SCRIPT_JS)

        m_ai_chip = re.search(r"\.ai-chip\s*\{([^}]+)\}", QBANK_HEAD_CSS)
        self.assertIsNotNone(m_ai_chip)
        assert m_ai_chip is not None
        self.assertIn("text-overflow: ellipsis", m_ai_chip.group(1))
        self.assertIn("max-width: 100%", m_ai_chip.group(1))

    def test_sources_and_history_dialogs_rows_visible_after_show_and_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, _fake_aqt, _fake_utils, app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings({"ui_language": "it", "ui_scale": "normal", "active_doc_hashes": ["doc_short", "doc_long"]})
                theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
                importlib.reload(theme_mod)
                hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
                importlib.reload(hd_mod)
                sd_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
                importlib.reload(sd_mod)

                fake_docs = [
                    {
                        "doc_hash": "doc_short",
                        "filename": "Harrison.pdf",
                        "total_pages": 40,
                        "num_chunks": 12,
                        "chapters": [{"page": 1, "title": "Intro"}],
                        "embed_dim": 768,
                        "cache_size_human": "0.8 MB",
                    },
                    {
                        "doc_hash": "doc_long",
                        "filename": (
                            "Linee Guida ESC 2025 per la Diagnosi e la Gestione dello Scompenso Cardiaco "
                            "Acuto e Cronico Edizione Completa Annotata con Appendice Farmacologica.pdf"
                        ),
                        "total_pages": 180,
                        "num_chunks": 64,
                        "chapters": [{"page": 1, "title": "Cap 1"}, {"page": 25, "title": "Cap 2"}],
                        "embed_dim": 0,
                        "cache_size_human": "2.4 MB",
                    },
                ]
                fake_svc = MagicMock()
                fake_svc.rag = MagicMock()
                fake_svc.rag.list_cached_documents.return_value = fake_docs

                with patch.object(sd_mod, "get_services", return_value=fake_svc):
                    sdlg = sd_mod.SourcesDialog()
                    try:
                        sdlg.show()
                        app.processEvents()
                        self.assertEqual(sdlg.list_docs.count(), 2)
                        for idx in range(sdlg.list_docs.count()):
                            rw = sdlg.list_docs.itemWidget(sdlg.list_docs.item(idx))
                            self.assertIsNotNone(rw)
                            assert rw is not None
                            self.assertTrue(rw.isVisible(), f"SourcesDialog row {idx} not visible after show()")
                            self.assertGreaterEqual(
                                rw.geometry().height(),
                                40,
                                f"SourcesDialog row {idx} squashed to height {rw.geometry().height()} after show()",
                            )

                        # Wide vs narrow resize keeps all rows visible and expands long wrapping filename
                        sdlg.resize(960, 560)
                        app.processEvents()
                        wide_long_h = sdlg.list_docs.itemWidget(sdlg.list_docs.item(1)).geometry().height()
                        self.assertGreaterEqual(wide_long_h, 40)

                        sdlg.resize(520, 500)
                        app.processEvents()
                        narrow_long_h = sdlg.list_docs.itemWidget(sdlg.list_docs.item(1)).geometry().height()
                        for idx in range(sdlg.list_docs.count()):
                            rw = sdlg.list_docs.itemWidget(sdlg.list_docs.item(idx))
                            self.assertIsNotNone(rw)
                            assert rw is not None
                            self.assertTrue(rw.isVisible())
                            self.assertGreaterEqual(rw.geometry().height(), 40)
                        self.assertGreater(
                            narrow_long_h,
                            wide_long_h,
                            f"Long filename row did not grow on narrower width ({narrow_long_h} <= {wide_long_h})",
                        )

                        sdlg.resize(820, 560)
                        app.processEvents()
                        for idx in range(sdlg.list_docs.count()):
                            rw = sdlg.list_docs.itemWidget(sdlg.list_docs.item(idx))
                            self.assertIsNotNone(rw)
                            assert rw is not None
                            self.assertTrue(rw.isVisible())
                            self.assertGreaterEqual(rw.geometry().height(), 40)
                    finally:
                        sdlg.close()

                # HistoryDialog: saved session row must also be visible with non-zero height on show() & resize()
                sess = QBankSession(
                    pool_cards=[
                        ExtractedCard(
                            cid=1, nid=1, deck_name="Cardiologia", model_name="Basic", front_text="F", back_text="B", full_text="F B"
                        ).to_dict()
                    ],
                    title="Cardiologia — Scompenso cardiaco acuto e cronico",
                    ui_language="it",
                )
                sess.save()
                hdlg = hd_mod.HistoryDialog()
                try:
                    hdlg.show()
                    app.processEvents()
                    self.assertGreaterEqual(hdlg.list_w.count(), 1)
                    for idx in range(hdlg.list_w.count()):
                        rw = hdlg.list_w.itemWidget(hdlg.list_w.item(idx))
                        self.assertIsNotNone(rw)
                        assert rw is not None
                        self.assertTrue(rw.isVisible(), f"HistoryDialog row {idx} not visible after show()")
                        self.assertGreaterEqual(
                            rw.geometry().height(),
                            40,
                            f"HistoryDialog row {idx} squashed to height {rw.geometry().height()} after show()",
                        )

                    for w, h in ((520, 500), (820, 560)):
                        hdlg.resize(w, h)
                        app.processEvents()
                        for idx in range(hdlg.list_w.count()):
                            rw = hdlg.list_w.itemWidget(hdlg.list_w.item(idx))
                            self.assertIsNotNone(rw)
                            assert rw is not None
                            self.assertTrue(rw.isVisible())
                            self.assertGreaterEqual(rw.geometry().height(), 40)
                finally:
                    hdlg.close()

    # ------------------------------------------------------------------
    # AUD-048: Welcome CTA + footer, Settings Tab 1 link + privacy, cancel discards slot
    # ------------------------------------------------------------------
    def test_aud048_welcome_settings_cta_legal_footer_tab1_privacy_and_cancel_discards_slot(self):
        # 1. Welcome screen offline has Settings CTA and legal footer
        if shutil.which("node"):
            js_code = r"""
let appHtml = "";
function makeEl(id) {
  const attrs = {};
  const classes = new Set();
  return {
    id: id || "", tagName: "DIV", disabled: false, innerHTML: "", textContent: "", value: "", style: {},
    classList: { add(...c){c.forEach(x=>classes.add(x));}, remove(...c){c.forEach(x=>classes.delete(x));}, contains(c){return classes.has(c);} },
    setAttribute(k, v){ attrs[k] = String(v); }, getAttribute(k){ return attrs[k] ?? null; }, removeAttribute(k){ delete attrs[k]; },
    querySelector(){ return null; }, querySelectorAll(){ return []; }, focus(){},
  };
}
const appEl = makeEl("app");
Object.defineProperty(appEl, "innerHTML", { get(){ return appHtml; }, set(v){ appHtml = String(v); } });
global.window = { addEventListener(){}, scrollTo(){}, getSelection(){ return ""; } };
global.document = {
  body: makeEl("body"), documentElement: makeEl("html"), activeElement: null,
  getElementById(id){ return id === "app" ? appEl : null; },
  querySelector(){ return null; }, querySelectorAll(){ return []; }, addEventListener(){},
};
global.pycmd = function(){};
""" + _qbank_js_clean() + r"""
window.ClinSymApp.updateState({
  ui_strings: { btn_settings: "Settings", btn_reprobe: "Check connection", legal_disclaimer: "Educational use only" },
  ui_language: "en", is_generating: false,
  ai_status: { online: false, checking: false },
  pool_stats: { total: 5, matching: 5, remaining: 5 },
  quiz_params: {}, current_index: 0, force_summary: false, summary: {},
  slots: []
});
console.log(appHtml);
"""
            welcome_html = _run_node(js_code)
            self.assertIn('class="legal-footer"', welcome_html, "AUD-048: Welcome screen missing renderLegalFooter()")
            # Check inside the center-state block specifically (not just params drawer)
            m_center = re.search(r'<div class="center-state">.*?</main>', welcome_html, re.S)
            self.assertIsNotNone(m_center)
            assert m_center is not None
            self.assertIn("ClinSymApp.openSettings()", m_center.group(0), "AUD-048: Welcome center-state offline missing Settings CTA")

        # 2. SettingsDialog Tab 1 exposes AI Studio button + 1-line privacy note
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, _fake_aqt, fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings({"ui_language": "en"})
                sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
                importlib.reload(sd_mod)
                with patch.object(sd_mod.SettingsDialog, "_run_verify"):
                    dlg = sd_mod.SettingsDialog()
                    try:
                        self.assertTrue(hasattr(dlg, "btn_ai_studio"), "AUD-048: Tab 1 missing btn_ai_studio")
                        self.assertTrue(hasattr(dlg, "lbl_ai_privacy"), "AUD-048: Tab 1 missing lbl_ai_privacy")
                        dlg.btn_ai_studio.click()
                        fake_utils.openLink.assert_called_with("https://aistudio.google.com/apikey")
                        self.assertIn("Gemini", dlg.lbl_ai_privacy.text())
                    finally:
                        dlg.close()

                # 3. cancel_generation discards the generating slot & releases its used_nids
                qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
                importlib.reload(qw_mod)
                cards = [
                    ExtractedCard(cid=101, nid=501, deck_name="Cardio", model_name="Basic", front_text="F1", back_text="B1", full_text="F1 B1").to_dict(),
                    ExtractedCard(cid=102, nid=502, deck_name="Cardio", model_name="Basic", front_text="F2", back_text="B2", full_text="F2 B2").to_dict(),
                ]
                sess = QBankSession(pool_cards=cards, ui_language="en")
                slot0 = sess.append_next_question_slot(lang="en")
                self.assertIsNotNone(slot0)
                assert slot0 is not None
                slot0.status = "generating"
                self.assertTrue(len(sess.used_nids) > 0)

                win = qw_mod.ClinSymQBankWindow.__new__(qw_mod.ClinSymQBankWindow)
                win._closing = False
                win._web_ready = True
                win.session = sess
                win.settings = {"ui_language": "en"}
                win._gen_slot_index = 0
                win._gen_active = True
                win._gen_worker = None
                win._gen_watchdog = None
                win._stop_active_gen_worker = MagicMock()
                win._push_state_to_web = MagicMock()
                win._safe_save_session = MagicMock()

                win._handle_bridge_cmd("cancel_generation")
                self.assertEqual(len(sess.slots), 0, "AUD-048: cancel_generation left a persistent error slot instead of discarding it")
                self.assertEqual(sess.used_nids, [], "AUD-048: cancel_generation did not release used_nids")
                win._push_state_to_web.assert_called()

    # ------------------------------------------------------------------
    # AUD-051: .vscode/settings.json & test_clinsym_addon.py isolation/skipUnless
    # ------------------------------------------------------------------
    def test_aud051_vscode_unittest_dir_and_isolated_node_skip_tests(self):
        vscode_cfg = json.loads((ROOT / ".vscode" / "settings.json").read_text(encoding="utf-8"))
        args = list(vscode_cfg.get("python.testing.unittestArgs") or [])
        self.assertIn("./tests", args, f"AUD-051: .vscode/settings.json must point -s to ./tests, got {args}")
        self.assertNotIn("./clinsym_for_anki", args)

        main_test_src = (ROOT / "tests" / "test_clinsym_addon.py").read_text(encoding="utf-8")
        tree = ast.parse(main_test_src)
        cls_node = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TestClinSymForAnki"),
            None,
        )
        self.assertIsNotNone(cls_node)
        assert cls_node is not None
        method_names = {n.name for n in cls_node.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("setUp", method_names, "AUD-051: TestClinSymForAnki must define setUp() for state isolation")

        # No silent `if shutil.which("node"):` pass-through; must use @unittest.skipUnless
        self.assertNotIn(
            'if shutil.which("node"):',
            main_test_src,
            "AUD-051: test_clinsym_addon.py still uses silent `if shutil.which('node'):` instead of @unittest.skipUnless",
        )
        skip_node_methods = []
        for fn in cls_node.body:
            if isinstance(fn, ast.FunctionDef):
                for dec in fn.decorator_list:
                    dec_src = ast.get_source_segment(main_test_src, dec) or ""
                    if "skipUnless" in dec_src and "node" in dec_src:
                        skip_node_methods.append(fn.name)
        self.assertGreaterEqual(
            len(skip_node_methods),
            2,
            f"AUD-051: expected >=2 Node.js tests decorated with @unittest.skipUnless, found {skip_node_methods}",
        )

    # ------------------------------------------------------------------
    # AUD-052: build_addon.py EXCLUDE_DIRS before symlink, EXDEV dir, reproducible zip
    # ------------------------------------------------------------------
    def test_aud052_build_addon_excludes_user_files_symlink_exdev_dir_and_reproducible_zip(self):
        import scripts.build_addon as build_mod

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            addon = tmp_path / "clinsym_for_anki"
            (addon / "core").mkdir(parents=True)
            (addon / "user_files").mkdir(parents=True)
            (addon / "__init__.py").write_text("# init\n", encoding="utf-8")
            (addon / "manifest.json").write_text('{"name":"ClinSym"}\n', encoding="utf-8")
            (addon / "config.json").write_text('{"gemini_api_key": ""}\n', encoding="utf-8")
            (addon / "core" / "mod.py").write_text("X = 1\n", encoding="utf-8")

            # 1. Symlink inside excluded user_files/ MUST NOT abort build
            ext_target = tmp_path / "outside.txt"
            ext_target.write_text("ignored", encoding="utf-8")
            (addon / "user_files" / "cache_link").symlink_to(ext_target)

            out_dir = tmp_path / "dist_subdir"
            out_file = out_dir / "out.ankiaddon"

            # 2. mkstemp must use OUTPUT_FILE.parent (not ROOT)
            mkstemp_dirs: list[str] = []
            orig_mkstemp = tempfile.mkstemp

            def _spy_mkstemp(*args, **kwargs):
                mkstemp_dirs.append(str(kwargs.get("dir", "")))
                return orig_mkstemp(*args, **kwargs)

            with patch.object(build_mod, "ROOT", tmp_path), patch.object(
                build_mod, "ADDON_DIR", addon
            ), patch.object(build_mod, "OUTPUT_FILE", out_file), patch.object(
                build_mod.tempfile, "mkstemp", side_effect=_spy_mkstemp
            ):
                built1 = build_mod.build_package()
                self.assertEqual(Path(mkstemp_dirs[-1]).resolve(), out_dir.resolve(), "AUD-052: mkstemp did not use OUTPUT_FILE.parent")
                h1 = hashlib.sha256(built1.read_bytes()).hexdigest()

                with zipfile.ZipFile(built1, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    for zi in zf.infolist():
                        self.assertEqual(zi.date_time, (2025, 1, 1, 0, 0, 0), f"AUD-052: non-deterministic zip timestamp {zi.date_time}")

                # 3. Touch source mtimes and rebuild -> bit-for-bit identical SHA-256
                for p in addon.rglob("*.py"):
                    os.utime(p, (1700000000, 1700000000))
                built2 = build_mod.build_package()
                h2 = hashlib.sha256(built2.read_bytes()).hexdigest()
                self.assertEqual(h1, h2, "AUD-052: rebuild after mtime touch produced different zip SHA-256")

                # 4. Symlink inside included directory (core/) MUST still raise RuntimeError
                (addon / "core" / "bad_link.py").symlink_to(ext_target)
                with self.assertRaises(RuntimeError):
                    build_mod.build_package()


if __name__ == "__main__":
    unittest.main()
