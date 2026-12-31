"""
TDD regression suite for Round 1 Gatekeeper NO-GO blockers:
- GATE-R1-001: CI Verify repository hygiene must allow .vscode/settings.json while blocking add-on runtime settings.json & user_files/*
- GATE-R1-002: Iterative fixed-point Markdown link stripping in ssm_generator + per-turn verified_urls whitelist & fail-closed formatChatText() in qbank_template/qbank_window/session_manager
"""

from __future__ import annotations

import atexit as _atexit
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _GATE_R1_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_GATE_R1_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _GATE_R1_TMP_DIR.name

from clinsym_for_anki.core import ssm_generator, storage
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS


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


def _sample_question() -> dict:
    return {
        "paziente": {"iniziali": "M.R.", "eta": 64, "sesso": "M"},
        "parametri_vitali": {"pa_sistolica": 120, "pa_diastolica": 75, "fc": 82},
        "vignetta_clinica": {
            "presentazione_e_anamnesi": "Chest discomfort on exertion.",
            "esame_obiettivo": "Regular heart sounds.",
        },
        "esami_effettuati": [],
        "domanda": "Most appropriate next step?",
        "opzioni": [
            {"letter": "A", "testo": "Option A", "corretta": True, "spiegazione": "Correct"},
            {"letter": "B", "testo": "Option B", "corretta": False, "spiegazione": "Wrong B"},
            {"letter": "C", "testo": "Option C", "corretta": False, "spiegazione": "Wrong C"},
            {"letter": "D", "testo": "Option D", "corretta": False, "spiegazione": "Wrong D"},
            {"letter": "E", "testo": "Option E", "corretta": False, "spiegazione": "Wrong E"},
        ],
        "correct_letter": "A",
        "correct_text": "Option A",
        "perla_clinica": "Key pearl.",
        "source_cards": [],
        "sources": [],
    }


def _extract_qbank_js_clean() -> str:
    return QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")


def _run_node(js_code: str) -> str:
    proc = subprocess.run(
        ["node", "-"],
        input=js_code,
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node.js failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def _make_aqt_stubs_with_real_pyqt6():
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
    fake_hooks.profile_did_open = _HookList()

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
    return mods, fake_aqt, app


class TestGateR1Fixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # GATE-R1-001: CI Verify repository hygiene
    # ------------------------------------------------------------------
    def test_gate_r1_001_ci_hygiene_allows_vscode_settings_and_blocks_runtime_settings(self):
        ci_txt = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        m_hygiene = re.search(
            r"name:\s*Verify repository hygiene\s+run:\s*\|\s+python\s+-B\s+-c\s+\"(.*?)\"",
            ci_txt,
            re.DOTALL,
        )
        self.assertIsNotNone(m_hygiene, "Verify repository hygiene snippet not found in ci.yml")
        hygiene_script = textwrap.dedent(m_hygiene.group(1)).strip()

        # Real repository tracks .vscode/settings.json and must pass CI hygiene
        proc = subprocess.run(
            [sys.executable, "-B", "-c", hygiene_script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"GATE-R1-001: ci.yml hygiene script failed on repo:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )
        self.assertIn("Repository hygiene OK", proc.stdout)

        # Verify add-on runtime settings & user_files artifacts are still blocked
        for bad_file in (
            "clinsym_for_anki/user_files/settings.json",
            "clinsym_for_anki/settings.json",
            "settings.json",
            "clinsym_for_anki/user_files/session_history.json",
            "clinsym_for_anki/user_files/rag_cache/rag_fts5.sqlite3",
        ):
            wrapper = (
                "import subprocess\n"
                f"_FAKE = ['.vscode/settings.json', 'clinsym_for_anki/user_files/.gitkeep', {bad_file!r}]\n"
                "subprocess.check_output = lambda *a, **kw: '\\n'.join(_FAKE) + '\\n'\n"
                f"exec({hygiene_script!r}, {{}})\n"
            )
            bad_proc = subprocess.run(
                [sys.executable, "-B", "-c", wrapper],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            self.assertNotEqual(
                bad_proc.returncode,
                0,
                f"GATE-R1-001: ci.yml hygiene failed to reject {bad_file!r}",
            )

    # ------------------------------------------------------------------
    # GATE-R1-002 (Python): Iterative fixed-point Markdown link stripping
    # ------------------------------------------------------------------
    def test_gate_r1_002_python_strip_markdown_links_iterative_and_edge_cases(self):
        q = _sample_question()

        nested_payload = (
            "Consulta [[Linee Guida ESC 2025](https://a.example)](https://evil-phish.example/steal) per dettagli. "
            "Triplo [[[ESC](https://a.example)](https://b.example)](https://evil.example/c). "
            "Lungo [" + ("A" * 300) + "](https://evil.example/long). "
            "Parentesi [Shock](https://evil.example/wiki/Shock_(circulatory)) e [X](https://evil.example/a((b))c). "
            "Multipli [see [a](https://a.example) and [b](https://b.example)](https://evil.example/x)."
        )

        # 1. use_web_search=False via answer_ssm_tutor_chat()
        fake_llm_no_web = MagicMock(spec=LLMClient)
        fake_llm_no_web.chat.return_value = nested_payload
        ans_no_web = ssm_generator.answer_ssm_tutor_chat(
            llm=fake_llm_no_web,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Dettagli?",
            lang="it",
            use_web_search=False,
        )
        for bad_tok in (
            "evil-phish.example",
            "evil.example",
            "a.example",
            "b.example",
            "](https://",
        ):
            self.assertNotIn(bad_tok, ans_no_web, f"GATE-R1-002: leaked {bad_tok!r} in:\n{ans_no_web}")
        self.assertIn("Linee Guida ESC 2025", ans_no_web)
        self.assertIn("Triplo ESC.", ans_no_web)
        self.assertIn("Parentesi Shock e X.", ans_no_web)
        self.assertIn("Multipli see a and b.", ans_no_web)

        # 2. answer_ssm_tutor_chat_with_sources() with use_web_search=False returns [] verified_urls
        ans_nw2, urls_nw2 = ssm_generator.answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_no_web,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Dettagli?",
            lang="it",
            use_web_search=False,
        )
        self.assertEqual(urls_nw2, [])
        self.assertNotIn("evil-phish.example", ans_nw2)

        # 3. answer_ssm_tutor_chat_with_sources() with use_web_search=True returns verified https URLs only
        fake_llm_web = MagicMock(spec=LLMClient)
        fake_llm_web.chat_with_search.return_value = (
            nested_payload,
            [
                {
                    "title": "Shock (circulatory)",
                    "url": "https://en.wikipedia.org/wiki/Shock_(circulatory)",
                    "domain": "en.wikipedia.org",
                },
                {
                    "title": "Insecure HTTP",
                    "url": "http://insecure.example/page",
                    "domain": "insecure.example",
                },
            ],
        )
        ans_web, urls_web = ssm_generator.answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_web,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Dettagli?",
            lang="it",
            use_web_search=True,
        )
        self.assertEqual(urls_web, ["https://en.wikipedia.org/wiki/Shock_%28circulatory%29"])
        self.assertNotIn("evil-phish.example", ans_web)
        self.assertNotIn("insecure.example", ans_web)
        self.assertIn("[Shock (circulatory)](https://en.wikipedia.org/wiki/Shock_%28circulatory%29)", ans_web)

        # 4. Anti-ReDoS sanity check on long unclosed link payload
        fake_llm_redos = MagicMock(spec=LLMClient)
        fake_llm_redos.chat.return_value = "[a](https://" + ("a" * 5000)
        t0 = time.monotonic()
        _ = ssm_generator.answer_ssm_tutor_chat(
            llm=fake_llm_redos,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="ReDoS?",
            lang="en",
            use_web_search=False,
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5, f"GATE-R1-002: Markdown link stripping took too long ({elapsed:.3f}s)")

    # ------------------------------------------------------------------
    # GATE-R1-002 (Storage & Window): verified_urls roundtrip & _on_tutor_reply
    # ------------------------------------------------------------------
    def test_gate_r1_002_session_roundtrip_preserves_verified_urls_and_tutor_reply(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            with _patch_storage_dirs(tmp_path):
                slot = SessionQuestionSlot(
                    index=0,
                    status="ready",
                    question=_sample_question(),
                    submitted=True,
                    selected_letter="A",
                    is_correct=True,
                    tutor_chat=[
                        {
                            "q": "Q1",
                            "a": "Verified [ESC](https://www.escardio.org/guidelines)",
                            "verified_urls": [
                                "https://www.escardio.org/guidelines",
                                "http://insecure.example/drop-me",
                                "https://bad url with spaces.example/",
                            ],
                        },
                        {
                            "q": "Q2",
                            "a": "No web sources",
                        },
                    ],
                )
                sess = QBankSession(
                    session_id="sess_gate_r1_002",
                    title="Test",
                    pool_cards=[{"nid": 1, "cid": 1, "deck_name": "Med", "full_text": "Card"}],
                    slots=[slot],
                )
                sess.save()

                loaded = QBankSession.load("sess_gate_r1_002")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                turns = loaded.slots[0].tutor_chat
                self.assertEqual(len(turns), 2)
                self.assertEqual(
                    turns[0].get("verified_urls"),
                    ["https://www.escardio.org/guidelines"],
                    "GATE-R1-002: QBankSession.load() must preserve valid https verified_urls and drop invalid ones",
                )
                self.assertNotIn("verified_urls", turns[1])

                # Also verify ClinSymQBankWindow._on_tutor_reply stores verified_urls and forwards them to patchTutorChat
                mods, _fake_aqt, _app = _make_aqt_stubs_with_real_pyqt6()
                with patch.dict(sys.modules, mods):
                    qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
                    importlib.reload(qw_mod)
                    win = qw_mod.ClinSymQBankWindow.__new__(qw_mod.ClinSymQBankWindow)
                    win._closing = False
                    win.session = loaded
                    win._chat_active_req_ids = {}
                    win._chat_watchdogs = {}
                    win._chat_pending_keys = set()
                    win._chat_workers = {}
                    win._safe_save_session = MagicMock()
                    eval_calls: list[str] = []
                    win._eval_web_patch = eval_calls.append

                    skey = win._slot_key(loaded.slots[0])
                    win._chat_active_req_ids[skey] = 7
                    win._on_tutor_reply(
                        7,
                        skey,
                        "Guidelines?",
                        "See [ESC](https://www.escardio.org/g)",
                        ["https://www.escardio.org/g", "http://bad.example/x"],
                    )
                    last_turn = loaded.slots[0].tutor_chat[-1]
                    self.assertEqual(last_turn.get("verified_urls"), ["https://www.escardio.org/g"])
                    self.assertTrue(any("verified_urls" in call and "patchTutorChat" in call for call in eval_calls))

                    # Error / 4-arg call without verified_urls must omit verified_urls
                    win._chat_active_req_ids[skey] = 8
                    win._on_tutor_reply(8, skey, "Err?", "Timed out.")
                    err_turn = loaded.slots[0].tutor_chat[-1]
                    self.assertNotIn("verified_urls", err_turn)

    # ------------------------------------------------------------------
    # GATE-R1-002 (JS & End-to-End Python -> JS): formatChatText whitelist
    # ------------------------------------------------------------------
    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_gate_r1_002_js_format_chat_text_enforces_whitelist_and_fail_closed(self):
        # First produce real Python Tutor outputs for E2E Python -> JS check
        q = _sample_question()
        phish_payload = "Consulta [[Linee Guida ESC 2025](https://a.example)](https://evil-phish.example/steal) per dettagli."

        fake_llm_nw = MagicMock(spec=LLMClient)
        fake_llm_nw.chat.return_value = phish_payload
        e2e_ans_nw, e2e_urls_nw = ssm_generator.answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_nw,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Spiega",
            lang="it",
            use_web_search=False,
        )

        fake_llm_w = MagicMock(spec=LLMClient)
        fake_llm_w.chat_with_search.return_value = (
            phish_payload,
            [{"title": "ESC Guidelines", "url": "https://www.escardio.org/guidelines", "domain": "escardio.org"}],
        )
        e2e_ans_w, e2e_urls_w = ssm_generator.answer_ssm_tutor_chat_with_sources(
            llm=fake_llm_w,
            model="gemini::gemini-2.5-flash",
            question=q,
            selected_letter="A",
            chat_history=[],
            user_message="Spiega",
            lang="it",
            use_web_search=True,
        )

        js_body = _extract_qbank_js_clean()
        # Extract renderInlineMarkdown/renderMarkdown/formatChatText directly for unit check too
        idx_start = js_body.index("function renderInlineMarkdown(")
        idx_end = js_body.index("function safeDataUri(")
        md_slice = js_body[idx_start:idx_end]

        js_harness = (
            r"""
function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
function tokenizeMathSegments(s) { return [{ type: "text", text: String(s || "") }]; }
function renderLatexExpr(tex) { return { html: esc(tex), plain: String(tex) }; }
function ico(n) { return "[ICO:" + n + "]"; }
"""
            + md_slice
            + r"""
const directNoArg = formatChatText("Consulta [Linee Guida](https://evil-phish.example/steal)");
if (directNoArg.includes("data-url=") || directNoArg.includes("openUrl")) {
  console.error("FAIL: formatChatText(raw) without allowedUrls must block links:", directNoArg);
  process.exit(10);
}
const directEmpty = formatChatText("Consulta [[Linee Guida](https://a.example)](https://evil-phish.example/steal)", []);
if (directEmpty.includes("data-url=") || directEmpty.includes("openUrl")) {
  console.error("FAIL: formatChatText(raw, []) must block nested links:", directEmpty);
  process.exit(11);
}
const directWhitelisted = formatChatText(
  "Bad [Phish](https://evil-phish.example/steal) Good [ESC](https://www.escardio.org/guidelines)",
  ["https://www.escardio.org/guidelines"]
);
if (directWhitelisted.includes('data-url="https://evil-phish.example/steal"')) {
  console.error("FAIL: unverified URL slipped past formatChatText whitelist:", directWhitelisted);
  process.exit(12);
}
if (!directWhitelisted.includes('data-url="https://www.escardio.org/guidelines"')) {
  console.error("FAIL: verified URL was not rendered clickable:", directWhitelisted);
  process.exit(13);
}
console.log("DIRECT_OK");
"""
        )
        out_direct = _run_node(js_harness)
        self.assertIn("DIRECT_OK", out_direct)

        # Now test full QBANK_SCRIPT_JS renderApp() (renderDebriefSection) AND patchTutorChat()
        full_js = (
            r"""
let appHtml = "";
let chatLogHtml = "";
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
const chatLogEl = makeEl("tutorChatLog");
Object.defineProperty(chatLogEl, "innerHTML", { get(){ return chatLogHtml; }, set(v){ chatLogHtml = String(v); } });
global.window = { addEventListener(){}, scrollTo(){}, getSelection(){ return ""; } };
global.document = {
  body: makeEl("body"), documentElement: makeEl("html"), activeElement: null,
  getElementById(id){ if (id === "app") return appEl; if (id === "tutorChatLog") return chatLogEl; return null; },
  querySelector(){ return null; }, querySelectorAll(){ return []; }, addEventListener(){},
};
global.pycmd = function(){};
"""
            + js_body
            + f"""
const e2eNoWebTurn = {json.dumps({"q": "No web", "a": e2e_ans_nw, "verified_urls": e2e_urls_nw})};
const e2eWebTurn = {json.dumps({"q": "With web", "a": e2e_ans_w, "verified_urls": e2e_urls_w})};
const sampleState = {{
  ui_strings: {{}}, ui_language: "en", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 1, matching: 1, remaining: 1 }},
  quiz_params: {{ card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "en" }},
  current_index: 0, force_summary: false, summary: {{}},
  slots: [{{
    index: 0, status: "ready", submitted: true, selected_letter: "A", is_correct: true, strikethrough: [],
    tutor_chat: [
      {{ q: "Unverified turn", a: "See [Phish](https://evil-phish.example/steal)" }},
      {{
        q: "Verified turn",
        a: "Avoid [Phish](https://evil-phish.example/steal) and read [ESC](https://www.escardio.org/guidelines)",
        verified_urls: ["https://www.escardio.org/guidelines"]
      }}
    ],
    question: {{
      paziente: {{ iniziali: "A.B.", eta: 50, sesso: "M" }}, parametri_vitali: {{}}, vignetta_clinica: {{}},
      opzioni: [{{ letter: "A", testo: "Opt A", corretta: true }}], correct_letter: "A", correct_text: "Opt A",
      sources: [], source_cards: [],
    }}
  }}]
}};
window.ClinSymApp.updateState(sampleState);
if (appHtml.includes('data-url="https://evil-phish.example/steal"')) {{
  console.error("FAIL: renderDebriefSection rendered unverified phishing link:", appHtml);
  process.exit(20);
}}
if (!appHtml.includes('data-url="https://www.escardio.org/guidelines"') || !appHtml.includes('title="https://www.escardio.org/guidelines"')) {{
  console.error("FAIL: renderDebriefSection omitted verified Tutor link:", appHtml);
  process.exit(21);
}}

// Test patchTutorChat() with unverified turn + E2E Python outputs
window.ClinSymApp.patchTutorChat(0, [
  {{ q: "Direct raw", a: "See [Phish](https://evil-phish.example/steal)" }},
  e2eNoWebTurn,
  e2eWebTurn
], []);
if (chatLogHtml.includes('data-url="https://evil-phish.example/steal"') || chatLogHtml.includes('data-url="https://a.example"')) {{
  console.error("FAIL: patchTutorChat rendered phishing link:", chatLogHtml);
  process.exit(22);
}}
if (!chatLogHtml.includes('data-url="https://www.escardio.org/guidelines"')) {{
  console.error("FAIL: patchTutorChat omitted verified E2E Tutor link:", chatLogHtml);
  process.exit(23);
}}
console.log("FULL_DOM_OK");
"""
        )
        out_full = _run_node(full_js)
        self.assertIn("FULL_DOM_OK", out_full)


if __name__ == "__main__":
    unittest.main()
