"""Shared test infrastructure for the ClinSym for Anki test suite."""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest.mock import MagicMock, patch
import zlib

ROOT = Path(__file__).resolve().parent.parent
ADDON_DIR = ROOT / "clinsym_for_anki"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Always isolate storage writes away from the real repo user_files/ during test imports
if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _ISOLATED_TEST_TMP_DIR = tempfile.TemporaryDirectory(prefix="clinsym_tests_global_")

    def _cleanup_isolated_tmp_dir() -> None:
        try:
            from clinsym_for_anki.core import logging_utils

            logging_utils.close_log_handlers()
        except Exception:
            pass
        try:
            _ISOLATED_TEST_TMP_DIR.cleanup()
        except OSError:
            pass

    atexit.register(_cleanup_isolated_tmp_dir)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _ISOLATED_TEST_TMP_DIR.name

HAS_NODE = shutil.which("node") is not None
HAS_PYQT6 = importlib.util.find_spec("PyQt6.QtWidgets") is not None
HAS_WEBENGINE = importlib.util.find_spec("PyQt6.QtWebEngineWidgets") is not None

requires_node = unittest.skipUnless(HAS_NODE, "Node.js not available in PATH")
requires_pyqt6 = unittest.skipUnless(HAS_PYQT6, "PyQt6 not available")
requires_webengine = unittest.skipUnless(HAS_WEBENGINE, "PyQt6-WebEngine not available")


@contextlib.contextmanager
def patch_storage_dirs(tmp_path: Path):
    """Redirect all ClinSym storage directories to an isolated temporary path and close log handlers on exit."""
    from clinsym_for_anki.core import logging_utils, storage

    logging_utils.close_log_handlers()
    try:
        with patch.multiple(
            storage,
            USER_FILES_DIR=tmp_path,
            SETTINGS_FILE=tmp_path / "settings.json",
            SESSIONS_DIR=tmp_path / "sessions",
            HISTORY_FILE=tmp_path / "session_history.json",
            MEDIA_CACHE_DIR=tmp_path / "open_media_cache",
            RAG_CACHE_DIR=tmp_path / "rag_cache",
        ):
            yield
    finally:
        logging_utils.close_log_handlers()


def get_qbank_js_clean() -> str:
    """Return raw JavaScript source from QBANK_SCRIPT_JS without surrounding <script> tags."""
    from clinsym_for_anki.ui.qbank_template import QBANK_SCRIPT_JS

    return QBANK_SCRIPT_JS.replace("<script>", "").replace("</script>", "")


def run_node(js_code: str, timeout: float = 15.0) -> str:
    """Execute a JavaScript harness in Node.js and return stdout, failing cleanly on non-zero exit."""
    proc = subprocess.run(
        ["node", "-"],
        input=js_code,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node.js harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def make_aqt_stubs_with_real_pyqt6(*, webview_cls: Any = None, real_mw: bool = False):
    """Build stub `aqt` modules backed by real PyQt6 widgets for headless offscreen testing."""
    if not os.environ.get("DISPLAY"):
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

    if webview_cls is None:

        class _StubWebView(QtWidgets.QWidget):
            loadFinished = QtCore.pyqtSignal(bool)

            def __init__(self, parent=None, *args, **kwargs):
                super().__init__(parent)
                self.eval_calls: list[str] = []
                self.html_calls: list[tuple[str, dict[str, Any]]] = []
                self._bridge_fn = None

            def set_bridge_command(self, fn, ctx):
                self._bridge_fn = fn

            def stdHtml(self, html: str, *args, **kwargs):
                self.html_calls.append((html, dict(kwargs)))

            def eval(self, js: str):
                self.eval_calls.append(js)

            def cleanup(self):
                pass

        webview_cls = _StubWebView

    fake_webview.AnkiWebView = webview_cls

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

    app = QtWidgets.QApplication.instance()
    if app is None:
        if HAS_WEBENGINE:
            QtCore.QCoreApplication.setAttribute(
                QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True
            )
            import PyQt6.QtWebEngineWidgets  # noqa: F401
        app = QtWidgets.QApplication([sys.argv[0] or "clinsym-tests"])

    if real_mw:
        fake_mw = QtWidgets.QMainWindow()
        fake_mw.form = types.SimpleNamespace(menuTools=fake_mw.menuBar().addMenu("Tools"))
        fake_mw._clinsym_tools_menu_added = False
        fake_mw.col = None
        fake_mw.addonManager = MagicMock()
    else:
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

    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


def make_sample_card(
    cid: int = 101,
    nid: int = 201,
    deck_name: str = "Cardiologia::STEMI",
    front_text: str = "Dolore toracico acuto con sopraslivellamento ST in V1-V4",
    back_text: str = "Infarto miocardico acuto con sopraslivellamento ST anteriore (STEMI)",
    tags: list[str] | None = None,
    cloze_targets: list[str] | None = None,
    model_name: str = "Basic",
    **extra: Any,
):
    """Build a realistic ExtractedCard fixture."""
    from clinsym_for_anki.core.card_extractor import ExtractedCard

    kwargs: dict[str, Any] = {
        "cid": cid,
        "nid": nid,
        "deck_name": deck_name,
        "model_name": model_name,
        "tags": list(tags) if tags is not None else ["cardio", "stemi"],
        "front_text": front_text,
        "back_text": back_text,
        "full_text": f"{front_text}\n{back_text}",
        "cloze_targets": list(cloze_targets) if cloze_targets is not None else [],
    }
    kwargs.update(extra)
    return ExtractedCard(**kwargs)


def make_valid_mcq_payload(
    *,
    question_category: str = "diagnosis",
    correct_letter: str = "A",
    titolo: str = "Dolore toracico acuto in Pronto Soccorso",
    domanda: str = "Qual è la diagnosi più probabile?",
    **overrides: Any,
) -> dict[str, Any]:
    """Build a schema-valid 5-option clinical MCQ payload for generator & UI tests."""
    letters = ["A", "B", "C", "D", "E"]
    options_text = {
        "A": "Infarto miocardico anteriore acuto",
        "B": "Pericardite acuta fibrinosa",
        "C": "Embolia polmonare massiva",
        "D": "Dissezione aortica acuta di tipo A",
        "E": "Pneumotorace spontaneo iperteso",
    }
    opzioni = [
        {
            "lettera": ltr,
            "testo": options_text[ltr],
            "corretta": ltr == correct_letter,
            "spiegazione_distrattore": (
                "Compatibile con sopraslivellamento ST anteriore e dolore oppressivo."
                if ltr == correct_letter
                else f"Meno probabile rispetto al quadro ECG acuto anteriore ({ltr})."
            ),
        }
        for ltr in letters
    ]
    payload: dict[str, Any] = {
        "question_category": question_category,
        "titolo_catalogo": titolo,
        "specialita": "Cardiologia",
        "difficolta": "standard",
        "paziente": {
            "iniziali": "G.R.",
            "eta": 62,
            "sesso": "M",
            "setting": "Pronto Soccorso",
            "motivo_ingresso": "Dolore toracico oppressivo retrosternale da 90 minuti",
            "aspetto_generale": "Diaforetico, sofferente",
        },
        "parametri_vitali": {
            "pa_sistolica": 138,
            "pa_diastolica": 84,
            "fc": 98,
            "fr": 20,
            "spo2": 96,
            "temp": 36.7,
        },
        "vignetta_clinica": {
            "presentazione": (
                "Un uomo di 62 anni giunge in Pronto Soccorso per dolore toracico oppressivo retrosternale "
                "insorto a riposo da 90 minuti, irradiato al braccio sinistro e associato a sudorazione fredda."
            ),
            "esame_obiettivo": (
                "Toni cardiaci ritmici, tachicardici, senza soffi. Murmure vescicolare normotrasmesso "
                "senza rumori patologici aggiunti. Polsi periferici simmetrici."
            ),
        },
        "esami_effettuati": [
            {
                "nome": "ECG 12 derivazioni",
                "categoria": "ECG",
                "referto_descrittivo": "Sopraslivellamento del tratto ST di 3 mm in V1-V4 con sottoslivellamento speculare in DII, DIII, aVF.",
                "tabella_valori": [],
                "dati_grafico": {},
                "media_search_query_en": "",
                "media_wiki_hint": "",
            }
        ],
        "domanda": domanda,
        "key_clues": [
            "dolore toracico oppressivo retrosternale",
            "Sopraslivellamento del tratto ST di 3 mm in V1-V4",
        ],
        "attending_tip": "Valuta la distribuzione territoriale del tratto ST sulle derivazioni precordiali.",
        "opzioni": opzioni,
        "spiegazione_clinica": (
            "Il sopraslivellamento ST persistente in V1-V4 con quadro stenocardico tipico indica "
            "un infarto miocardico acuto anteriore (occlusione dell'arteria discendente anteriore)."
        ),
        "punti_chiave": [
            "ECG entro 10 minuti dal primo contatto medico nel dolore toracico acuto.",
            "Derivazioni V1-V4 esplorano la parete anteriore.",
        ],
        "riferimento_linee_guida": "ESC 2023 Acute Coronary Syndromes Guidelines",
    }
    payload.update(overrides)
    return payload


def make_valid_png(width: int = 4, height: int = 4) -> bytes:
    """Create minimal valid RGB PNG bytes without external imaging libraries."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + b"\x80\x80\x80" * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


class MockDecks:
    """Minimal Anki `col.decks` mock counting lookup calls."""

    def __init__(self) -> None:
        self.calls = 0

    def name(self, did: int) -> str:
        self.calls += 1
        return f"Deck::{did}"


class MockNote:
    """Minimal Anki Note mock tracking `note_type()` calls."""

    def __init__(
        self,
        nid: int,
        mid: int,
        fields: list[str],
        tags: list[str],
        nt_counter: list[int],
        model_name: str = "Cloze",
    ) -> None:
        self.id = nid
        self.mid = mid
        self.fields = fields
        self.tags = tags
        self._nt_counter = nt_counter
        self._model_name = model_name

    def note_type(self) -> dict[str, Any]:
        self._nt_counter[0] += 1
        return {"name": self._model_name, "flds": [{"name": "Text"}, {"name": "Extra"}]}


class MockCard:
    """Minimal Anki Card mock."""

    def __init__(
        self,
        cid: int,
        did: int,
        note: MockNote,
        ord_val: int = 0,
        queue: int = 2,
        ivl: int = 30,
        lapses: int = 1,
        ctype: int = 2,
    ) -> None:
        self.id = cid
        self.did = did
        self.nid = note.id
        self.ord = ord_val
        self.queue = queue
        self.ivl = ivl
        self.lapses = lapses
        self.type = ctype
        self.reps = 5
        self._note = note

    def note(self) -> MockNote:
        return self._note


class MockCollection:
    """Minimal Anki Collection mock supporting `get_card()` and `decks.name()`."""

    def __init__(self, cards_map: dict[int, Any]) -> None:
        self.decks = MockDecks()
        self._cards = cards_map

    def get_card(self, cid: int) -> Any:
        return self._cards[cid]


def count_widget_in_layout(layout: Any, target: Any) -> int:
    """Recursively count how many times `target` appears inside a Qt layout tree."""
    count = 0
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is None:
            continue
        if item.widget() is target:
            count += 1
        sub = item.layout()
        if sub is not None:
            count += count_widget_in_layout(sub, target)
    return count


_NODE_BRIDGE_RUNTIME_JS = r"""
const readline = require("readline");
const vm = require("vm");

function makeEl(id, tagName) {
  const attrs = {};
  const cls = new Set();
  return {
    id: id || "",
    tagName: (tagName || "DIV").toUpperCase(),
    innerHTML: "",
    textContent: "",
    value: "",
    checked: false,
    disabled: false,
    tabIndex: 0,
    style: {},
    dataset: {},
    className: "",
    _focused: false,
    _listeners: {},
    classList: {
      add(...xs) { xs.forEach((x) => cls.add(x)); },
      remove(...xs) { xs.forEach((x) => cls.delete(x)); },
      toggle(x, f) {
        if (f === undefined) {
          if (cls.has(x)) { cls.delete(x); return false; }
          cls.add(x); return true;
        }
        if (f) cls.add(x); else cls.delete(x);
        return !!f;
      },
      contains(x) { return cls.has(x); },
      toArray() { return Array.from(cls); },
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k) ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k); },
    addEventListener(ev, fn) { (this._listeners[ev] = this._listeners[ev] || []).push(fn); },
    removeEventListener(ev, fn) {
      if (!this._listeners[ev]) return;
      this._listeners[ev] = this._listeners[ev].filter((x) => x !== fn);
    },
    focus() { this._focused = true; document.activeElement = this; },
    blur() { this._focused = false; if (document.activeElement === this) document.activeElement = document.body; },
    click() {},
    scrollIntoView() {},
    querySelector(sel) { return null; },
    querySelectorAll(sel) { return []; },
    closest(sel) { return null; },
    getBoundingClientRect() { return { top: 0, left: 0, width: 100, height: 30 }; },
  };
}

const byId = {};
const ids = [
  "app", "imgLightbox", "lightboxImg", "lightboxCap", "lightboxMeta",
  "liveAnnouncer", "tutorChatInput", "btnTutorAsk", "btnSubmitAnswer",
];
ids.forEach((id) => { byId[id] = makeEl(id, id === "tutorChatInput" ? "INPUT" : "DIV"); });

const docListeners = {};
const body = makeEl("body", "BODY");
const docEl = makeEl("html", "HTML");
const document = {
  body,
  documentElement: docEl,
  activeElement: body,
  readyState: "complete",
  getElementById(id) {
    if (!byId[id]) byId[id] = makeEl(id, "DIV");
    return byId[id];
  },
  querySelector(sel) {
    if (sel && sel.startsWith("#")) return this.getElementById(sel.slice(1));
    return null;
  },
  querySelectorAll(sel) { return []; },
  createElement(tag) { return makeEl("", tag); },
  addEventListener(ev, fn) { (docListeners[ev] = docListeners[ev] || []).push(fn); },
  removeEventListener(ev, fn) {
    if (!docListeners[ev]) return;
    docListeners[ev] = docListeners[ev].filter((x) => x !== fn);
  },
  getSelection() { return { rangeCount: 0, toString: () => "" }; },
};

const pendingPycmds = [];
const windowObj = {
  document,
  addEventListener(ev, fn) { document.addEventListener(ev, fn); },
  removeEventListener(ev, fn) { document.removeEventListener(ev, fn); },
  requestAnimationFrame(fn) { fn(); return 1; },
  setTimeout(fn) { return 1; },
  clearTimeout() {},
  matchMedia() { return { matches: false }; },
  scrollTo() {},
  getComputedStyle() { return { display: "block", visibility: "visible" }; },
  Intl,
  JSON,
  Math,
  Date,
  RegExp,
  Array,
  Object,
  String,
  Number,
  Boolean,
  Set,
  Map,
  Promise,
  Error,
  TypeError,
  RangeError,
  encodeURIComponent,
  decodeURIComponent,
  isNaN,
  isFinite,
  parseFloat,
  parseInt,
  console,
  pycmd(cmd) {
    pendingPycmds.push(String(cmd));
  },
};
windowObj.window = windowObj;
windowObj.self = windowObj;
windowObj.globalThis = windowObj;
const ctx = vm.createContext(windowObj);

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let req;
  try {
    req = JSON.parse(line);
  } catch (err) {
    process.stdout.write(JSON.stringify({ ok: false, error: "bad_json: " + err.message, pycmds: [] }) + "\n");
    return;
  }
  pendingPycmds.length = 0;
  try {
    const res = vm.runInContext(String(req.code || ""), ctx, { timeout: 5000 });
    let safeRes = null;
    try {
      safeRes = res === undefined ? null : JSON.parse(JSON.stringify(res));
    } catch (_) {
      safeRes = String(res);
    }
    const cmds = pendingPycmds.splice(0, pendingPycmds.length);
    process.stdout.write(JSON.stringify({ ok: true, result: safeRes, pycmds: cmds }) + "\n");
  } catch (err) {
    const cmds = pendingPycmds.splice(0, pendingPycmds.length);
    process.stdout.write(
      JSON.stringify({
        ok: false,
        error: (err && err.stack) ? err.stack : String(err),
        pycmds: cmds,
      }) + "\n"
    );
  }
});
"""


def build_live_node_webview_class():
    """Return an AnkiWebView subclass backed by a live persistent Node.js JS runtime.

    Executes the real `QBANK_SCRIPT_JS` + `build_initial_qbank_bootstrap_js` inside Node.js,
    evaluates every `self.web.eval(...)` call emitted by `ClinSymQBankWindow`, and routes every
    `pycmd(...)` emitted by JS directly back into `ClinSymQBankWindow._on_bridge_cmd(...)`.
    """
    from PyQt6 import QtCore, QtWidgets

    class LiveNodeWebView(QtWidgets.QWidget):
        loadFinished = QtCore.pyqtSignal(bool)

        def __init__(self, parent=None, *args, **kwargs):
            super().__init__(parent)
            self._bridge_fn = None
            self.eval_calls: list[str] = []
            self.pycmd_log: list[str] = []
            self._proc = subprocess.Popen(
                ["node", "-e", _NODE_BRIDGE_RUNTIME_JS],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

        def set_bridge_command(self, fn, ctx):
            self._bridge_fn = fn

        def _rpc(self, js_code: str, *, dispatch_pycmd: bool = True) -> Any:
            if self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("LiveNodeWebView process is closed")
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps({"code": js_code}) + "\n")
            self._proc.stdin.flush()
            raw_line = self._proc.stdout.readline()
            if not raw_line:
                err_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"LiveNodeWebView EOF: {err_out}")
            resp = json.loads(raw_line)
            if not resp.get("ok"):
                raise AssertionError(f"JS execution error in LiveNodeWebView:\n{resp.get('error')}")
            cmds = resp.get("pycmds") or []
            if dispatch_pycmd and cmds and self._bridge_fn is not None:
                for cmd in cmds:
                    self.pycmd_log.append(cmd)
                    self._bridge_fn(cmd)
            return resp.get("result")

        def stdHtml(self, html: str, head: str = "", *args, **kwargs):
            import re

            scripts = re.findall(r"<script[^>]*>(.*?)</script>", head or "", flags=re.DOTALL)
            for script in scripts:
                self._rpc(script, dispatch_pycmd=True)
            self.loadFinished.emit(True)

        def eval(self, js: str):
            self.eval_calls.append(js)
            return self._rpc(js, dispatch_pycmd=True)

        def run_js(self, js: str) -> Any:
            """Execute arbitrary JS in the live page (e.g., simulate user action calling ClinSymApp)."""
            return self._rpc(js, dispatch_pycmd=True)

        def cleanup(self):
            proc = self._proc
            self._proc = None
            if proc is not None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass

    return LiveNodeWebView
