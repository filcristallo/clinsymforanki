"""Tests for ClinSymQBankWindow behavior and live Python <-> WebView JS bridge integration."""

from __future__ import annotations

import base64
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import logging_utils, storage
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from tests._helpers import (
    build_live_node_webview_class,
    make_aqt_stubs_with_real_pyqt6,
    make_sample_card,
    patch_storage_dirs,
    requires_node,
    requires_pyqt6,
    requires_webengine,
)


def _make_ready_slot_question() -> dict:
    """Build a normalized ready question matching ClinSymQBankWindow & ClinSymApp schema."""
    return {
        "question_category": "diagnosis",
        "question_language": "en",
        "source_mode": "cards_only",
        "titolo_catalogo": "Acute Anterior Chest Pain",
        "specialita": "Cardiology",
        "difficolta": "Intermedio",
        "correct_letter": "A",
        "correct_text": "Anterior STEMI",
        "paziente": {
            "iniziali": "J.D.",
            "eta": 62,
            "sesso": "M",
            "reparto": "Emergency Department",
            "codice_triage": "Orange",
            "motivo_ingresso": "Crushing substernal chest pain",
            "aspetto_generale": "Diaphoretic",
        },
        "parametri_vitali": {
            "pa_sistolica": 138,
            "pa_diastolica": 84,
            "fc": 98,
            "fr": 20,
            "spo2": 96,
            "tc": 36.7,
            "gcs": 15,
        },
        "vignetta_clinica": {
            "presentazione_e_anamnesi": "A 62-year-old man presents with crushing substernal chest pain radiating to the left arm.",
            "esame_obiettivo": "Regular tachycardia, clear lungs bilaterally.",
        },
        "esami_effettuati": [
            {
                "titolo_esame": "Arterial Blood Gas",
                "categoria": "Emogasanalisi",
                "tipo_grafico": "ega",
                "referto_descrittivo": "Mild hypoxemia.",
                "valori_tabella": [
                    {"parametro": "pH", "valore": "7.38", "unita": "", "range_rif": "7.35-7.45", "flag": "N"},
                    {"parametro": "PaO2", "valore": "72", "unita": "mmHg", "range_rif": "80-100", "flag": "L"},
                ],
                "dati_grafico": {"ega_ph": 7.38, "ega_paco2": 40.0, "ega_hco3": 23.0, "ega_pao2": 72.0},
            }
        ],
        "domanda": "Which of the following is the most likely diagnosis?",
        "key_clues": ["crushing substernal chest pain"],
        "attending_tip": "Evaluate the ECG territory and onset timing.",
        "opzioni": [
            {"letter": "A", "testo": "Anterior STEMI", "corretta": True, "spiegazione": "Classic ST-elevation MI."},
            {"letter": "B", "testo": "Acute pericarditis", "corretta": False, "spiegazione": "Diffuse ST changes expected."},
            {"letter": "C", "testo": "Pulmonary embolism", "corretta": False, "spiegazione": "Less likely."},
            {"letter": "D", "testo": "Aortic dissection", "corretta": False, "spiegazione": "Symmetric pulses."},
            {"letter": "E", "testo": "Tension pneumothorax", "corretta": False, "spiegazione": "Clear breath sounds."},
        ],
        "sintesi_diagnostico_terapeutica": "Urgent reperfusion therapy via primary PCI.",
        "perla_clinica": "Obtain a 12-lead ECG within 10 minutes.",
        "collegamento_flashcard": "Matches selected Cardiology flashcard.",
        "spiegazione_fonti_integrata": "",
        "source_cards": [{"nid": 201, "deck_name": "Cardiology", "front_preview": "Anterior STEMI"}],
    }


@requires_pyqt6
class TestQBankWindowBehavior(unittest.TestCase):
    """Unit & behavioral tests for ClinSymQBankWindow, workers, URL validation, and payloads."""

    def test_is_safe_external_url_strict_https_port_ldh_and_private_ip_guards(self):
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            for good in (
                "https://www.escardio.org/Guidelines",
                "https://en.wikipedia.org/wiki/Shock_(circulatory)",
                "https://www.escardio.org:443/x",
                "https://a.example.com/path",
            ):
                self.assertTrue(qw_mod._is_safe_external_url(good), f"Valid URL rejected: {good}")

            for bad in (
                "javascript:alert(1)",
                "file:///etc/passwd",
                "data:text/html,<h1>x</h1>",
                "http://example.com/",
                "http://127.0.0.1/",
                "https://169.254.169.254/latest/meta-data/",
                "https://[::1]/",
                "https://[::ffff:127.0.0.1]/",
                "https://2130706433/",
                "https://0x7f000001/",
                "https://user:pass@example.com/",
                "https://metadata/",
                "https://example.com/a\\b",
                "https://example.com/a\nb",
                "https://example.com:22/",
                "https://example.com:0/",
                "https://example.com:8443/",
                "https://.com/",
                'https://evil"onclick=1.com/',
                "https://evil\u200b.com/",
                "https://a..b.com/",
                "https://-bad.com/",
                "https://bad-.com/",
                "https://localhost.localdomain/",
                "https://sub.localdomain/",
            ):
                self.assertFalse(qw_mod._is_safe_external_url(bad), f"Unsafe URL accepted: {bad}")

    def test_format_previous_stems_and_build_payload_ega_lang_plotted_keys_and_normalization_order(self):
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings({"ui_language": "it", "question_language": "en", "guideline_profile": "auto"})
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            # _format_previous_stems includes demographics, category, answer, skips non-ready & excluded
            slots = [
                types.SimpleNamespace(
                    index=0,
                    status="ready",
                    question={
                        "titolo_catalogo": "Dispnea acuta",
                        "question_category": "therapy",
                        "correct_text": "Furosemide 40 mg EV",
                        "paziente": {"iniziali": "Sig. A.B.", "eta": 64, "sesso": "M"},
                    },
                ),
                types.SimpleNamespace(index=1, status="ready", question={"titolo_catalogo": "Cefalea", "paziente": {}}),
                types.SimpleNamespace(index=2, status="generating", question={"titolo_catalogo": "Skip", "paziente": {}}),
                types.SimpleNamespace(index=3, status="ready", question={"titolo_catalogo": "Excluded", "paziente": {}}),
            ]
            stems = qw_mod._format_previous_stems(slots, exclude_idx=3)
            self.assertEqual(len(stems), 2)
            self.assertIn("Dispnea acuta [patient: Sig. A.B., 64y, M]", stems[0])
            self.assertIn("cat=therapy", stems[0])
            self.assertIn("answer=Furosemide 40 mg EV", stems[0])
            self.assertEqual(stems[1], "Cefalea")

            # _build_active_question_payload normalizes BEFORE render_patient_svg, uses question_language for EGA SVG, and sets _ega_plotted_keys
            call_order: list[str] = []
            orig_norm = qw_mod.normalize_exam_reports
            orig_pat_svg = qw_mod.render_patient_svg

            def _spy_norm(*a, **kw):
                call_order.append("normalize_exam_reports")
                return orig_norm(*a, **kw)

            def _spy_svg(*a, **kw):
                call_order.append("render_patient_svg")
                return orig_pat_svg(*a, **kw)

            win = qw_mod.ClinSymQBankWindow.__new__(qw_mod.ClinSymQBankWindow)
            win.settings = storage.load_settings()

            # Behavioral check for _settings_for_ai_worker() preserving raw "auto" guideline_profile
            worker_settings = win._settings_for_ai_worker()
            self.assertEqual(worker_settings["guideline_profile"], "auto")

            q = _make_ready_slot_question()
            with patch.object(qw_mod, "normalize_exam_reports", side_effect=_spy_norm), patch.object(
                qw_mod, "render_patient_svg", side_effect=_spy_svg
            ):
                built = win._build_active_question_payload(q, is_dark=False, ui_lang="it", question_lang="en")

            self.assertEqual(call_order[:2], ["normalize_exam_reports", "render_patient_svg"])
            rep0 = built["esami_effettuati"][0]
            self.assertTrue(rep0["_ega_svg_uri"].startswith("data:image/svg+xml;base64,"))
            svg_xml = base64.b64decode(rep0["_ega_svg_uri"].split(",", 1)[1]).decode("utf-8")
            self.assertIn("BLOOD GAS", svg_xml.upper())
            self.assertNotIn("EMOGASANALISI", svg_xml.upper())
            self.assertIn("ph", rep0["_ega_plotted_keys"])
            self.assertIn("pao2", rep0["_ega_plotted_keys"])

    def test_tutor_chat_worker_gates_web_search_on_source_mode_behaviorally(self):
        """Behavioral replacement for Finding #4 source grep: executes _TutorChatWorker.run() directly."""
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            cases = [
                ("cards_only", "hybrid", True, False),
                ("cards_rag", "hybrid", True, False),
                ("hybrid", "cards_only", True, True),
                ("hybrid", "hybrid", False, False),
            ]
            for q_mode, param_mode, web_enabled, expected_allow_web in cases:
                q = _make_ready_slot_question()
                q["source_mode"] = q_mode
                settings = {
                    "ui_language": "en",
                    "gemini_api_key": "AIzaSyTutorWorkerTestKey12345678",
                    "selected_model": "gemini::gemini-2.5-flash",
                    "gemini_web_search_enabled": web_enabled,
                    "guideline_profile": "auto",
                    "guideline_conflict_mode": "local_priority",
                }
                worker = qw_mod._TutorChatWorker(
                    req_id=1,
                    slot_key="slot_1",
                    question=q,
                    selected_letter="A",
                    history=[],
                    user_message="Why PCI?",
                    settings=settings,
                    quiz_params={"source_mode": param_mode, "question_language": "en"},
                )
                emitted: list[tuple] = []
                worker.reply_ready.connect(lambda *args: emitted.append(args))

                with patch.object(
                    qw_mod,
                    "answer_ssm_tutor_chat_with_sources",
                    return_value=("Clinical reply.", ["https://www.escardio.org/g"]),
                ) as mock_tutor:
                    worker.run()

                mock_tutor.assert_called_once()
                kw = mock_tutor.call_args.kwargs
                self.assertEqual(kw["use_web_search"], expected_allow_web, f"Failed for q_mode={q_mode}, web={web_enabled}")
                self.assertEqual(kw["source_mode"], q_mode)
                self.assertEqual(kw["guideline_profile"], "auto")
                self.assertEqual(len(emitted), 1)
                self.assertEqual(emitted[0][3], "Clinical reply.")

    def test_window_clamp_incremental_patches_worker_locks_and_bridge_error_logging(self):
        mods, fake_aqt, _fake_utils, app = make_aqt_stubs_with_real_pyqt6()
        QtCore = mods["aqt.qt"]
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings({"ui_language": "it"})
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(qw_mod)
            importlib.reload(sd_mod)
            importlib.reload(src_mod)

            # 1. All UI workers attach LLM under lock & close on request_stop
            for w in (qw_mod._AIProbeWorker(1, {}), sd_mod._VerifyWorker(1, {}), src_mod._IndexWorker([], MagicMock(), {})):
                fake_llm = MagicMock(spec=LLMClient)
                self.assertTrue(w._attach_llm(fake_llm))
                w.request_stop()
                fake_llm.close.assert_called_once()
                fake_llm2 = MagicMock(spec=LLMClient)
                self.assertFalse(w._attach_llm(fake_llm2))
                fake_llm2.close.assert_called_once()

            # 2. Screen clamping, WA_DeleteOnClose, ui_language sync, notify_settings_changed AI probe skip
            fake_screen = MagicMock()
            fake_screen.availableGeometry.return_value = QtCore.QRect(0, 0, 1280, 800)
            sess = QBankSession.create_from_cards([make_sample_card()], title="ClampTest", settings={"ui_language": "en"})
            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status") as mock_probe, patch.object(
                qw_mod.ClinSymQBankWindow, "_load_initial_page"
            ), patch.object(app, "primaryScreen", return_value=fake_screen), patch.object(
                qw_mod.ClinSymQBankWindow, "screen", return_value=fake_screen
            ):
                win = qw_mod.ClinSymQBankWindow(sess)
                try:
                    self.assertEqual(sess.ui_language, "it")
                    wa = getattr(fake_aqt.qt.Qt, "WidgetAttribute", fake_aqt.qt.Qt)
                    self.assertTrue(win.testAttribute(wa.WA_DeleteOnClose))
                    self.assertLessEqual(win.width(), int(1280 * 0.90))
                    self.assertLessEqual(win.height(), int(800 * 0.88))

                    # refresh_from_settings skips AI probe when AI key/model unchanged
                    self.assertEqual(mock_probe.call_count, 1)
                    win.refresh_from_settings(ai_changed=False)
                    self.assertEqual(mock_probe.call_count, 1)
                    win.refresh_from_settings(ai_changed=True)
                    self.assertEqual(mock_probe.call_count, 2)

                    # Incremental patchGenerationStatus & patchAiStatus
                    win._web_ready = True
                    win._gen_req_id = 7
                    win._gen_worker = MagicMock()
                    win._probe_req_id = 3
                    win._probe_worker = MagicMock()
                    s0 = SessionQuestionSlot(index=0, status="ready", status_message="Ready")
                    s1 = SessionQuestionSlot(index=1, status="generating", status_message="Init")
                    win.session.slots = [s0, s1]
                    win.session.current_index = 0
                    win._push_state_to_web = MagicMock()
                    win._eval_web_patch = MagicMock()

                    win._on_slot_status(7, 1, "Background step")
                    win._push_state_to_web.assert_not_called()
                    win._eval_web_patch.assert_not_called()

                    win.session.current_index = 1
                    win._on_slot_status(7, 1, "Active step")
                    win._push_state_to_web.assert_not_called()
                    win._eval_web_patch.assert_called_once()
                    self.assertIn("patchGenerationStatus(1,", win._eval_web_patch.call_args[0][0])

                    win._eval_web_patch.reset_mock()
                    win._on_ai_probed(3, {"online": True, "checking": False, "model": "gemini::gemini-2.5-flash", "model_display": "Flash"})
                    win._push_state_to_web.assert_not_called()
                    self.assertIn("patchAiStatus(", win._eval_web_patch.call_args[0][0])

                    # Bridge exception caught & logged cleanly to clinsym.log
                    try:
                        with patch.object(win, "_handle_bridge_cmd", side_effect=RuntimeError("bridge_boom")):
                            self.assertIsNone(win._on_bridge_cmd("goto::{}"))
                        log_txt = (Path(td) / "clinsym.log").read_text(encoding="utf-8")
                        self.assertIn("bridge_boom", log_txt)
                    finally:
                        logging_utils.close_log_handlers()

                    # Cancel generation discards empty slot & reverts to previous slot
                    win._gen_slot_index = 1
                    win._stop_active_gen_worker = MagicMock()
                    win._on_bridge_cmd("cancel_generation")
                    self.assertEqual(len(win.session.slots), 1)
                    self.assertEqual(win.session.current_index, 0)
                finally:
                    win.close()
                    ui_mod.SERVICES.close_all_windows()


@requires_pyqt6
@requires_node
class TestPythonJsBridgeLiveIntegration(unittest.TestCase):
    """End-to-end bidirectional Python ClinSymQBankWindow <-> live JS ClinSymApp integration tests."""

    def test_full_bidirectional_wire_protocol_with_real_qbank_js(self):
        LiveNodeWebView = build_live_node_webview_class()
        mods, _fake_aqt, fake_utils, _app = make_aqt_stubs_with_real_pyqt6(webview_cls=LiveNodeWebView)

        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings({"ui_language": "en", "single_key_shortcuts": True})
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(qw_mod)

            slot0 = SessionQuestionSlot(index=0, status="ready", question=_make_ready_slot_question())
            sess = QBankSession(
                session_id="bridge_e2e_01",
                title="Bridge E2E",
                pool_cards=[make_sample_card().to_dict()],
                slots=[slot0],
                ui_language="en",
            )

            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                win = qw_mod.ClinSymQBankWindow(sess)
                try:
                    # 1. Bootstrapping executed web_ready -> updateState -> real DOM rendered in #app
                    self.assertIn("web_ready", win.web.pycmd_log)
                    rendered_html = win.web.run_js("document.getElementById('app').innerHTML")
                    self.assertIn("Anterior STEMI", rendered_html)
                    self.assertIn("crushing substernal chest pain", rendered_html)

                    # 2. Live JS updateParam -> Python session.quiz_params + persisted storage
                    win.web.run_js("window.ClinSymApp.updateParam('difficulty', 'Esperto');")
                    self.assertEqual(win.session.quiz_params["difficulty"], "Esperto")
                    self.assertEqual(storage.load_settings()["default_difficulty"], "Esperto")

                    # 3. Live JS selectOption & toggleStrike -> Python slot mutation + incremental JS patches
                    win.web.run_js("window.ClinSymApp.selectOption('A');")
                    self.assertEqual(slot0.selected_letter, "A")
                    self.assertTrue(any("patchOptionState" in c for c in win.web.eval_calls))

                    win.web.run_js("window.ClinSymApp.toggleStrike('B');")
                    self.assertIn("B", slot0.strikethrough)

                    # 4. Live JS toggleKeyClues & revealTip -> Python state + rendered clues/tip
                    win.web.run_js("window.ClinSymApp.toggleKeyClues();")
                    self.assertTrue(slot0.show_key_clues)
                    clue_html = win.web.run_js("document.getElementById('app').innerHTML")
                    self.assertIn("key-clue", clue_html)

                    win.web.run_js("window.ClinSymApp.revealTip();")
                    self.assertTrue(slot0.show_attending_tip)

                    # 5. Live JS submitAnswer -> Python grading + revealed explanation DOM
                    win.web.run_js("window.ClinSymApp.submitAnswer();")
                    self.assertTrue(slot0.submitted)
                    self.assertTrue(slot0.is_correct)
                    revealed_html = win.web.run_js("document.getElementById('app').innerHTML")
                    self.assertIn("Urgent reperfusion therapy via primary PCI", revealed_html)

                    # 6. Python _on_tutor_reply -> live JS patchTutorChat with verified URL whitelist
                    skey = win._slot_key(slot0)
                    win._chat_active_req_ids[skey] = 42
                    win._on_tutor_reply(
                        42,
                        skey,
                        "Which guideline?",
                        "See [ESC 2023](https://www.escardio.org/guidelines) and [Bad](https://phish.example/x).",
                        ["https://www.escardio.org/guidelines", "http://insecure.example/drop"],
                    )
                    self.assertEqual(slot0.tutor_chat[-1]["verified_urls"], ["https://www.escardio.org/guidelines"])
                    self.assertTrue(any("patchTutorChat" in c for c in win.web.eval_calls))

                    # 7. Live JS openUrl -> Python _is_safe_external_url security gate
                    fake_utils.openLink.reset_mock()
                    win.web.run_js("window.ClinSymApp.openUrl('https://www.escardio.org/guidelines');")
                    win.web.run_js("window.ClinSymApp.openUrl('javascript:alert(1)');")
                    win.web.run_js("window.ClinSymApp.openUrl('http://127.0.0.1/admin');")
                    fake_utils.openLink.assert_called_once_with("https://www.escardio.org/guidelines")

                    # 8. Python _on_ai_probed -> live JS patchAiStatus without crash
                    win._probe_req_id = 99
                    win._on_ai_probed(
                        99,
                        {"online": True, "checking": False, "model": "gemini::gemini-2.5-flash", "model_display": "Gemini 2.5 Flash"},
                    )
                    self.assertTrue(any("patchAiStatus" in c for c in win.web.eval_calls))
                finally:
                    win.close()
                    ui_mod.SERVICES.close_all_windows()


@requires_webengine
class TestRealQWebEngineViewBridge(unittest.TestCase):
    """Real Chromium QWebEngineView + QWebChannel bridge test (runs when PyQt6-WebEngine is installed)."""

    def test_real_qwebengineview_loads_qbank_and_roundtrips_pycmd(self):
        from PyQt6 import QtCore, QtWebChannel, QtWebEngineCore, QtWebEngineWidgets

        class _BridgeObject(QtCore.QObject):
            def __init__(self, handler):
                super().__init__()
                self._handler = handler

            @QtCore.pyqtSlot(str)
            def cmd(self, msg: str):
                self._handler(msg)

        class _CapturePage(QtWebEngineCore.QWebEnginePage):
            def __init__(self, parent=None):
                super().__init__(parent)
                self.console_messages: list[str] = []

            def javaScriptConsoleMessage(self, level, message, lineNumber, sourceID):
                self.console_messages.append(f"[{level}:{lineNumber}] {message}")

        class _RealAnkiWebView(QtWebEngineWidgets.QWebEngineView):
            def __init__(self, parent=None, *args, **kwargs):
                super().__init__(parent)
                self._bridge_fn = None
                self._page = _CapturePage(self)
                self.setPage(self._page)
                self._channel = QtWebChannel.QWebChannel(self._page)
                self._bridge_obj = _BridgeObject(self._dispatch)
                self._channel.registerObject("pyBridge", self._bridge_obj)
                self._page.setWebChannel(self._channel)

            def _dispatch(self, msg: str):
                if self._bridge_fn is not None:
                    self._bridge_fn(msg)

            def set_bridge_command(self, fn, ctx):
                self._bridge_fn = fn

            def stdHtml(self, body: str, head: str = "", *args, **kwargs):
                qwc_file = QtCore.QFile(":/qtwebchannel/qwebchannel.js")
                qwc_src = ""
                if qwc_file.open(QtCore.QIODevice.OpenModeFlag.ReadOnly):
                    try:
                        qwc_src = bytes(qwc_file.readAll()).decode("utf-8", errors="replace")
                    finally:
                        qwc_file.close()
                qwc_tag = (
                    f"<script>{qwc_src}</script>"
                    if qwc_src
                    else '<script src="qrc:///qtwebchannel/qwebchannel.js"></script>'
                )
                shim = (
                    qwc_tag
                    + "<script>"
                    "window._pycmdQueue = [];"
                    "window.pycmd = function(m) {"
                    "  if (window._qtBridge) { window._qtBridge.cmd(String(m)); }"
                    "  else { window._pycmdQueue.push(String(m)); }"
                    "};"
                    "if (typeof QWebChannel !== 'undefined' && window.qt && qt.webChannelTransport) {"
                    "  new QWebChannel(qt.webChannelTransport, function(ch) {"
                    "    window._qtBridge = ch.objects.pyBridge;"
                    "    while (window._pycmdQueue.length) { window._qtBridge.cmd(window._pycmdQueue.shift()); }"
                    "  });"
                    "}"
                    "</script>"
                )
                self.setHtml(
                    f"<!doctype html><html><head>{shim}{head}</head><body>{body}</body></html>",
                    QtCore.QUrl("http://127.0.0.1/"),
                )

            def eval(self, js: str):
                self.page().runJavaScript(js)

            def cleanup(self):
                try:
                    self.page().setWebChannel(None)
                except Exception:
                    pass

        mods, _fake_aqt, _fake_utils, app = make_aqt_stubs_with_real_pyqt6(webview_cls=_RealAnkiWebView)
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings({"ui_language": "en"})
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(qw_mod)

            slot0 = SessionQuestionSlot(index=0, status="ready", question=_make_ready_slot_question())
            sess = QBankSession(
                session_id="qwebengine_real_01",
                title="WebEngine Real",
                pool_cards=[make_sample_card().to_dict()],
                slots=[slot0],
                ui_language="en",
            )
            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                win = qw_mod.ClinSymQBankWindow(sess)
                win.show()
                try:
                    def _eval_sync(js_expr: str, timeout_ms: int = 3000):
                        box: list[object] = []
                        done = [False]

                        def _cb(val):
                            box.append(val)
                            done[0] = True

                        win.web.page().runJavaScript(js_expr, _cb)
                        timer = QtCore.QElapsedTimer()
                        timer.start()
                        while not done[0] and timer.elapsed() < timeout_ms:
                            app.processEvents()
                        return box[0] if box else None

                    # Wait for QWebChannel handshake + ClinSymApp bootstrap + initial render in Chromium
                    ready_timer = QtCore.QElapsedTimer()
                    ready_timer.start()
                    hydrated = False
                    while ready_timer.elapsed() < 12_000:
                        app.processEvents()
                        if win._web_ready:
                            ok = _eval_sync(
                                "Boolean(window._qtBridge && window.ClinSymApp "
                                "&& document.getElementById('app') "
                                "&& document.getElementById('app').innerHTML.indexOf('Anterior STEMI') !== -1)",
                                timeout_ms=1000,
                            )
                            if ok:
                                hydrated = True
                                break
                    diag = _eval_sync(
                        "JSON.stringify({hasQt: Boolean(window.qt), "
                        "hasQWebChannel: typeof QWebChannel !== 'undefined', "
                        "hasBridge: Boolean(window._qtBridge), "
                        "hasApp: Boolean(window.ClinSymApp), "
                        "appLen: (document.getElementById('app') || {innerHTML: ''}).innerHTML.length})",
                        timeout_ms=1500,
                    )
                    self.assertTrue(
                        hydrated,
                        f"QWebEngineView did not complete QWebChannel + ClinSymApp hydration "
                        f"(web_ready={win._web_ready}, diag={diag}, console={win.web._page.console_messages})",
                    )

                    # 1. JS -> QWebChannel pycmd -> Python ClinSymQBankWindow (selectOption)
                    win.web.page().runJavaScript("window.ClinSymApp.selectOption('A');")
                    deadline = QtCore.QElapsedTimer()
                    deadline.start()
                    while slot0.selected_letter != "A" and deadline.elapsed() < 5000:
                        app.processEvents()
                    self.assertEqual(slot0.selected_letter, "A")

                    # 2. JS -> Python submitAnswer -> Python eval(updateState) -> Chromium DOM revealed explanation
                    win.web.page().runJavaScript("window.ClinSymApp.submitAnswer();")
                    deadline2 = QtCore.QElapsedTimer()
                    deadline2.start()
                    revealed = False
                    while deadline2.elapsed() < 5000:
                        app.processEvents()
                        if slot0.submitted:
                            has_exp = _eval_sync(
                                "Boolean(document.getElementById('app').innerHTML.indexOf('primary PCI') !== -1)",
                                timeout_ms=1000,
                            )
                            if has_exp:
                                revealed = True
                                break
                    self.assertTrue(slot0.submitted)
                    self.assertTrue(slot0.is_correct)
                    self.assertTrue(revealed, "Python -> Chromium DOM update did not render revealed explanation")
                finally:
                    win.web.cleanup()
                    win.close()
                    ui_mod.SERVICES.close_all_windows()
                    app.processEvents()


if __name__ == "__main__":
    unittest.main()
