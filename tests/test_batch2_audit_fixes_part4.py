"""
TDD regression suite for Batch 2 (Sessione 4) MEDIO audit findings:
- AUD-049: SettingsDialog "auto" options for ui_language & guideline_profile, GUI exposure of
           default_card_filter & exclude_suspended, profile_did_open hook for Tools menu language,
           config.md alignment with setConfigAction, and EGA SVG rendered in resolved question_language.
- AUD-050: FR/ES i18n terminology collision fixes, CLDR singular/plural support across Python & JS,
           locale-aware dates (QLocale) & decimals (QLocale / Intl.NumberFormat), and multilingual
           ES/FR/DE clinical semiology detection in render_patient_svg().
"""

from __future__ import annotations

import atexit as _atexit
import base64
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _BATCH2_P4_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_BATCH2_P4_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _BATCH2_P4_TMP_DIR.name

from clinsym_for_anki.core import i18n, patient_svg, storage
from clinsym_for_anki.core.card_extractor import ExtractedCard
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
    fake_hooks.profile_did_open = _HookList()

    fake_theme.theme_manager = MagicMock(night_mode=False)
    fake_utils.openLink = MagicMock()
    fake_utils.askUser = MagicMock(return_value=True)
    fake_utils.showInfo = MagicMock()
    fake_utils.showWarning = MagicMock()
    fake_utils.tooltip = MagicMock()

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    fake_mw = QtWidgets.QMainWindow()
    fake_mw.form = types.SimpleNamespace(menuTools=fake_mw.menuBar().addMenu("Tools"))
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
        raise AssertionError(
            f"Node.js harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


class TestBatch2AuditFixesPart4(unittest.TestCase):
    # ------------------------------------------------------------------
    # AUD-049: SettingsDialog "auto" & defaults, profile_did_open, config.md, EGA question_language
    # ------------------------------------------------------------------
    def test_aud049_settings_auto_options_card_filter_profile_did_open_config_md_and_ega_question_lang(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                storage.save_settings(
                    {
                        "ui_language": "auto",
                        "guideline_profile": "auto",
                        "default_card_filter": "lapsed",
                        "exclude_suspended": False,
                    }
                )

                # 1. SettingsDialog preserves "auto" in cmb_ui_lang & cmb_gl_profile and exposes
                #    default_card_filter & exclude_suspended
                sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
                importlib.reload(sd_mod)
                with patch.object(sd_mod.SettingsDialog, "_run_verify"):
                    dlg = sd_mod.SettingsDialog()
                    try:
                        self.assertEqual(dlg.cmb_ui_lang.itemData(0), "auto")
                        self.assertEqual(dlg.cmb_ui_lang.currentData(), "auto")
                        self.assertEqual(dlg.cmb_gl_profile.itemData(0), "auto")
                        self.assertEqual(dlg.cmb_gl_profile.currentData(), "auto")

                        self.assertTrue(hasattr(dlg, "cmb_card_filter"), "AUD-049: SettingsDialog missing cmb_card_filter")
                        self.assertTrue(
                            hasattr(dlg, "chk_exclude_suspended"),
                            "AUD-049: SettingsDialog missing chk_exclude_suspended",
                        )
                        self.assertEqual(dlg.cmb_card_filter.currentData(), "lapsed")
                        self.assertFalse(dlg.chk_exclude_suspended.isChecked())

                        dlg._select_combo(dlg.cmb_card_filter, "mature")
                        dlg.chk_exclude_suspended.setChecked(True)
                        dlg._on_save()
                    finally:
                        dlg.close()

                raw_after = storage.load_raw_settings()
                self.assertEqual(raw_after["ui_language"], "auto")
                self.assertEqual(raw_after["guideline_profile"], "auto")
                self.assertEqual(raw_after["default_card_filter"], "mature")
                self.assertTrue(raw_after["exclude_suspended"])

                # 2. browser_integration hooks profile_did_open and refreshes Tools menu language
                bi_mod = importlib.import_module("clinsym_for_anki.ui.browser_integration")
                importlib.reload(bi_mod)
                bi_mod._HOOKS_REGISTERED = False
                storage.save_settings({"ui_language": "en"})
                bi_mod.register_hooks()
                self.assertTrue(
                    hasattr(bi_mod, "on_profile_did_open"),
                    "AUD-049: browser_integration missing on_profile_did_open handler",
                )
                self.assertIn(
                    bi_mod.on_profile_did_open,
                    fake_aqt.gui_hooks.profile_did_open,
                    "AUD-049: on_profile_did_open not registered on gui_hooks.profile_did_open",
                )
                acts_before = fake_aqt.mw._clinsym_tools_actions
                self.assertEqual(acts_before[3].text(), "ClinSym Settings...")

                storage.save_settings({"ui_language": "de"})
                bi_mod.on_profile_did_open()
                self.assertEqual(acts_before[3].text(), "ClinSym-Einstellungen...")

                # 3. _build_active_question_payload renders EGA SVG in resolved question_language (not ui_lang)
                storage.save_settings({"ui_language": "it", "question_language": "en"})
                qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
                importlib.reload(qw_mod)
                sess = QBankSession(
                    session_id="aud049_ega_lang",
                    pool_cards=[
                        ExtractedCard.from_dict(
                            {"cid": 1, "nid": 1, "deck_name": "Cardiology", "front_text": "ABG", "back_text": "Acidosis"}
                        ).to_dict()
                    ],
                    quiz_params={"question_language": "en"},
                    slots=[
                        SessionQuestionSlot(
                            index=0,
                            status="ready",
                            used_params={"question_language": "en"},
                            question={
                                "question_language": "en",
                                "paziente": {"iniziali": "J.D.", "eta": 62, "sesso": "M"},
                                "parametri_vitali": {"pa_sistolica": 120, "pa_diastolica": 78, "fc": 82, "spo2": 96, "fr": 18, "tc": 36.8, "gcs": 15},
                                "vignetta_clinica": {"presentazione_e_anamnesi": "Shortness of breath", "esame_obiettivo": "Clear lungs"},
                                "esami_effettuati": [
                                    {
                                        "titolo_esame": "Arterial Blood Gas",
                                        "tipo_grafico": "ega",
                                        "dati_grafico": {
                                            "ega_ph": 7.28,
                                            "ega_paco2": 52.0,
                                            "ega_hco3": 24.0,
                                            "ega_pao2": 72.0,
                                            "ega_lattati": 2.1,
                                        },
                                    }
                                ],
                                "opzioni": [{"letter": "A", "testo": "Respiratory acidosis", "corretta": True}],
                                "correct_letter": "A",
                            },
                        )
                    ],
                    current_index=0,
                    ui_language="it",
                )
                with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                    win = qw_mod.ClinSymQBankWindow(sess)
                    try:
                        state = win._build_webview_state()
                    finally:
                        win.close()

                ega_uri = state["slots"][0]["question"]["esami_effettuati"][0]["_ega_svg_uri"]
                self.assertTrue(ega_uri.startswith("data:image/svg+xml;base64,"), "Expected rendered EGA SVG URI")
                svg_xml = base64.b64decode(ega_uri.split(",", 1)[1]).decode("utf-8")
                self.assertNotIn("EMOGASANALISI", svg_xml, "AUD-049: EGA SVG used Italian ui_lang instead of English question_language")
                self.assertIn("BLOOD GAS", svg_xml.upper(), f"AUD-049: expected English EGA heading in SVG:\n{svg_xml[:400]}")

        # 4. config.md clarifies Tools -> Add-ons -> Config opens graphical Settings and documents filter defaults
        cfg_md = (ROOT / "clinsym_for_anki" / "config.md").read_text(encoding="utf-8")
        self.assertIn("Configuration", cfg_md)
        self.assertIn("Main parameters", cfg_md)
        self.assertIn("Tools → Add-ons → Config", cfg_md)
        self.assertIn("ClinSym Settings", cfg_md)
        self.assertIn("Language & Interface", cfg_md)

    # ------------------------------------------------------------------
    # AUD-050: FR/ES collisions, CLDR plurals, QLocale dates/decimals, ES/FR/DE patient_svg semiology
    # ------------------------------------------------------------------
    def test_aud050_i18n_fr_es_collisions_plurals_locale_dates_decimals_and_multilingual_patient_svg(self):
        # 1. FR and ES terminology collisions fixed
        fr_s = i18n.get_qbank_ui_strings("fr")
        self.assertEqual(fr_s["btn_params"], "Paramètres")
        self.assertEqual(fr_s["btn_settings"], "Réglages")
        self.assertNotEqual(fr_s["btn_params"], fr_s["btn_settings"])
        self.assertIn("Réglages", fr_s["ai_offline_msg"])
        self.assertIn("Réglages", fr_s["ai_offline_tip"])

        es_s = i18n.get_qbank_ui_strings("es")
        self.assertIn("K: pistas", es_s["mcq_shortcuts"])
        self.assertIn("H: sugerencia", es_s["mcq_shortcuts"])
        self.assertNotIn("H: pista", es_s["mcq_shortcuts"])

        # 2. CLDR singular helper and Python UI pluralization
        self.assertTrue(hasattr(i18n, "is_singular"), "AUD-050: i18n.is_singular helper missing")
        self.assertTrue(i18n.is_singular("en", 1))
        self.assertFalse(i18n.is_singular("en", 0))
        self.assertFalse(i18n.is_singular("en", 2))
        self.assertTrue(i18n.is_singular("fr", 0))
        self.assertTrue(i18n.is_singular("fr", 1))
        self.assertFalse(i18n.is_singular("fr", 2))

        one_card = ExtractedCard.from_dict({"cid": 1, "nid": 1, "deck_name": "", "front_text": "Q", "back_text": "A"})
        sess_en_1 = QBankSession.create_from_cards([one_card], settings={"ui_language": "en"})
        self.assertIn("1 card", sess_en_1.title)
        self.assertNotIn("1 cards", sess_en_1.title)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
            with patch.dict(sys.modules, mods), _patch_storage_dirs(tmp_path):
                storage.ensure_user_dirs()
                # Check SourcesDialog singular row text (1 section, 1 chapter) in EN and IT
                src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
                importlib.reload(src_mod)
                fake_rag = MagicMock()
                fake_rag.list_cached_documents.return_value = [
                    {
                        "doc_hash": "a" * 32,
                        "filename": "notes.pdf",
                        "total_pages": 1,
                        "num_chunks": 1,
                        "chapters": [{"page": 1, "title": "Intro"}],
                        "embed_dim": 0,
                        "cache_size_human": "1 KB",
                    }
                ]
                fake_svc = MagicMock(rag=fake_rag)
                for lang_code, expected_sec, expected_cap in (
                    ("en", "1 section", "1 chapter"),
                    ("it", "1 sezione", "1 capitolo"),
                ):
                    storage.save_settings({"ui_language": lang_code})
                    with patch.object(src_mod, "get_services", return_value=fake_svc):
                        dlg_src = src_mod.SourcesDialog()
                        try:
                            item = dlg_src.list_docs.item(0)
                            row_w = dlg_src.list_docs.itemWidget(item)
                            labels = [
                                ch.text()
                                for ch in row_w.findChildren(mods["aqt.qt"].QLabel)
                            ]
                            joined = " ".join(labels)
                            self.assertIn(expected_sec, joined)
                            self.assertIn(expected_cap, joined)
                        finally:
                            dlg_src.close()

                # 3. Locale-aware date and decimal formatting in HistoryDialog
                hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
                importlib.reload(hd_mod)
                self.assertTrue(hasattr(hd_mod, "_format_local_datetime"))
                self.assertTrue(hasattr(hd_mod, "_format_local_decimal"))

                ts_sample = 1735641600.0  # 2024-12-31
                dt_en = hd_mod._format_local_datetime(ts_sample, "en")
                dt_de = hd_mod._format_local_datetime(ts_sample, "de")
                dt_it = hd_mod._format_local_datetime(ts_sample, "it")
                self.assertTrue(dt_en and dt_de and dt_it)
                self.assertIn(".", dt_de, f"Expected German dotted date format, got {dt_de!r}")
                self.assertNotEqual(dt_en, dt_de, f"Expected locale-distinct dates for en vs de: {dt_en!r} vs {dt_de!r}")
                self.assertNotEqual(dt_en, dt_it, f"Expected locale-distinct dates for en vs it: {dt_en!r} vs {dt_it!r}")
                self.assertEqual(hd_mod._format_local_datetime(1e18, "en"), "")

                self.assertEqual(hd_mod._format_local_decimal(87.5, "en", 1), "87.5")
                self.assertEqual(hd_mod._format_local_decimal(87.5, "it", 1), "87,5")
                self.assertEqual(hd_mod._format_local_decimal(87.5, "de", 1), "87,5")

        # 4. Multilingual ES/FR/DE semiology detection in render_patient_svg
        base_paz = {"iniziali": "P.T.", "eta": 55, "sesso": "M", "postura_decubito": "supino"}
        base_vit = {"pa_sistolica": 122, "pa_diastolica": 78, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.7, "gcs": 15}
        baseline_svg = patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": "Normal"})
        self.assertNotIn("#F2E285", baseline_svg)
        self.assertNotIn("#DFF4FF", baseline_svg)

        # Jaundice in ES / DE / FR
        for phrase in ("Ictérico, ictericia escleral", "Ikterisch, Sklerenikterus", "Ictère franc des téguments"):
            svg_j = patient_svg.render_patient_svg(
                {**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase}
            )
            self.assertIn("#F2E285", svg_j, f"AUD-050: jaundice not detected for {phrase!r}")

        # Negated jaundice in ES / FR / DE must NOT trigger jaundice
        for neg_phrase in ("Sin ictericia ni cianosis", "Sans ictère", "Kein Ikterus"):
            svg_neg = patient_svg.render_patient_svg(
                {**base_paz, "colorito_cute": neg_phrase}, base_vit, {"esame_obiettivo": neg_phrase}
            )
            self.assertNotIn("#F2E285", svg_neg, f"AUD-050: negated jaundice triggered false positive for {neg_phrase!r}")

        # Cyanosis in DE / FR / ES
        for phrase in ("Lippenzyanose, zyanotisch", "Cyanose des lèvres", "Labios cianóticos"):
            svg_c = patient_svg.render_patient_svg(
                {**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase}
            )
            self.assertTrue(
                "#786A9C" in svg_c or "#5D527C" in svg_c,
                f"AUD-050: cyanosis not detected for {phrase!r}",
            )

        # Pallor in DE / FR / ES
        for phrase in ("Blässe der Haut", "Pâleur cutanéo-muqueuse", "Palidez mucocutánea"):
            svg_p = patient_svg.render_patient_svg(
                {**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase}
            )
            self.assertTrue(
                any(hx in svg_p for hx in ("#FAF2EC", "#EEDDD3", "#C9B09E", "#E6D2BE")),
                f"AUD-050: pallor not detected for {phrase!r}",
            )

        # Diaphoresis in DE / FR / ES
        for phrase in ("Kaltschweißig", "Sueurs profuses", "Diaforesis intensa"):
            svg_d = patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": phrase})
            self.assertIn("#DFF4FF", svg_d, f"AUD-050: diaphoresis not detected for {phrase!r}")

        # JVD in DE / FR / ES
        for phrase in ("Halsvenenstauung", "Turgescence jugulaire", "Ingurgitación yugular"):
            svg_jvd = patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": phrase})
            self.assertNotEqual(svg_jvd, baseline_svg, f"AUD-050: JVD not rendered for {phrase!r}")

        # Edema in DE / FR / ES
        for phrase in ("Beinödeme beidseits", "Œdèmes des membres inférieurs", "Edemas con fóvea en tobillos"):
            svg_ed = patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": phrase})
            self.assertNotEqual(svg_ed, baseline_svg, f"AUD-050: edema not rendered for {phrase!r}")

    # ------------------------------------------------------------------
    # AUD-050 (JS WebView): singular/plural forms & Intl.NumberFormat decimals
    # ------------------------------------------------------------------
    @unittest.skipUnless(shutil.which("node"), "Node.js required")
    def test_aud050_qbank_js_plurals_and_intl_decimals(self):
        ui_it = json.dumps(i18n.get_qbank_ui_strings("it"))
        ui_en = json.dumps(i18n.get_qbank_ui_strings("en"))
        js_code = (
            r"""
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
"""
            + _qbank_js_clean()
            + f"""
const UI_IT = {ui_it};
const UI_EN = {ui_en};

// 1. Welcome + Params drawer with N = 1 in IT
window.ClinSymApp.updateState({{
  ui_strings: UI_IT, ui_language: "it", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total_raw: 1, total: 1, matching: 1, remaining: 1, suspended_count: 1 }},
  quiz_params: {{ card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "auto" }},
  current_index: 0, force_summary: false, summary: {{}}, slots: []
}});
const htmlWelcomeIt = appHtml;

// 2. Welcome + Params drawer with N = 1 in EN
window.ClinSymApp.updateState({{
  ui_strings: UI_EN, ui_language: "en", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total_raw: 1, total: 1, matching: 1, remaining: 1, suspended_count: 1 }},
  quiz_params: {{ card_filter: "all", difficulty: "Intermedio", question_type: "mixed", strategy: "spread", source_mode: "hybrid", question_language: "auto" }},
  current_index: 0, force_summary: false, summary: {{}}, slots: []
}});
const htmlWelcomeEn = appHtml;

// 3. Ready question with tc = 38.4 in IT vs EN
const readySlot = [{{
  index: 0, status: "ready", submitted: false, strikethrough: [],
  question: {{
    paziente: {{ iniziali: "A.B.", eta: 45, sesso: "M" }},
    parametri_vitali: {{ pa_sistolica: 120, pa_diastolica: 78, fc: 85, spo2: 97, fr: 16, tc: 38.4, gcs: 15 }},
    vignetta_clinica: {{}},
    opzioni: [{{ letter: "A", testo: "Opt A", corretta: true }}],
    correct_letter: "A",
  }}
}}];
window.ClinSymApp.updateState({{
  ui_strings: UI_IT, ui_language: "it", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 2, matching: 2, remaining: 1 }},
  quiz_params: {{}}, current_index: 0, force_summary: false, collapse_params: true, summary: {{}}, slots: readySlot
}});
const htmlReadyIt = appHtml;

window.ClinSymApp.updateState({{
  ui_strings: UI_EN, ui_language: "en", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 2, matching: 2, remaining: 1 }},
  quiz_params: {{}}, current_index: 0, force_summary: false, collapse_params: true, summary: {{}}, slots: readySlot
}});
const htmlReadyEn = appHtml;

// 4. Summary accuracy_pct = 87.5 in IT vs EN
window.ClinSymApp.updateState({{
  ui_strings: UI_IT, ui_language: "it", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 2, matching: 2, remaining: 0 }},
  quiz_params: {{}}, current_index: 0, force_summary: true,
  summary: {{ total_questions: 2, answered_count: 2, correct_count: 1, wrong_count: 1, revealed_count: 0, unanswered_count: 0, accuracy_pct: 87.5, by_specialty: [], missed_questions: [] }},
  slots: readySlot
}});
const htmlSumIt = appHtml;

window.ClinSymApp.updateState({{
  ui_strings: UI_EN, ui_language: "en", is_generating: false,
  ai_status: {{ online: true, checking: false }},
  pool_stats: {{ total: 2, matching: 2, remaining: 0 }},
  quiz_params: {{}}, current_index: 0, force_summary: true,
  summary: {{ total_questions: 2, answered_count: 2, correct_count: 1, wrong_count: 1, revealed_count: 0, unanswered_count: 0, accuracy_pct: 87.5, by_specialty: [], missed_questions: [] }},
  slots: readySlot
}});
const htmlSumEn = appHtml;

console.log(JSON.stringify({{
  htmlWelcomeIt, htmlWelcomeEn, htmlReadyIt, htmlReadyEn, htmlSumIt, htmlSumEn
}}));
"""
        )
        out = json.loads(_run_node(js_code))
        self.assertIn("1 flashcard selezionata", out["htmlWelcomeIt"])
        self.assertNotIn("1 flashcard selezionate", out["htmlWelcomeIt"])
        self.assertIn("1 carta nel filtro", out["htmlWelcomeIt"])
        self.assertNotIn("1 carte nel filtro", out["htmlWelcomeIt"])
        self.assertIn("1 non ancora vista", out["htmlWelcomeIt"])
        self.assertIn("1 sospesa", out["htmlWelcomeIt"])

        self.assertIn("1 selected flashcard", out["htmlWelcomeEn"])
        self.assertNotIn("1 selected flashcards", out["htmlWelcomeEn"])
        self.assertIn("1 card in filter", out["htmlWelcomeEn"])
        self.assertNotIn("1 cards in filter", out["htmlWelcomeEn"])

        self.assertIn("38,4", out["htmlReadyIt"])
        self.assertIn("38.4", out["htmlReadyEn"])
        self.assertIn("87,5%", out["htmlSumIt"])
        self.assertIn("87.5%", out["htmlSumEn"])


if __name__ == "__main__":
    unittest.main()
