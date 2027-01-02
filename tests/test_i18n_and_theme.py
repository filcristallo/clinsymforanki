"""Tests for 5-language localization, pluralization, mnemonic escaping, multilingual SVG cues, and theme/QSS."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import i18n, patient_svg
from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.document_parser import parse_document
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from clinsym_for_anki.core.ssm_generator import finalize_ssm_options
from clinsym_for_anki.ui.qbank_template import QBANK_HEAD_CSS
from tests._helpers import ADDON_DIR, ROOT, make_aqt_stubs_with_real_pyqt6, requires_pyqt6


class TestI18nLocalization(unittest.TestCase):
    """Default language, 5-language completeness, plurals, FR/ES terminology, and AST tr/qt_text invariants."""

    def test_default_language_en_and_5_lang_backend_localization(self):
        self.assertEqual(i18n.DEFAULT_LANGUAGE, "en")
        self.assertEqual(i18n.normalize_lang("auto"), "en")
        self.assertEqual(i18n.normalize_lang("ja"), "en")
        self.assertEqual(i18n.resolve_question_language("auto", "auto"), "en")

        # finalize_ssm_options localized across all 5 languages
        opts_en = finalize_ssm_options([], fallback_answer="", seed=42, lang="en")
        en_texts = {o["testo"] for o in opts_en}
        en_expls = {o["spiegazione"] for o in opts_en}
        for code in ("es", "fr", "de", "it"):
            opts = finalize_ssm_options([], fallback_answer="", seed=42, lang=code)
            self.assertEqual(len(opts), 5)
            self.assertTrue({o["testo"] for o in opts}.isdisjoint(en_texts))
            self.assertTrue({o["spiegazione"] for o in opts}.isdisjoint(en_expls))

        # document_parser error messages localized
        with self.assertRaises(ValueError) as cm_de:
            parse_document("bad.xyz", b"abc", lang="de")
        self.assertNotIn("Formato file non supportato", str(cm_de.exception))
        self.assertIn("nicht unterstütz", str(cm_de.exception).lower())

        with self.assertRaises(ValueError) as cm_fr:
            parse_document("enc.pdf", b"%PDF-1.4\n/Encrypt /Standard\n", lang="fr")
        self.assertNotIn("protetto da password", str(cm_fr.exception))
        self.assertIn("mot de passe", str(cm_fr.exception).lower())

        # rag_engine.index_file status callbacks localized
        with tempfile.TemporaryDirectory() as tmp:
            rag_llm = LLMClient()
            try:
                rag = LocalRAGEngine(llm_client=rag_llm, cache_dir=Path(tmp))
                md_bytes = b"# Cardiology\nHeart failure management with ACEi, beta-blockers, MRA, SGLT2i.\n\n" * 6
                msgs_en: list[str] = []
                rag.index_file("guide.md", md_bytes, embed_model="bm25_only", status_callback=lambda _f, m: msgs_en.append(m), lang="en")
                joined_en = " | ".join(msgs_en)
                self.assertTrue(msgs_en)
                for it_word in ("Lettura", "Indicizzato", "sezioni"):
                    self.assertNotIn(it_word, joined_en)

                msgs_de: list[str] = []
                rag.index_file("guide2.md", md_bytes + b"\nExtra German.", embed_model="bm25_only", status_callback=lambda _f, m: msgs_de.append(m), lang="de")
                joined_de = " | ".join(msgs_de)
                self.assertTrue(any(w in joined_de for w in ("Seiten", "Indiziert", "Abschnitte", "Cache")))
            finally:
                rag_llm.close()

        # QBankSession multi-deck titles & summary fallbacks localized
        c1 = ExtractedCard(cid=1, nid=10, deck_name="DeckA", model_name="Basic", tags=[], front_text="Q1", back_text="A1", full_text="Q1 A1", topic_hint="Cardio")
        c2 = ExtractedCard(cid=2, nid=20, deck_name="DeckB", model_name="Basic", tags=[], front_text="Q2", back_text="A2", full_text="Q2 A2", topic_hint="Pulmo")
        for code, expected_sub in (("it", "2 mazzi"), ("en", "2 decks"), ("es", "2 mazos"), ("fr", "2 paquets"), ("de", "2 Stapel")):
            sess = QBankSession.create_from_cards([c1, c2], settings={"ui_language": code})
            self.assertIn(expected_sub, sess.title)

        sess_de = QBankSession.create_from_cards([c1, c2], settings={"ui_language": "de"})
        sess_de.slots.append(
            SessionQuestionSlot(
                index=0, status="ready",
                question={"correct_letter": "A", "correct_text": "Opt A", "opzioni": [{"letter": "A", "corretta": True}]},
                selected_letter="B", submitted=True, is_correct=False,
            )
        )
        summary_de = sess_de.compute_summary(lang="de")
        self.assertEqual(summary_de["by_specialty"][0]["specialty"], "Klinische Medizin")
        self.assertIn("Fall #1", summary_de["missed_questions"][0]["title"])

        # LLMClient errors localized
        llm_es = LLMClient()
        try:
            llm_es.configure_from_settings({"ui_language": "es", "gemini_api_key": ""})
            st_es = llm_es.check_status()
            self.assertFalse(st_es["online"])
            self.assertIn("clave", str(st_es["error"]).lower())
            with self.assertRaises(RuntimeError) as cm_emb_es:
                llm_es.embed_texts(["test"])
            self.assertIn("clave", str(cm_emb_es.exception).lower())
        finally:
            llm_es.close()

    def test_qbank_ui_strings_completeness_collisions_plurals_and_flags(self):
        # Required keys across all 5 languages
        required_keys = (
            "legal_disclaimer", "media_source_link", "support_title", "support_body",
            "support_cta", "support_short", "key_clues_empty", "rag_grounding_unavailable",
            "web_grounding_unavailable", "flag_high", "flag_low", "flag_crit",
        )
        for lang_code in i18n.SUPPORTED_LANGUAGES:
            s_map = i18n.get_qbank_ui_strings(lang_code)
            for k in required_keys:
                self.assertTrue(str(s_map.get(k) or "").strip(), f"Missing {k} for lang={lang_code}")
            self.assertIn("↑", s_map["flag_high"])
            self.assertIn("↓", s_map["flag_low"])

        # FR & ES terminology collisions resolved
        fr_s = i18n.get_qbank_ui_strings("fr")
        self.assertEqual(fr_s["btn_params"], "Paramètres")
        self.assertEqual(fr_s["btn_settings"], "Réglages")
        self.assertIn("Réglages", fr_s["ai_offline_msg"])
        self.assertIn("Réglages", fr_s["ai_offline_tip"])

        es_s = i18n.get_qbank_ui_strings("es")
        self.assertIn("K: pistas", es_s["mcq_shortcuts"])
        self.assertIn("H: sugerencia", es_s["mcq_shortcuts"])
        self.assertNotIn("H: pista", es_s["mcq_shortcuts"])

        # CLDR singular helper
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

    def test_multilingual_patient_svg_semiology_es_fr_de(self):
        base_paz = {"iniziali": "P.T.", "eta": 55, "sesso": "M", "postura_decubito": "supino"}
        base_vit = {"pa_sistolica": 122, "pa_diastolica": 78, "fc": 78, "fr": 16, "spo2": 98, "tc": 36.7, "gcs": 15}
        baseline_svg = patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": "Normal"})

        for phrase in ("Ictérico, ictericia escleral", "Ikterisch, Sklerenikterus", "Ictère franc des téguments"):
            self.assertIn("#F2E285", patient_svg.render_patient_svg({**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase}))
        for neg_phrase in ("Sin ictericia ni cianosis", "Sans ictère", "Kein Ikterus"):
            self.assertNotIn("#F2E285", patient_svg.render_patient_svg({**base_paz, "colorito_cute": neg_phrase}, base_vit, {"esame_obiettivo": neg_phrase}))
        for phrase in ("Lippenzyanose, zyanotisch", "Cyanose des lèvres", "Labios cianóticos"):
            svg_c = patient_svg.render_patient_svg({**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase})
            self.assertTrue("#786A9C" in svg_c or "#5D527C" in svg_c)
        for phrase in ("Blässe der Haut", "Pâleur cutanéo-muqueuse", "Palidez mucocutánea"):
            svg_p = patient_svg.render_patient_svg({**base_paz, "colorito_cute": phrase}, base_vit, {"esame_obiettivo": phrase})
            self.assertTrue(any(hx in svg_p for hx in ("#FAF2EC", "#EEDDD3", "#C9B09E", "#E6D2BE")))
        for phrase in ("Kaltschweißig", "Sueurs profuses", "Diaforesis intensa"):
            self.assertIn("#DFF4FF", patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": phrase}))
        for phrase in ("Halsvenenstauung", "Turgescence jugulaire", "Ingurgitación yugular", "Beinödeme beidseits", "Œdèmes des membres inférieurs", "Edemas con fóvea en tobillos"):
            self.assertNotEqual(patient_svg.render_patient_svg(base_paz, base_vit, {"esame_obiettivo": phrase}), baseline_svg)

    def test_ast_all_tr_calls_have_5_languages_and_qt_mnemonics_escaped(self):
        from clinsym_for_anki.ui.theme import qt_text

        self.assertEqual(qt_text("AI Engine & Sources"), "AI Engine && Sources")
        self.assertEqual(qt_text("Plain text"), "Plain text")

        missing_calls: list[str] = []
        for py_file in sorted(ADDON_DIR.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname == "tr":
                        kws = {kw.arg for kw in node.keywords if kw.arg}
                        miss = [k for k in ("it", "en", "es", "fr", "de") if k not in kws]
                        if miss:
                            missing_calls.append(f"{py_file.relative_to(ROOT)}:{node.lineno} missing {miss}")
        self.assertEqual(missing_calls, [])

        mnemonic_ctors = {"QGroupBox", "QCheckBox", "QPushButton", "QAction", "QRadioButton"}
        mnemonic_methods = {"addTab", "addAction"}
        unescaped: list[str] = []

        def _has_unescaped_tr(expr: ast.AST) -> bool:
            if isinstance(expr, ast.Call):
                f = expr.func
                n = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
                if n == "qt_text":
                    return False
                if n == "tr":
                    return True
            return any(_has_unescaped_tr(ch) for ch in ast.iter_child_nodes(expr))

        for py_file in sorted((ADDON_DIR / "ui").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = node.func
                    fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if fname in mnemonic_ctors and node.args and _has_unescaped_tr(node.args[0]):
                        unescaped.append(f"{py_file.relative_to(ROOT)}:{node.lineno} {fname}(...)")
                    elif fname in mnemonic_methods:
                        arg = node.args[1] if fname == "addTab" and len(node.args) >= 2 else (node.args[0] if node.args else None)
                        if arg is not None and _has_unescaped_tr(arg):
                            unescaped.append(f"{py_file.relative_to(ROOT)}:{node.lineno} .{fname}(...)")
        self.assertEqual(unescaped, [])


class TestThemeAndAccessibilityCss(unittest.TestCase):
    """Dark mode detection, WCAG focus & struck contrast, CSS pre-wrap, and Qt QSS focus ordering."""

    @requires_pyqt6
    def test_is_dark_mode_respects_anki_night_mode_false(self):
        mods, fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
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
            fake_aqt.qt.QApplication = types.SimpleNamespace(instance=lambda: fake_app)

            fake_aqt.theme.theme_manager = types.SimpleNamespace(night_mode=False)
            self.assertFalse(theme_mod.is_dark_mode({"theme_mode": "auto"}))
            dark_pal.color.assert_not_called()

            fake_aqt.theme.theme_manager = types.SimpleNamespace(night_mode=True)
            self.assertTrue(theme_mod.is_dark_mode({"theme_mode": "auto"}))

            fake_aqt.theme.theme_manager = types.SimpleNamespace()
            self.assertTrue(theme_mod.is_dark_mode({"theme_mode": "auto"}))
            dark_pal.color.assert_called_once()
            self.assertEqual(theme_mod.qt_dialog_accepted(), 1)

    def test_wcag_focus_contrast_struck_opacity_pre_wrap_and_qss_order(self):
        focus_rules = re.findall(r"[^\n{}]*:focus(?:-visible)?[^{]*\{[^}]+\}", QBANK_HEAD_CSS)
        self.assertGreaterEqual(len(focus_rules), 5)
        for rule in focus_rules:
            self.assertNotIn("--accent-ui", rule)
            self.assertNotIn("outline: none", rule)

        m_struck = re.search(r"\.opt-item\.struck\s+\.opt-text\s*\{([^}]+)\}", QBANK_HEAD_CSS)
        self.assertIsNotNone(m_struck)
        assert m_struck is not None
        self.assertNotIn("opacity", m_struck.group(1))
        self.assertIn("line-through", m_struck.group(1))
        self.assertIn("white-space: pre-wrap", QBANK_HEAD_CSS)
        self.assertIn("body.dark", QBANK_HEAD_CSS)

        theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
        pill_light = theme_mod.get_browser_pill_stylesheet(False)
        pill_dark = theme_mod.get_browser_pill_stylesheet(True)
        self.assertIn("QPushButton#clinsymBrowserBtn:focus", pill_light)
        self.assertIn("#1B6F7B", pill_light)
        self.assertIn("QPushButton#clinsymBrowserBtn:focus", pill_dark)
        self.assertIn("#4ec0d0", pill_dark)

        for is_dark, expected_col in ((False, "#1B6F7B"), (True, "#4ec0d0")):
            qss = theme_mod.get_scoped_dialog_stylesheet(is_dark, ui_scale="normal")
            for variant in ('QPushButton[primary="true"]', 'QPushButton[danger="true"]', 'QPushButton[support="true"]'):
                base_idx = qss.index(variant + " {")
                focus_sel = variant + ":focus"
                self.assertIn(focus_sel, qss)
                self.assertGreater(qss.index(focus_sel), base_idx)
            self.assertIn("QTabBar::tab:focus", qss)
            self.assertIn(expected_col, qss[qss.index("QTabBar::tab:focus") : qss.index("QTabBar::tab:focus") + 120])

        qss_light = theme_mod.get_scoped_dialog_stylesheet(is_dark=False)
        m_tab_sel = re.search(r"QTabBar::tab:selected\s*\{([^}]+)\}", qss_light)
        self.assertIsNotNone(m_tab_sel)
        assert m_tab_sel is not None
        self.assertIn("#1B6F7B", m_tab_sel.group(1))


if __name__ == "__main__":
    unittest.main()
