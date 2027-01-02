"""Tests for session_launcher, browser_integration, _ServiceRegistry, SettingsDialog, SourcesDialog, and HistoryDialog."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import open_access_media, storage
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import media_to_data_uri
from clinsym_for_anki.core.rag_engine import LocalRAGEngine
from clinsym_for_anki.core.session_manager import QBankSession
from tests._helpers import (
    MockCard,
    MockCollection,
    MockNote,
    count_widget_in_layout,
    make_aqt_stubs_with_real_pyqt6,
    make_sample_card,
    make_valid_png,
    patch_storage_dirs,
    requires_pyqt6,
)


@requires_pyqt6
class TestSessionLauncher(unittest.TestCase):
    """Direct behavioral coverage for clinsym_for_anki.ui.session_launcher.launch_session_from_cards."""

    def test_launch_empty_cards_shows_localized_warning_and_returns_none(self):
        mods, _fake_aqt, fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            sl_mod = importlib.import_module("clinsym_for_anki.ui.session_launcher")
            importlib.reload(sl_mod)

            expected_sub = {
                "it": "flashcard",
                "en": "flashcard",
                "es": "tarjeta",
                "fr": "carte",
                "de": "Karteikarte",
            }
            for lang, sub in expected_sub.items():
                storage.save_settings({"ui_language": lang})
                fake_utils.showWarning.reset_mock()
                parent_sentinel = object()
                with patch.object(sl_mod, "ClinSymQBankWindow") as mock_win_cls:
                    res = sl_mod.launch_session_from_cards([], default_title="Empty", parent=parent_sentinel)
                self.assertIsNone(res)
                mock_win_cls.assert_not_called()
                fake_utils.showWarning.assert_called_once()
                msg_arg = fake_utils.showWarning.call_args[0][0]
                kw = fake_utils.showWarning.call_args[1]
                self.assertIn(sub, msg_arg)
                self.assertEqual(kw.get("title"), "ClinSym")
                self.assertIs(kw.get("parent"), parent_sentinel)

    def test_launch_with_cards_creates_session_and_activates_window(self):
        mods, _fake_aqt, fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings({"ui_language": "en"})
            sl_mod = importlib.import_module("clinsym_for_anki.ui.session_launcher")
            importlib.reload(sl_mod)

            fake_win = MagicMock()
            cards = [make_sample_card(cid=1, nid=10), make_sample_card(cid=2, nid=20)]
            with patch.object(sl_mod, "ClinSymQBankWindow", return_value=fake_win) as mock_win_cls:
                win = sl_mod.launch_session_from_cards(cards, default_title="Cardiology Review", auto_generate_first=True)

            self.assertIs(win, fake_win)
            fake_utils.showWarning.assert_not_called()
            mock_win_cls.assert_called_once()
            created_sess = mock_win_cls.call_args[0][0]
            self.assertEqual(created_sess.title, "Cardiology Review")
            self.assertEqual(len(created_sess.pool_cards), 2)
            self.assertTrue(mock_win_cls.call_args[1].get("auto_generate_first"))
            fake_win.show.assert_called_once()
            fake_win.raise_.assert_called_once()
            fake_win.activateWindow.assert_called_once()


@requires_pyqt6
class TestBrowserIntegrationAndServices(unittest.TestCase):
    """Anki hooks, selection/sidebar caps, shortcut refresh, and _ServiceRegistry lifecycle."""

    def test_hooks_profile_switch_and_shortcut_refresh(self):
        mods, fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6(real_mw=True)
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            from PyQt6 import QtWidgets

            bi_mod = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(bi_mod)
            bi_mod._HOOKS_REGISTERED = False

            storage.save_settings({"ui_language": "en", "browser_shortcut": "Ctrl+Shift+K"})
            bi_mod.register_hooks()
            self.assertIn(bi_mod.on_profile_did_open, fake_aqt.gui_hooks.profile_did_open)
            acts = fake_aqt.mw._clinsym_tools_actions
            self.assertEqual(acts[3].text(), "ClinSym Settings...")

            storage.save_settings({"ui_language": "de"})
            bi_mod.on_profile_did_open()
            self.assertEqual(acts[3].text(), "ClinSym-Einstellungen...")

            # Browser menu action shortcut updates live via refresh_browser_buttons()
            browser = QtWidgets.QMainWindow()
            browser.form = types.SimpleNamespace(menubar=browser.menuBar())
            bi_mod.on_browser_menus_did_init(browser)
            storage.update_settings({"browser_shortcut": "Ctrl+Alt+Q"})
            bi_mod.refresh_browser_buttons()
            a_sess = bi_mod._BROWSER_MENU_ACTIONS[-1][0]()
            self.assertEqual(a_sess.shortcut().toString().lower(), "ctrl+alt+q")

            # Browser context menu, theme_did_change, and profile_will_close hooks execute cleanly
            ctx_menu = QtWidgets.QMenu(browser)
            browser.selectedCards = lambda: [101]
            browser.selectedNotes = lambda: [201]
            bi_mod.on_browser_will_show_context_menu(browser, ctx_menu)
            self.assertGreaterEqual(len(ctx_menu.actions()), 1)
            bi_mod.on_theme_did_change()
            bi_mod.on_profile_will_close()
            browser.close()
            browser.deleteLater()

    def test_massive_selection_cap_and_sidebar_suspended_exclusion_stratified_sampling(self):
        mods, fake_aqt, fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            bi = importlib.import_module("clinsym_for_anki.ui.browser_integration")
            importlib.reload(bi)

            cap = getattr(bi, "MAX_BROWSER_SELECTION_CARDS", None)
            self.assertIsNotNone(cap)
            assert cap is not None
            self.assertLessEqual(cap, 5000)

            fake_browser = MagicMock()
            fake_browser.selectedCards.return_value = list(range(1, cap + 500))
            fake_browser.selectedNotes.return_value = []
            fake_aqt.mw.col = MagicMock()
            captured_cids: list[int] = []
            sample = make_sample_card()
            with patch.object(
                bi,
                "extract_cards_from_anki_collection",
                side_effect=lambda col_arg, card_ids=None, **kw: (captured_cids.extend(card_ids or []), [sample])[1],
            ), patch.object(bi, "launch_session_from_cards") as mock_launch:
                bi._trigger_from_browser(fake_browser, auto_generate_first=False)
            self.assertEqual(len(captured_cids), cap)
            fake_utils.showWarning.assert_called_once()
            mock_launch.assert_called_once()

            # Sidebar search query resolution for DECK, TAG, DECK_ROOT, TAG_NONE
            self.assertEqual(
                bi._resolve_sidebar_search(types.SimpleNamespace(item_type="DECK", full_name="Cardio::SCA"))[0],
                'deck:"Cardio::SCA"',
            )
            self.assertEqual(
                bi._resolve_sidebar_search(types.SimpleNamespace(item_type="TAG", full_name="Medicina"))[0],
                'tag:"Medicina"',
            )
            self.assertEqual(bi._resolve_sidebar_search(types.SimpleNamespace(item_type="DECK_ROOT", full_name=""))[0], "")
            self.assertEqual(bi._resolve_sidebar_search(types.SimpleNamespace(item_type="TAG_NONE", full_name=""))[0], "")

            # Sidebar: excludes suspended BEFORE 500-card cap, stratified across deck, warns on truncation
            nt_calls = [0]
            all_cards_map: dict[int, MockCard] = {}
            suspended_cids = list(range(1, 701))
            active_cids = list(range(701, 1501))
            for cid in suspended_cids:
                all_cards_map[cid] = MockCard(cid, 1, MockNote(cid, 1, [f"Susp {cid} front", "Back"], ["Tag"], nt_calls), queue=-1)
            for cid in active_cids:
                all_cards_map[cid] = MockCard(cid, 1, MockNote(cid, 1, [f"Active {cid} front", "Back"], ["Tag"], nt_calls), queue=2)

            class _SidebarCol(MockCollection):
                def __init__(self, cmap):
                    super().__init__(cmap)
                    self.queries: list[str] = []

                def find_cards(self, query: str) -> list[int]:
                    self.queries.append(query)
                    return list(active_cids) if "-is:suspended" in query else list(suspended_cids) + list(active_cids)

            col = _SidebarCol(all_cards_map)
            cards, total_matching, sampled = bi._collect_sidebar_cards(col, 'deck:"AnKing"', {"exclude_suspended": True}, max_cards=500)
            self.assertTrue(any("-is:suspended" in q for q in col.queries))
            self.assertEqual((total_matching, sampled, len(cards)), (800, 500, 500))
            self.assertTrue(all(not c.is_suspended for c in cards))
            self.assertGreater(max(c.cid for c in cards), 1400)

            fake_utils.showWarning.reset_mock()
            fake_aqt.mw.col = col
            fake_menu = MagicMock()
            triggered_cb = []

            def _add_act(_t):
                act = MagicMock()
                act.triggered.connect.side_effect = lambda cb: triggered_cb.append(cb)
                return act

            fake_menu.addAction.side_effect = _add_act
            bi.on_browser_sidebar_context_menu(
                types.SimpleNamespace(browser=None), fake_menu, types.SimpleNamespace(item_type="DECK", full_name="AnKing"), None
            )
            with patch.object(bi, "launch_session_from_cards") as mock_launch2:
                triggered_cb[0](False)
            fake_utils.showWarning.assert_called_once()
            mock_launch2.assert_called_once()

    def test_service_registry_lifecycle_reset_data_uri_clear_and_abandoned_threads(self):
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            reg = ui_mod._ServiceRegistry()
            reg.ensure_initialized({"gemini_api_key": "AIzaSyCrit01TestKey123456789"})
            old_llm, old_media = reg.llm, reg.media
            assert old_llm is not None and old_media is not None

            fake_win = MagicMock()
            fake_win.session = types.SimpleNamespace(session_id="sess_reg_1")
            reg.register_window(fake_win)
            self.assertIs(reg.find_window_for_session("sess_reg_1"), fake_win)
            reg.notify_theme_changed()
            fake_win.refresh_theme.assert_called_once()

            # AUD-039: notify_settings_changed forwards ai_changed flag cleanly
            reg.notify_settings_changed(ai_changed=False)
            fake_win.refresh_from_settings.assert_called_once_with(ai_changed=False)
            fake_win.refresh_from_settings.reset_mock()
            reg.notify_settings_changed(ai_changed=True)
            fake_win.refresh_from_settings.assert_called_once_with(ai_changed=True)

            class _FakeSig:
                def __init__(self):
                    self.cbs = []

                def connect(self, cb):
                    self.cbs.append(cb)

                def emit(self):
                    for cb in list(self.cbs):
                        cb()

            class _FakeWorker:
                def __init__(self):
                    self.finished = _FakeSig()
                    self.running = True
                    self.request_stop = MagicMock()
                    self.wait = MagicMock()
                    self.deleteLater = MagicMock()

                def isRunning(self):
                    return self.running

            w = _FakeWorker()
            reg.track_background_thread(w)
            with tempfile.TemporaryDirectory() as td:
                img_dir = Path(td) / "images"
                img_dir.mkdir()
                px = img_dir / "x.png"
                px.write_bytes(make_valid_png(10, 10) + b"\x00" * 500)
                media_to_data_uri({"local_path": str(px)}, allowed_dir=img_dir)
                self.assertGreater(len(open_access_media._DATA_URI_MEM_CACHE), 0)

                reg.close_all_windows()
                self.assertEqual(len(open_access_media._DATA_URI_MEM_CACHE), 0)

            fake_win.close.assert_called_once()
            w.request_stop.assert_called_once()
            self.assertTrue(old_llm._session._closed)
            self.assertTrue(old_media._session._closed)
            self.assertIsNone(reg.llm)
            self.assertIsNone(reg.media)
            self.assertIn(w, ui_mod._ABANDONED_THREADS)
            w.running = False
            w.finished.emit()
            self.assertNotIn(w, ui_mod._ABANDONED_THREADS)

            # Re-init after profile switch allocates fresh non-closed services
            reg.ensure_initialized({"gemini_api_key": "AIzaSyCrit01TestKey123456789"})
            self.assertIsNot(reg.llm, old_llm)
            self.assertFalse(reg.llm._session._closed)
            reg.close_all_windows()


@requires_pyqt6
class TestDialogsBehavioral(unittest.TestCase):
    """SettingsDialog, SourcesDialog, and HistoryDialog headless PyQt6 behavioral tests."""

    def test_privacy_and_no_phi_disclosures_rendered_in_all_5_languages(self):
        """Behavioral replacement for source-grep AUD-004: instantiates real dialogs across all 5 languages."""
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        from PyQt6.QtWidgets import QLabel

        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(sd_mod)
            importlib.reload(src_mod)

            fake_svc = MagicMock()
            rag_llm = LLMClient()
            fake_svc.rag = LocalRAGEngine(rag_llm, cache_dir=Path(td) / "rag")
            try:
                # Verify every supported language displays a privacy/no-PHI disclosure in both dialogs
                phi_keywords = {
                    "it": ("phi", "dati reali di pazienti", "pazienti reali", "gemini"),
                    "en": ("phi", "real patient", "patient data", "gemini"),
                    "es": ("phi", "pacientes reales", "gemini"),
                    "fr": ("phi", "patients réels", "gemini"),
                    "de": ("phi", "echte patient", "patientendaten", "gemini"),
                }
                for lang, kws in phi_keywords.items():
                    storage.save_settings({"ui_language": lang})
                    with patch.object(sd_mod.SettingsDialog, "_run_verify", lambda self: None):
                        sdlg = sd_mod.SettingsDialog()
                        try:
                            all_txt = " ".join(lbl.text() for lbl in sdlg.findChildren(QLabel)).lower()
                            self.assertTrue(any(k in all_txt for k in kws), f"SettingsDialog missing privacy/no-PHI notice for lang={lang}")
                            self.assertIn("gemini", all_txt)
                        finally:
                            sdlg.close()
                            sdlg.deleteLater()

                    with patch.object(src_mod, "get_services", return_value=fake_svc):
                        src_dlg = src_mod.SourcesDialog()
                        try:
                            all_src_txt = " ".join(lbl.text() for lbl in src_dlg.findChildren(QLabel)).lower()
                            self.assertTrue(
                                any(k in all_src_txt for k in kws),
                                f"SourcesDialog missing RAG/no-PHI notice for lang={lang}",
                            )
                        finally:
                            src_dlg.close()
                            src_dlg.deleteLater()
            finally:
                rag_llm.close()

    def test_index_worker_passes_stop_event_and_closes_tls_on_exit_and_error(self):
        """Behavioral replacement for source-grep AUD-007: executes real _IndexWorker.run()."""
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, mods):
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(src_mod)

            f1 = Path(td) / "notes.txt"
            f1.write_text("Clinical cardiology notes for RAG indexing.", encoding="utf-8")

            seen_stop_events: list[object] = []
            fake_rag = MagicMock()
            fake_rag.llm = MagicMock()
            fake_rag.llm._session = MagicMock()

            def _fake_index(filename, raw_bytes, **kw):
                seen_stop_events.append(kw.get("stop_event"))
                return {"doc_hash": "a" * 32}

            fake_rag.index_file.side_effect = _fake_index

            worker = src_mod._IndexWorker([str(f1)], fake_rag, {"ui_language": "en", "gemini_api_key": ""})
            worker.run()
            self.assertEqual(len(seen_stop_events), 1)
            self.assertIs(seen_stop_events[0], worker._stop_event)
            fake_rag.llm._session.close_current_thread_session.assert_called_once()

            # Also closes TLS session when indexing raises an exception
            fake_rag.llm._session.close_current_thread_session.reset_mock()
            fake_rag.index_file.side_effect = RuntimeError("corrupt file")
            worker2 = src_mod._IndexWorker([str(f1)], fake_rag, {"ui_language": "en", "gemini_api_key": ""})
            worker2.run()
            fake_rag.llm._session.close_current_thread_session.assert_called_once()

    def test_settings_dialog_auto_options_patch_merge_oserror_accessible_names_and_clear_sessions(self):
        mods, _fake_aqt, fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        from PyQt6.QtWidgets import QLabel

        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.save_settings(
                {"ui_language": "auto", "guideline_profile": "auto", "default_card_filter": "lapsed", "exclude_suspended": False, "active_doc_hashes": []}
            )
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(sd_mod)
            importlib.reload(qw_mod)

            with patch.object(sd_mod.SettingsDialog, "_run_verify", lambda self: None):
                dlg = sd_mod.SettingsDialog()
                try:
                    self.assertTrue(dlg.inp_gemini_key.accessibleName().strip())
                    self.assertGreaterEqual(len([lbl for lbl in dlg.findChildren(QLabel) if lbl.buddy() is not None]), 5)
                    self.assertEqual(dlg.cmb_ui_lang.currentData(), "auto")
                    self.assertEqual(dlg.cmb_gl_profile.currentData(), "auto")
                    self.assertEqual(dlg.cmb_card_filter.currentData(), "lapsed")
                    self.assertFalse(dlg.chk_exclude_suspended.isChecked())

                    # External active_doc_hashes update must be preserved when dialog saves
                    doc_h = "a" * 32
                    storage.update_settings({"active_doc_hashes": [doc_h]})
                    dlg._select_combo(dlg.cmb_card_filter, "mature")
                    dlg.chk_exclude_suspended.setChecked(True)
                    dlg._on_save()

                    raw_after = storage.load_raw_settings()
                    self.assertEqual(raw_after["ui_language"], "auto")
                    self.assertEqual(raw_after["guideline_profile"], "auto")
                    self.assertEqual(raw_after["default_card_filter"], "mature")
                    self.assertTrue(raw_after["exclude_suspended"])
                    self.assertEqual(raw_after["active_doc_hashes"], [doc_h])

                    # OSError during save shows warning without raising
                    fake_utils.showWarning.reset_mock()
                    with patch.object(sd_mod, "update_settings", side_effect=OSError("disk full")):
                        dlg._on_save()
                    fake_utils.showWarning.assert_called_once()

                    # _clear_sessions marks open QBankWindow _deleted_from_disk so closeEvent does not re-save
                    sess = QBankSession.create_from_cards([make_sample_card()], title="Neuro", settings={"ui_language": "fr"})
                    sess.append_next_question_slot()
                    sess.save()
                    with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                        win = qw_mod.ClinSymQBankWindow(sess)
                        dlg._clear_sessions()
                        self.assertTrue(win._deleted_from_disk)
                        self.assertFalse(storage.session_snapshot_exists(sess.session_id))
                        ui_mod.SERVICES.close_all_windows()
                finally:
                    dlg.close()
                    dlg.deleteLater()

    def test_sources_dialog_scales_partial_batch_fallback_and_resize(self):
        mods, _fake_aqt, fake_utils, app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            tmp_path = Path(td)
            storage.ensure_user_dirs()
            theme_mod = importlib.import_module("clinsym_for_anki.ui.theme")
            sd_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(theme_mod)
            importlib.reload(sd_mod)

            # Tab widget scroll buttons enabled
            tabs = mods["aqt.qt"].QTabWidget()
            theme_mod.configure_tab_widget(tabs)
            self.assertTrue(tabs.usesScrollButtons() and tabs.tabBar().usesScrollButtons())

            # btn_upload added exactly once across all UI scales
            for scale in ("normal", "large", "xlarge"):
                storage.save_settings({"ui_scale": scale, "ui_language": "it"})
                d = sd_mod.SourcesDialog()
                try:
                    self.assertEqual(count_widget_in_layout(d.layout(), d.btn_upload), 1)
                finally:
                    d.close()
                    d.deleteLater()

            # Partial batch failure reloads already-indexed doc & shows redacted BM25 fallback tooltip
            secret_key = "AIzaSySecretRagKey998877665544"
            fake_llm = LLMClient(gemini_api_key=secret_key)
            try:
                rag = LocalRAGEngine(fake_llm, cache_dir=tmp_path / "rag_cache")
                with patch.object(fake_llm, "embed_texts", side_effect=RuntimeError(f"429 quota exceeded for {secret_key}")):
                    meta = rag.index_file(
                        "cardio.md",
                        b"# Scompenso\n\nLa furosemide e' un diuretico dell'ansa.\n",
                        embed_model="gemini::gemini-embedding-001",
                        lang="en",
                    )
                self.assertEqual(meta["embed_model"], "bm25_only")
                self.assertNotIn(secret_key, str(meta.get("embed_fallback_reason") or ""))

                storage.save_settings({"ui_language": "en", "active_doc_hashes": []})
                fake_svc = MagicMock(rag=rag)
                with patch.object(sd_mod, "get_services", return_value=fake_svc), patch.object(
                    ui_mod.SERVICES, "notify_settings_changed"
                ) as mock_notify:
                    dlg_src = sd_mod.SourcesDialog()
                    try:
                        dlg_src.list_docs.clear()
                        dlg_src._worker = MagicMock(indexed_hashes=[meta["doc_hash"]])
                        dlg_src._on_index_err("File #2 unreadable")
                        self.assertEqual(dlg_src.list_docs.count(), 1)
                        row_w = dlg_src.list_docs.itemWidget(dlg_src.list_docs.item(0))
                        lbls = row_w.findChildren(mods["aqt.qt"].QLabel)
                        self.assertTrue(any("429" in lbl.toolTip() and secret_key not in lbl.toolTip() for lbl in lbls))
                        self.assertIn(meta["doc_hash"], storage.load_settings()["active_doc_hashes"])
                        mock_notify.assert_called()

                        # OSError in toggle handler shows warning without raising
                        fake_utils.showWarning.reset_mock()
                        with patch.object(sd_mod, "update_settings", side_effect=OSError("ro fs")):
                            dlg_src._on_doc_toggled("b" * 32, True)
                        fake_utils.showWarning.assert_called_once()

                        # Show & resize keeps rows visible with non-zero height
                        dlg_src.show()
                        app.processEvents()
                        live_rw = dlg_src.list_docs.itemWidget(dlg_src.list_docs.item(0))
                        self.assertIsNotNone(live_rw)
                        self.assertTrue(live_rw.isVisible() and live_rw.geometry().height() >= 40)
                        dlg_src.resize(520, 500)
                        app.processEvents()
                        live_rw2 = dlg_src.list_docs.itemWidget(dlg_src.list_docs.item(0))
                        self.assertIsNotNone(live_rw2)
                        self.assertTrue(live_rw2.isVisible() and live_rw2.geometry().height() >= 40)
                    finally:
                        dlg_src.close()
                        dlg_src.deleteLater()
            finally:
                fake_llm.close()

    def test_history_dialog_locale_formatting_visibility_and_delete(self):
        mods, _fake_aqt, _fake_utils, app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            storage.ensure_user_dirs()
            hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            ui_mod = importlib.import_module("clinsym_for_anki.ui")
            importlib.reload(hd_mod)
            importlib.reload(qw_mod)

            ts_sample = 1735641600.0
            self.assertIn(".", hd_mod._format_local_datetime(ts_sample, "de"))
            self.assertEqual(hd_mod._format_local_datetime(1e18, "en"), "")
            self.assertEqual(hd_mod._format_local_decimal(87.5, "en", 1), "87.5")
            self.assertEqual(hd_mod._format_local_decimal(87.5, "it", 1), "87,5")
            self.assertEqual(hd_mod._format_local_decimal(87.5, "de", 1), "87,5")

            storage.save_settings({"ui_language": "fr"})
            sess = QBankSession.create_from_cards([make_sample_card()], title="Cardio", settings={"ui_language": "fr"})
            sess.append_next_question_slot()
            sess.save()
            loaded = QBankSession.load(sess.session_id)
            assert loaded is not None
            with patch.object(qw_mod.ClinSymQBankWindow, "_probe_ai_status"):
                win = qw_mod.ClinSymQBankWindow(loaded)
                hdlg = hd_mod.HistoryDialog()
                try:
                    hdlg.show()
                    app.processEvents()
                    self.assertGreaterEqual(hdlg.list_w.count(), 1)
                    rw = hdlg.list_w.itemWidget(hdlg.list_w.item(0))
                    self.assertTrue(rw.isVisible() and rw.geometry().height() >= 40)
                    hdlg._delete_session(loaded.session_id, "Cardio")
                    self.assertTrue(win._deleted_from_disk)
                    self.assertFalse(storage.session_snapshot_exists(loaded.session_id))
                finally:
                    hdlg.close()
                    hdlg.deleteLater()
                    ui_mod.SERVICES.close_all_windows()


if __name__ == "__main__":
    unittest.main()
