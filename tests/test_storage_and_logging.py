"""Tests for storage settings persistence, permissions, Windows DPAPI, language migration, and redacted logging."""

from __future__ import annotations

import base64
import ctypes
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import logging_utils, storage
from tests._helpers import patch_storage_dirs


class TestStorageSettingsAndSecurity(unittest.TestCase):
    """Settings persistence, sanitization, permissions, DPAPI, and locale auto-detection."""

    def test_legacy_language_migration_preserved(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            storage.ensure_user_dirs()
            storage.SETTINGS_FILE.write_text(
                json.dumps({"language": "fr", "default_card_filter": "unsuspended"}),
                encoding="utf-8",
            )
            loaded = storage.load_settings()
            self.assertEqual(loaded["ui_language"], "fr")
            self.assertEqual(loaded["default_card_filter"], "all")
            self.assertTrue(loaded["exclude_suspended"])

            storage.SETTINGS_FILE.write_text(
                json.dumps({"language": "fr", "ui_language": "de"}),
                encoding="utf-8",
            )
            self.assertEqual(storage.load_settings()["ui_language"], "de")

    def test_save_and_update_settings_preserve_auto_language_and_guideline(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            saved = storage.save_settings({"ui_language": "auto", "guideline_profile": "auto"})
            self.assertEqual(saved["ui_language"], "en")
            self.assertEqual(saved["guideline_profile"], "intl_who")

            on_disk = json.loads(storage.SETTINGS_FILE.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["ui_language"], "auto")
            self.assertEqual(on_disk["guideline_profile"], "auto")

            fake_anki = types.ModuleType("anki")
            fake_anki_lang = types.ModuleType("anki.lang")
            fake_anki_lang.current_lang = "it_IT"
            fake_anki.lang = fake_anki_lang
            with patch.dict(sys.modules, {"anki": fake_anki, "anki.lang": fake_anki_lang}):
                loaded_it = storage.load_settings()
                self.assertEqual(loaded_it["ui_language"], "it")
                self.assertEqual(loaded_it["guideline_profile"], "it_eu")

            updated = storage.update_settings({"default_source_mode": "cards_only", "active_doc_hashes": []})
            self.assertEqual(updated["default_source_mode"], "cards_only")
            on_disk2 = json.loads(storage.SETTINGS_FILE.read_text(encoding="utf-8"))
            self.assertEqual(on_disk2["ui_language"], "auto")
            self.assertEqual(on_disk2["guideline_profile"], "auto")
            self.assertEqual(on_disk2["default_source_mode"], "cards_only")

    def test_first_launch_anki_language_auto_detection_all_locales(self):
        s_def = storage._sanitize_settings({"ui_language": "auto", "guideline_profile": "auto"})
        self.assertEqual(s_def["ui_language"], "en")
        self.assertEqual(s_def["guideline_profile"], "intl_who")

        for anki_locale, exp_lang, exp_gl in (
            ("it_IT", "it", "it_eu"),
            ("es-ES", "es", "intl_who"),
            ("fr", "fr", "intl_who"),
            ("de_DE", "de", "intl_who"),
            ("ja_JP", "en", "intl_who"),
            ("en_US", "en", "intl_who"),
        ):
            fake_anki = types.ModuleType("anki")
            fake_anki_lang = types.ModuleType("anki.lang")
            fake_anki_lang.current_lang = anki_locale
            fake_anki.lang = fake_anki_lang
            with patch.dict(sys.modules, {"anki": fake_anki, "anki.lang": fake_anki_lang}):
                self.assertEqual(storage.detect_default_anki_language(), exp_lang)
                s_loc = storage._sanitize_settings({"ui_language": "auto", "guideline_profile": "auto"})
                self.assertEqual(s_loc["ui_language"], exp_lang)
                self.assertEqual(s_loc["guideline_profile"], exp_gl)

    def test_settings_sanitization_drops_stale_ollama_and_traversal_hashes(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            s = storage.load_settings()
            s["active_doc_hashes"] = ["../sessions", "a" * 32]
            s["gemini_api_key"] = "AIzaSyPrivateKey987654"
            s["selected_model"] = "gemma4:latest"
            saved = storage.save_settings(s)
            self.assertEqual(saved["selected_model"], "")
            self.assertEqual(saved["active_doc_hashes"], ["a" * 32])
            if os.name == "posix":
                self.assertEqual(storage.SETTINGS_FILE.stat().st_mode & 0o777, 0o600)

    def test_posix_dir_permissions_and_env_dir_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            u_dir = tp / "ufiles"
            u_dir.mkdir(mode=0o755)
            with patch_storage_dirs(u_dir):
                storage.ensure_user_dirs()
                if os.name == "posix":
                    for d in (
                        storage.USER_FILES_DIR,
                        storage.SESSIONS_DIR,
                        storage.MEDIA_CACHE_DIR,
                        storage.RAG_CACHE_DIR,
                    ):
                        mode = stat.S_IMODE(d.stat().st_mode)
                        self.assertEqual(mode, 0o700, f"{d.name} mode {oct(mode)} != 0o700")

            real_target = tp / "real_target"
            real_target.mkdir()
            sym_dir = tp / "sym_user_dir"
            try:
                sym_dir.symlink_to(real_target)
                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(sym_dir)}):
                    self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")
                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(sym_dir / "nested")}):
                    self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")
            except OSError:
                pass  # Unprivileged Windows may disallow symlinks

            with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_target / "nested")}):
                self.assertEqual(storage._resolve_user_files_dir(), real_target / "nested")

            if os.name == "posix":
                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_target)}), patch(
                    "os.getuid", return_value=real_target.stat().st_uid + 12345
                ):
                    self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")

                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_target)}):
                    self.assertEqual(storage._resolve_user_files_dir(), real_target)

    def test_windows_dpapi_encrypts_at_rest_and_refuses_plaintext_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            win_dir = tp / "win_ufiles"
            secret_key = "AIzaSyWindowsDpapiTestKey1234567890"

            def _fake_protect(s: str) -> str:
                return storage._DPAPI_PREFIX + base64.b64encode(b"ENC:" + s.encode("utf-8")).decode("ascii")

            def _fake_unprotect(s: str) -> str:
                raw = base64.b64decode(s[len(storage._DPAPI_PREFIX) :].encode("ascii"))
                if not raw.startswith(b"ENC:"):
                    raise OSError("DPAPI decrypt failed")
                return raw[4:].decode("utf-8")

            with patch_storage_dirs(win_dir), patch.object(storage, "_is_windows", return_value=True), patch.object(
                storage, "_dpapi_protect", side_effect=_fake_protect
            ), patch.object(storage, "_dpapi_unprotect", side_effect=_fake_unprotect):
                saved = storage.save_settings({"gemini_api_key": secret_key, "ui_language": "en"})
                self.assertEqual(saved["gemini_api_key"], secret_key)

                disk_text = storage.SETTINGS_FILE.read_text(encoding="utf-8")
                self.assertNotIn(secret_key, disk_text)
                disk_data = json.loads(disk_text)
                self.assertTrue(str(disk_data["gemini_api_key"]).startswith(storage._DPAPI_PREFIX))

                loaded = storage.load_settings()
                self.assertEqual(loaded["gemini_api_key"], secret_key)

                # Corrupt DPAPI blob -> must clear key to "" rather than leaking ciphertext
                disk_data["gemini_api_key"] = storage._DPAPI_PREFIX + base64.b64encode(b"BADBLOB").decode("ascii")
                storage.SETTINGS_FILE.write_text(json.dumps(disk_data), encoding="utf-8")
                self.assertEqual(storage.load_settings()["gemini_api_key"], "")

            # Failure during CryptProtectData refuses to write plaintext
            fail_dir = tp / "win_fail"
            with patch_storage_dirs(fail_dir), patch.object(storage, "_is_windows", return_value=True), patch.object(
                storage, "_dpapi_protect", side_effect=OSError("CryptProtectData failed")
            ):
                with self.assertRaises(OSError):
                    storage.save_settings({"gemini_api_key": secret_key})
                if storage.SETTINGS_FILE.exists():
                    self.assertNotIn(secret_key, storage.SETTINGS_FILE.read_text(encoding="utf-8"))

    def test_get_dpapi_dlls_uses_typed_windll(self):
        fake_crypt = MagicMock()
        fake_kernel = MagicMock()
        with patch.object(ctypes, "WinDLL", create=True, side_effect=[fake_crypt, fake_kernel]) as mock_windll:
            c32, k32 = storage._get_dpapi_dlls()
        self.assertIs(c32, fake_crypt)
        self.assertIs(k32, fake_kernel)
        self.assertEqual(mock_windll.call_count, 2)
        self.assertIs(fake_kernel.LocalFree.restype, ctypes.c_void_p)
        self.assertEqual(fake_kernel.LocalFree.argtypes, [ctypes.c_void_p])
        self.assertIs(fake_crypt.CryptProtectData.restype, ctypes.c_int)
        self.assertIs(fake_crypt.CryptUnprotectData.restype, ctypes.c_int)


class TestLoggingAndCorruptSettingsBackup(unittest.TestCase):
    """Rotating redacted logger and corrupt settings.json backup."""

    def test_rotated_log_file_restricted_to_0600_on_posix(self):
        if os.name != "posix":
            self.skipTest("POSIX file permissions only")
        with tempfile.TemporaryDirectory() as td:
            log_f = Path(td) / "test.log"
            handler = logging_utils._PrivateRotatingFileHandler(str(log_f), maxBytes=64, backupCount=2, encoding="utf-8")
            try:
                log_f.write_text("x" * 100, encoding="utf-8")
                os.chmod(log_f, 0o644)
                handler.doRollover()
                rotated = Path(f"{log_f}.1")
                self.assertTrue(rotated.is_file())
                self.assertEqual(stat.S_IMODE(rotated.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(log_f.stat().st_mode), 0o600)
            finally:
                handler.close()

    def test_redacted_rotating_logger_and_corrupt_settings_backup(self):
        secret = "AIzaSyAudit022SuperSecretKey987654321"
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            with patch_storage_dirs(tp):
                try:
                    settings_file = tp / "settings.json"
                    corrupt_payload = f'{{"gemini_api_key": "{secret}", broken_json'
                    settings_file.write_text(corrupt_payload, encoding="utf-8")

                    loaded = storage.load_settings()
                    self.assertIsInstance(loaded, dict)
                    self.assertEqual(loaded["gemini_api_key"], "")

                    bak_file = tp / "settings.json.corrupt.bak"
                    self.assertTrue(bak_file.is_file())
                    self.assertEqual(bak_file.read_text(encoding="utf-8"), corrupt_payload)

                    log_file = tp / "clinsym.log"
                    self.assertTrue(log_file.is_file())
                    logging_utils.log_exception("test_ctx", RuntimeError(f"boom key={secret}"), secrets=(secret,))
                    log_txt = log_file.read_text(encoding="utf-8")
                    self.assertIn("storage.load_settings", log_txt)
                    self.assertIn("[REDACTED]", log_txt)
                    self.assertNotIn(secret, log_txt)
                finally:
                    logging_utils.close_log_handlers()


if __name__ == "__main__":
    unittest.main()
