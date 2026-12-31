"""
TDD regression suite for Batch 2 Session 1 (MEDIO) audit findings:
- AUD-025: strict HTTPS-only, port (None, 443), RFC 1123 DNS LDH labels & .localdomain block in _is_safe_external_url()
- AUD-026: pdftotext absolute binary resolution (+ macOS Homebrew fallback), stdin streaming (zero tempfiles), safe kill Timer
- AUD-027: POSIX 0o700 user dirs, CLINSYM_ANKI_USER_DIR symlink/UID guard, Windows DPAPI encryption for gemini_api_key at rest
- AUD-028: POSIX 0o700/0o600 RAG/SQLite permissions, PRAGMA secure_delete=ON + wal_checkpoint(TRUNCATE) + VACUUM, clear_local_cache() error propagation
- AUD-029: iterative bounded-depth traversal in DOCX _collect_docx_blocks (no RecursionError on 1500 nested <w:sdt>)
- AUD-030: multi-provider secret scanner on all text files in scripts/build_addon.py; _GEMINI_KEY_RE boundary, repr-escaped redaction & CR/LF header guard in http_client.py
- RUN-002: re-indexing all query docs after mid-query SQLite FTS5 corruption self-healing reset
- RUN-003: preserve "auto" on disk for ui_language and guideline_profile across save_settings() and update_settings()
- RUN-004: validate dict JSON root in LLMClient._call_gemini(), check_gemini_status(), and embed_texts()
- RUN-005: normalize None/empty paziente fields and accept opzione/diagnosi aliases in ssm_generator option pre-validation
"""

from __future__ import annotations

import atexit as _atexit
import base64
import builtins
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, patch
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not os.environ.get("CLINSYM_ANKI_USER_DIR"):
    _BATCH2_TMP_DIR = tempfile.TemporaryDirectory()
    _atexit.register(_BATCH2_TMP_DIR.cleanup)
    os.environ["CLINSYM_ANKI_USER_DIR"] = _BATCH2_TMP_DIR.name

from clinsym_for_anki.core import document_parser, http_client, llm_client, rag_engine, ssm_generator, storage
from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.http_client import HttpResponse, HttpSession, redact_secrets
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.rag_engine import LocalRAGEngine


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
            self.eval_calls = []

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
    fake_aqt.dialogs = MagicMock()
    fake_aqt.gui_hooks = fake_hooks
    fake_aqt.utils = fake_utils
    fake_aqt.theme = fake_theme
    fake_aqt.qt = fake_qt
    fake_aqt.webview = fake_webview

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    mods = {
        "aqt": fake_aqt,
        "aqt.qt": fake_qt,
        "aqt.gui_hooks": fake_hooks,
        "aqt.utils": fake_utils,
        "aqt.theme": fake_theme,
        "aqt.webview": fake_webview,
    }
    return mods, fake_aqt, fake_utils, app


def _build_nested_docx_bytes(depth: int) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    open_tags = "<w:sdt><w:sdtContent>" * depth
    close_tags = "</w:sdtContent></w:sdt>" * depth
    xml_doc = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>'
        f"<w:p><w:r><w:t>Titolo iniziale documento</w:t></w:r></w:p>"
        f"<w:sdt><w:sdtContent><w:p><w:r><w:t>Paragrafo annidato superficiale</w:t></w:r></w:p></w:sdtContent></w:sdt>"
        f"{open_tags}<w:p><w:r><w:t>Profondo</w:t></w:r></w:p>{close_tags}"
        f"<w:p><w:r><w:t>Paragrafo finale documento</w:t></w:r></w:p>"
        f"</w:body></w:document>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_doc)
    return buf.getvalue()


class TestBatch2AuditFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # AUD-025: _is_safe_external_url strict HTTPS, port, DNS LDH, .localdomain
    # ------------------------------------------------------------------
    def test_aud025_is_safe_external_url_strict_https_port_ldh_and_localdomain(self):
        mods, _fake_aqt, _fake_utils, _app = _make_aqt_stubs_with_real_pyqt6()
        with patch.dict(sys.modules, mods):
            qw_mod = importlib.import_module("clinsym_for_anki.ui.qbank_window")
            importlib.reload(qw_mod)

            for good in (
                "https://www.escardio.org/Guidelines",
                "https://en.wikipedia.org/wiki/Shock_(circulatory)",
                "https://www.escardio.org:443/x",
                "https://a.example.com/path",
            ):
                self.assertTrue(qw_mod._is_safe_external_url(good), f"AUD-025: valid URL rejected: {good}")

            for bad in (
                "http://example.com/",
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
                self.assertFalse(qw_mod._is_safe_external_url(bad), f"AUD-025: unsafe URL accepted: {bad}")

    # ------------------------------------------------------------------
    # AUD-026: pdftotext absolute binary, macOS fallback, stdin pipe, safe kill
    # ------------------------------------------------------------------
    def test_aud026_pdftotext_absolute_path_stdin_no_tempfile_macos_fallback_and_safe_kill(self):
        # 1. Binary resolution: shutil.which absolute path & macOS Homebrew fallback
        self.assertTrue(
            hasattr(document_parser, "_resolve_pdftotext_bin"),
            "AUD-026: _resolve_pdftotext_bin helper missing",
        )
        with patch.object(document_parser.shutil, "which", return_value="/usr/bin/pdftotext"):
            resolved = document_parser._resolve_pdftotext_bin()
            self.assertTrue(resolved and os.path.isabs(resolved))

        with patch.object(document_parser.shutil, "which", return_value=None), patch.object(
            sys, "platform", "darwin"
        ), patch("os.path.isfile", side_effect=lambda p: str(p) == "/opt/homebrew/bin/pdftotext"), patch(
            "os.access", side_effect=lambda p, m: str(p) == "/opt/homebrew/bin/pdftotext"
        ):
            self.assertEqual(document_parser._resolve_pdftotext_bin(), "/opt/homebrew/bin/pdftotext")

        # 2. _parse_pdf passes [abs_path, "-", "-"] via stdin without NamedTemporaryFile & survives OSError in Timer kill
        captured: dict[str, object] = {}
        timer_callbacks: list[object] = []
        pdf_payload = b"%PDF-1.4\nfake pdf payload bytes for stdin test"

        class _FakeStdin:
            def __init__(self) -> None:
                self.buf = bytearray()
                self.closed = False

            def write(self, data: bytes) -> int:
                self.buf.extend(data)
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self.closed = True

        class _FakePopen:
            def __init__(self, cmd, **kwargs) -> None:
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                self.stdin = _FakeStdin()
                self.stdout = io.BytesIO(b"Paziente con dispnea acuta e febbre\fPagina 2 referto torace")
                self.kill_called = 0

            def poll(self):
                return None

            def kill(self) -> None:
                self.kill_called += 1
                raise OSError("No such process")

            def wait(self, timeout=None) -> int:
                return 0

        class _CaptureTimer:
            def __init__(self, interval, fn) -> None:
                self.interval = interval
                self.fn = fn
                self.daemon = False
                timer_callbacks.append(fn)

            def start(self) -> None:
                pass

            def cancel(self) -> None:
                pass

        real_import = builtins.__import__

        def _block_pdf_libs(name, *args, **kwargs):
            if name in ("pymupdf", "fitz", "pypdf", "PyPDF2"):
                raise ImportError(f"blocked {name}")
            return real_import(name, *args, **kwargs)

        def _forbid_tempfile(*_a, **_kw):
            raise AssertionError("AUD-026: NamedTemporaryFile must NOT be used for pdftotext")

        with patch.object(builtins, "__import__", side_effect=_block_pdf_libs), patch.object(
            document_parser, "_resolve_pdftotext_bin", return_value="/opt/homebrew/bin/pdftotext"
        ), patch.object(document_parser.tempfile, "NamedTemporaryFile", side_effect=_forbid_tempfile), patch.object(
            document_parser.subprocess, "Popen", side_effect=_FakePopen
        ), patch.object(document_parser.threading, "Timer", side_effect=_CaptureTimer):
            doc = document_parser._parse_pdf("clinical.pdf", pdf_payload, "a" * 64)

        self.assertEqual(captured.get("cmd"), ["/opt/homebrew/bin/pdftotext", "-", "-"])
        kwargs = captured.get("kwargs") or {}
        self.assertEqual(kwargs.get("stdin"), subprocess.PIPE)
        self.assertGreaterEqual(len(doc.pages), 2)
        self.assertIn("dispnea acuta", doc.pages[0].text)
        self.assertTrue(timer_callbacks, "Expected kill timer callback to be registered")
        # Calling the kill timer callback when proc.kill() raises OSError must not raise
        timer_callbacks[0]()

    # ------------------------------------------------------------------
    # AUD-027: POSIX 0o700 user dirs, CLINSYM_ANKI_USER_DIR guard, Windows DPAPI
    # ------------------------------------------------------------------
    def test_aud027_storage_posix_0700_env_dir_validation_and_windows_dpapi(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            u_dir = tp / "ufiles"
            u_dir.mkdir(mode=0o755)
            with _patch_storage_dirs(u_dir):
                storage.ensure_user_dirs()
                if os.name == "posix":
                    for d in (
                        storage.USER_FILES_DIR,
                        storage.SESSIONS_DIR,
                        storage.MEDIA_CACHE_DIR,
                        storage.RAG_CACHE_DIR,
                    ):
                        mode = stat.S_IMODE(d.stat().st_mode)
                        self.assertEqual(mode, 0o700, f"AUD-027: {d.name} mode {oct(mode)} != 0o700")

            # CLINSYM_ANKI_USER_DIR validation: reject symlink and foreign-UID directory
            self.assertTrue(
                hasattr(storage, "_resolve_user_files_dir"),
                "AUD-027: _resolve_user_files_dir helper missing",
            )
            real_target = tp / "real_target"
            real_target.mkdir()
            sym_dir = tp / "sym_user_dir"
            sym_dir.symlink_to(real_target)
            with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(sym_dir)}):
                self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")

            if os.name == "posix":
                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_target)}), patch(
                    "os.getuid", return_value=real_target.stat().st_uid + 12345
                ):
                    self.assertEqual(storage._resolve_user_files_dir(), storage.ADDON_ROOT / "user_files")

                with patch.dict(os.environ, {"CLINSYM_ANKI_USER_DIR": str(real_target)}):
                    self.assertEqual(storage._resolve_user_files_dir(), real_target)

            # Windows DPAPI encryption at rest for gemini_api_key
            self.assertTrue(hasattr(storage, "_DPAPI_PREFIX"), "AUD-027: _DPAPI_PREFIX missing")
            self.assertTrue(hasattr(storage, "_dpapi_protect"), "AUD-027: _dpapi_protect missing")
            self.assertTrue(hasattr(storage, "_dpapi_unprotect"), "AUD-027: _dpapi_unprotect missing")

            win_dir = tp / "win_ufiles"
            secret_key = "AIzaSyWindowsDpapiTestKey1234567890"

            def _fake_protect(s: str) -> str:
                return storage._DPAPI_PREFIX + base64.b64encode(b"ENC:" + s.encode("utf-8")).decode("ascii")

            def _fake_unprotect(s: str) -> str:
                raw = base64.b64decode(s[len(storage._DPAPI_PREFIX) :].encode("ascii"))
                if not raw.startswith(b"ENC:"):
                    raise OSError("DPAPI decrypt failed")
                return raw[4:].decode("utf-8")

            with _patch_storage_dirs(win_dir), patch.object(storage, "_is_windows", return_value=True), patch.object(
                storage, "_dpapi_protect", side_effect=_fake_protect
            ), patch.object(storage, "_dpapi_unprotect", side_effect=_fake_unprotect):
                saved = storage.save_settings({"gemini_api_key": secret_key, "ui_language": "en"})
                self.assertEqual(saved["gemini_api_key"], secret_key)

                disk_text = storage.SETTINGS_FILE.read_text(encoding="utf-8")
                self.assertNotIn(secret_key, disk_text, "AUD-027: plaintext API key written on Windows!")
                disk_data = json.loads(disk_text)
                self.assertTrue(str(disk_data["gemini_api_key"]).startswith(storage._DPAPI_PREFIX))

                loaded = storage.load_settings()
                self.assertEqual(loaded["gemini_api_key"], secret_key)

                # Corrupt DPAPI blob -> must clear key to "" rather than leaking ciphertext
                disk_data["gemini_api_key"] = storage._DPAPI_PREFIX + base64.b64encode(b"BADBLOB").decode("ascii")
                storage.SETTINGS_FILE.write_text(json.dumps(disk_data), encoding="utf-8")
                loaded_bad = storage.load_settings()
                self.assertEqual(loaded_bad["gemini_api_key"], "")

    # ------------------------------------------------------------------
    # AUD-028: RAG SQLite 0o600 / cache_dir 0o700, secure_delete+VACUUM, clear_local_cache error propagation
    # ------------------------------------------------------------------
    def test_aud028_rag_sqlite_0600_secure_delete_vacuum_and_clear_cache_errors(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            cache_dir = tp / "rag_cache"
            llm = LLMClient(gemini_api_key="")
            rag = LocalRAGEngine(llm, cache_dir=cache_dir)

            secret_token = "TOKEN_SEGRETO_CLINICO_AUD028"
            doc_bytes = (
                f"# Capitolo Cardiologia\n\n"
                f"Paziente con {secret_token} e scompenso cardiaco congestizio acuto.\n"
                f"Terapia di prima linea con diuretici dell'ansa e vasodilatatori.\n"
            ).encode("utf-8")
            meta = rag.index_file("manuale_clinico.md", doc_bytes, embed_model="bm25_only")
            doc_hash = meta["doc_hash"]

            # Trigger WAL/FTS5 creation
            hits = rag.retrieve_matching_chunks([doc_hash], secret_token, embed_model="bm25_only")
            self.assertTrue(hits)

            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(cache_dir.stat().st_mode), 0o700)
                fts_path = cache_dir / "rag_fts5.sqlite3"
                self.assertTrue(fts_path.is_file())
                self.assertEqual(
                    stat.S_IMODE(fts_path.stat().st_mode),
                    0o600,
                    f"AUD-028: rag_fts5.sqlite3 mode {oct(stat.S_IMODE(fts_path.stat().st_mode))} != 0o600",
                )
                for suf in ("-wal", "-shm"):
                    aux = Path(str(fts_path) + suf)
                    if aux.is_file():
                        self.assertEqual(stat.S_IMODE(aux.stat().st_mode), 0o600)

            # Delete document -> raw SQLite files must NOT retain deleted plaintext token
            rag.delete_cached_document(doc_hash)
            for suf in ("", "-wal", "-shm"):
                p = Path(str(cache_dir / "rag_fts5.sqlite3") + suf)
                if p.is_file():
                    raw = p.read_bytes()
                    self.assertNotIn(
                        secret_token.encode("utf-8"),
                        raw,
                        f"AUD-028: deleted plaintext token still present in {p.name}",
                    )

            # clear_local_cache() must NOT swallow OSError / PermissionError
            with _patch_storage_dirs(tp):
                with patch.object(rag_engine.shutil, "rmtree", side_effect=PermissionError("locked by AV")):
                    with self.assertRaises(OSError):
                        rag.clear_local_cache()

    # ------------------------------------------------------------------
    # AUD-029: DOCX deeply nested <w:sdt> must not raise RecursionError
    # ------------------------------------------------------------------
    def test_aud029_docx_deeply_nested_sdt_no_recursion_error(self):
        docx_bytes = _build_nested_docx_bytes(1500)
        parsed = document_parser.parse_document("nested.docx", docx_bytes)
        self.assertGreaterEqual(len(parsed.pages), 1)
        full_text = "\n".join(p.text for p in parsed.pages)
        self.assertIn("Titolo iniziale documento", full_text)
        self.assertIn("Paragrafo annidato superficiale", full_text)
        self.assertIn("Paragrafo finale documento", full_text)
        self.assertLess(full_text.index("Titolo iniziale documento"), full_text.index("Paragrafo finale documento"))

    # ------------------------------------------------------------------
    # AUD-030: build_addon multi-provider scanner & http_client redact/CRLF
    # ------------------------------------------------------------------
    def test_aud030_build_scanner_multi_provider_all_text_and_http_redact_crlf(self):
        spec = importlib.util.spec_from_file_location("build_addon_aud030", str(ROOT / "scripts" / "build_addon.py"))
        assert spec and spec.loader
        build_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build_mod)

        secret_cases = [
            ("settings.conf", "api_key=AIzaSyTestConfKey1234567890abcd\n"),
            ("NOTES", "key is AIzaSyTestExtless1234567890abcd\n"),
            ("core/prefixed.py", 'X = "_AIzaSyPrefixedKey1234567890abcd"\n'),
            ("core/dash.py", 'X = "AIzaSyTrailingDash1234567890-"\n'),
            ("core/cert.txt", "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBg==\n"),
            ("core/gh.py", 'T = "ghp_1234567890abcdefghij1234567890abcd"\n'),
            ("core/aws.py", 'A = "AKIAIOSFODNN7EXAMPLE"\n'),
            ("core/openai.py", 'O = "sk-proj-1234567890abcdefghij1234567890"\n'),
            ("core/jwt.txt", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890\n"),
        ]

        for rel_name, content in secret_cases:
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td)
                addon = tp / "clinsym_for_anki"
                (addon / "core").mkdir(parents=True)
                (addon / "__init__.py").write_text("# clean\n", encoding="utf-8")
                (addon / "config.json").write_text('{"gemini_api_key": ""}', encoding="utf-8")
                target = addon / rel_name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                out_zip = tp / "out.ankiaddon"
                with patch.multiple(build_mod, ROOT=tp, ADDON_DIR=addon, OUTPUT_FILE=out_zip):
                    with self.assertRaises(RuntimeError, msg=f"AUD-030: scanner missed secret in {rel_name}"):
                        build_mod.build_package()

        # http_client.redact_secrets boundaries & repr-escaped secrets
        r1 = redact_secrets("prefix _AIzaSy1234567890abcdefghij suffix")
        self.assertNotIn("AIzaSy1234567890abcdefghij", r1)
        r2 = redact_secrets("key AIzaSy1234567890abcdefghij- end")
        self.assertNotIn("AIzaSy1234567890abcdefghij", r2)

        crlf_secret = "Secret\r\nKey12345"
        r3 = redact_secrets(f"Invalid header value: {repr(crlf_secret)}", secrets=(crlf_secret,))
        self.assertNotIn("Secret", r3)
        self.assertNotIn("Key12345", r3)

        # HttpSession.request rejects CR/LF/NUL in header names or values without leaking the secret
        sess = HttpSession()
        for bad_hdrs in (
            {"x-goog-api-key": "SecKey999\r\nX-Injected: evil"},
            {"x-goog-api-key": "SecKey999\nEvil"},
            {"x-goog-api-key": "SecKey999\x00Evil"},
            {"Bad\r\nHeader": "value"},
        ):
            with self.assertRaises(ValueError) as cm:
                sess.get("https://generativelanguage.googleapis.com/v1beta/models", headers=bad_hdrs, require_https=True)
            self.assertNotIn("SecKey999", str(cm.exception))

    # ------------------------------------------------------------------
    # RUN-002: FTS5 mid-query corruption self-healing must re-index all docs
    # ------------------------------------------------------------------
    def test_run002_fts5_mid_query_corruption_reset_reindexes_all_docs(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            llm = LLMClient(gemini_api_key="")
            rag = LocalRAGEngine(llm, cache_dir=tp / "rag_cache")

            m1 = rag.index_file(
                "cardio.md",
                b"# Scompenso Cardiaco\n\nIl dosaggio di NT-proBNP e fondamentale nello scompenso cardiaco acuto.\n",
                embed_model="bm25_only",
            )
            m2 = rag.index_file(
                "chirurgia.md",
                b"# Appendicite Acuta\n\nIl segno di Blumberg indica irritazione peritoneale in fossa iliaca destra.\n",
                embed_model="bm25_only",
            )
            doc1, doc2 = m1["doc_hash"], m2["doc_hash"]

            # doc1 is marked synced, doc2 is not; corrupt SQLite file mid-flight
            rag._fts_synced_docs = {doc1}
            for suf in ("-wal", "-shm"):
                Path(str(rag._fts_db_path) + suf).unlink(missing_ok=True)
            rag._fts_db_path.write_bytes(b"CORRUPT_SQLITE_HEADER_DATA!" * 256)

            hits = rag.retrieve_matching_chunks(
                [doc1, doc2],
                "NT-proBNP scompenso cardiaco",
                embed_model="bm25_only",
            )
            self.assertTrue(hits, "RUN-002: mid-query FTS5 reset dropped doc1 hits!")
            self.assertTrue(any(h.doc_hash == doc1 for h in hits))

    # ------------------------------------------------------------------
    # RUN-003: save_settings & update_settings preserve "auto" on disk
    # ------------------------------------------------------------------
    def test_run003_save_and_update_settings_preserve_auto_language_and_guideline(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            with _patch_storage_dirs(tp):
                saved = storage.save_settings({"ui_language": "auto", "guideline_profile": "auto"})
                # Runtime dict remains resolved
                self.assertEqual(saved["ui_language"], "en")
                self.assertEqual(saved["guideline_profile"], "intl_who")

                # Disk file MUST preserve "auto"
                on_disk = json.loads(storage.SETTINGS_FILE.read_text(encoding="utf-8"))
                self.assertEqual(on_disk["ui_language"], "auto")
                self.assertEqual(on_disk["guideline_profile"], "auto")

                # Switching Anki locale dynamically updates load_settings()
                fake_anki = types.ModuleType("anki")
                fake_anki_lang = types.ModuleType("anki.lang")
                fake_anki_lang.current_lang = "it_IT"
                fake_anki.lang = fake_anki_lang
                with patch.dict(sys.modules, {"anki": fake_anki, "anki.lang": fake_anki_lang}):
                    loaded_it = storage.load_settings()
                    self.assertEqual(loaded_it["ui_language"], "it")
                    self.assertEqual(loaded_it["guideline_profile"], "it_eu")

                # Updating unrelated settings via update_settings() MUST keep "auto" on disk
                self.assertTrue(hasattr(storage, "update_settings"), "RUN-003: update_settings missing")
                updated = storage.update_settings({"default_source_mode": "cards_only", "active_doc_hashes": []})
                self.assertEqual(updated["default_source_mode"], "cards_only")
                on_disk2 = json.loads(storage.SETTINGS_FILE.read_text(encoding="utf-8"))
                self.assertEqual(on_disk2["ui_language"], "auto")
                self.assertEqual(on_disk2["guideline_profile"], "auto")
                self.assertEqual(on_disk2["default_source_mode"], "cards_only")

    # ------------------------------------------------------------------
    # RUN-004: non-dict JSON root raises RuntimeError / returns offline dict
    # ------------------------------------------------------------------
    def test_run004_llm_client_non_dict_json_root_raises_runtime_error(self):
        secret_key = "AIzaSyRun004TestSecretKey12345678"
        llm = LLMClient(gemini_api_key=secret_key)
        list_resp = HttpResponse(200, b'["not","a","dict"]')

        with patch.object(llm._session, "post", return_value=list_resp):
            with self.assertRaises(RuntimeError) as cm_chat:
                llm.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hi"}])
            self.assertNotIn(secret_key, str(cm_chat.exception))

            with self.assertRaises(RuntimeError) as cm_emb:
                llm.embed_texts(["hello"])
            self.assertNotIn(secret_key, str(cm_emb.exception))

        with patch.object(llm._session, "get", return_value=list_resp):
            st = llm.check_gemini_status(force_refresh=True)
            self.assertFalse(st["online"])
            self.assertTrue(st["error"])
            self.assertNotIn(secret_key, str(st["error"]))

    # ------------------------------------------------------------------
    # RUN-005: null paziente fields normalized & "opzione" key accepted
    # ------------------------------------------------------------------
    def test_run005_ssm_generator_null_paziente_fields_and_opzione_key_accepted(self):
        card = ExtractedCard(
            cid=101,
            nid=201,
            deck_name="Cardiologia",
            model_name="Basic",
            tags=["cardiologia", "scompenso"],
            front_text="Quale diuretico riduce rapidamente la congestione polmonare nello scompenso cardiaco acuto?",
            back_text="Furosemide endovenosa (diuretico dell'ansa).",
            cloze_targets=["Furosemide"],
            full_text="Scompenso cardiaco acuto: Furosemide endovenosa riduce rapidamente la congestione polmonare.",
            topic_hint="Scompenso cardiaco acuto",
        )
        llm = LLMClient(gemini_api_key="AIzaSyRun005DummyKey1234567890ab")
        fake_raw = {
            "titolo_catalogo": "Dispnea acuta in paziente cardiopatico",
            "specialita": "Cardiologia",
            "question_category": "therapy",
            "paziente": {
                "iniziali": None,
                "eta": 62,
                "sesso": None,
                "codice_triage": None,
                "reparto": "Pronto Soccorso",
                "motivo_ingresso": "Dispnea ingravescente e ortopnea",
                "aspetto_generale": "Tachipnoico",
                "postura_decubito": "Semiseduto",
                "stato_coscienza": "Vigile e orientato",
                "colorito_cute": "Pallido",
            },
            "parametri_vitali": {
                "pa_sistolica": 150,
                "pa_diastolica": 90,
                "fc": 108,
                "fr": 26,
                "spo2": 90,
                "tc": 36.8,
                "gcs": 15,
            },
            "presentazione_e_anamnesi": (
                "Uomo di 62 anni giunge in Pronto Soccorso per dispnea ingravescente, "
                "ortopnea ed edemi declivi bilaterali insorti da 48 ore."
            ),
            "esame_obiettivo": "Rantoli crepitanti bibasali, turgore giugulare, edemi malleolari bilaterali.",
            "esami_effettuati": [],
            "domanda": "Qual e il trattamento di prima linea piu appropriato in acuto?",
            "opzioni": [
                {"opzione": "Furosemide endovenosa", "corretta": True, "spiegazione": "Riduce rapidamente il sovraccarico volemico."},
                {"opzione": "Propranololo ad alte dosi", "corretta": False, "spiegazione": "Controindicato in fase di congestione acuta."},
                {"opzione": "Amoxicillina orale", "corretta": False, "spiegazione": "Nessun segno di polmonite batterica."},
                {"opzione": "Atropina endovenosa", "corretta": False, "spiegazione": "Il paziente e tachicardico."},
                {"opzione": "Salbutamolo nebulizzato", "corretta": False, "spiegazione": "Non tratta l'edema polmonare cardiogeno."},
            ],
            "sintesi_diagnostico_terapeutica": "Diuretici dell'ansa EV e ossigenoterapia mirata.",
            "perla_clinica": "La congestione acuta risponde rapidamente alla furosemide EV.",
            "collegamento_flashcard": "Richiama la terapia di prima linea dello scompenso acuto.",
        }

        with patch.object(llm, "chat_json", return_value=fake_raw):
            q = ssm_generator.generate_ssm_question_from_cards(
                llm=llm,
                model="gemini::gemini-2.5-flash",
                cards=[card],
                settings={"ui_language": "it", "guideline_profile": "it_eu"},
                source_mode="cards_only",
                question_type="therapy",
                question_language="it",
                use_open_media=False,
            )

        self.assertIsInstance(q["paziente"]["iniziali"], str)
        self.assertTrue(q["paziente"]["iniziali"].strip())
        self.assertIsInstance(q["paziente"]["sesso"], str)
        self.assertTrue(q["paziente"]["sesso"].strip())
        self.assertIsInstance(q["paziente"]["codice_triage"], str)
        self.assertTrue(q["paziente"]["codice_triage"].strip())
        self.assertEqual(len(q["opzioni"]), 5)


if __name__ == "__main__":
    unittest.main()
