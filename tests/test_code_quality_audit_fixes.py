"""Regression tests covering all concrete bugs and refactorings from the code quality audit."""

from __future__ import annotations

import importlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
import zlib

from _helpers import (
    make_aqt_stubs_with_real_pyqt6,
    patch_storage_dirs,
    requires_pyqt6,
)

from clinsym_for_anki.core import (
    clinical_guidelines,
    exam_reports,
    http_client,
    llm_client,
    logging_utils,
    open_access_media,
    rag_engine,
    session_manager,
    ssm_generator,
    storage,
)


class _DummyRawStream:
    """Minimal requests resp.raw mock emitting compressed bytes in fixed chunks."""

    def __init__(self, payload: bytes, chunk_size: int = 65536) -> None:
        self._buf = payload
        self._pos = 0
        self._chunk_size = chunk_size

    def read(self, amt: int = 65536, decode_content: bool = False) -> bytes:
        if self._pos >= len(self._buf):
            return b""
        n = min(amt, self._chunk_size)
        out = self._buf[self._pos : self._pos + n]
        self._pos += n
        return out


class _DummyRequestsResponse:
    def __init__(self, status_code: int, headers: dict[str, str], raw_bytes: bytes, url: str = "https://example.com", chunk_size: int = 65536) -> None:
        self.status_code = status_code
        self.headers = headers
        self.url = url
        self.raw = _DummyRawStream(raw_bytes, chunk_size=chunk_size)

    def __enter__(self) -> "_DummyRequestsResponse":
        return self

    def __exit__(self, *_args) -> bool:
        return False

    def iter_content(self, chunk_size: int = 65536):
        yield b""


class TestLabParsingAndVBGFlags(unittest.TestCase):
    def test_bug1_eu_comma_decimals_and_thousands_disambiguation(self) -> None:
        self.assertAlmostEqual(ssm_generator._parse_lab_number("0,005") or -1.0, 0.005, places=6)
        self.assertAlmostEqual(ssm_generator._parse_lab_number("7,380") or -1.0, 7.380, places=6)
        self.assertAlmostEqual(ssm_generator._parse_lab_number("1,015") or -1.0, 1.015, places=6)
        self.assertAlmostEqual(ssm_generator._parse_lab_number("18,500") or -1.0, 18500.0, places=2)
        self.assertAlmostEqual(ssm_generator._parse_lab_number("1,250,000") or -1.0, 1250000.0, places=2)
        self.assertAlmostEqual(ssm_generator._parse_lab_number("1.250.000") or -1.0, 1250000.0, places=2)

        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "Troponina I", "valore": "0,005", "range_rif": "< 0,04", "flag": "N"}
            )["flag"],
            "N",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "pH", "valore": "7,380", "range_rif": "7,35-7,45", "flag": "N"}
            )["flag"],
            "N",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "Peso spec.", "valore": "1,015", "range_rif": "1,005-1,030", "flag": "N"}
            )["flag"],
            "N",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "WBC", "valore": "3,200", "range_rif": "4,000-11,000", "flag": "N"}
            )["flag"],
            "L",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "WBC", "valore": "18,500", "range_rif": "4,000-11,000", "flag": "N"}
            )["flag"],
            "H",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "D-dimero", "valore": "1,250", "range_rif": "< 500", "flag": "N"}
            )["flag"],
            "H",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "WBC", "valore": "3.200", "range_rif": "4.000-11.000", "flag": "N"}
            )["flag"],
            "L",
        )

    def test_bug5_vbg_synthesized_flags_and_slash_signed_range(self) -> None:
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "Base Excess", "valore": "-8.5", "range_rif": "-2 / +2", "flag": "N"}
            )["flag"],
            "L",
        )
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "Base Excess", "valore": "+4.2", "range_rif": "-2 / +2", "flag": "N"}
            )["flag"],
            "H",
        )
        # Blood pressure / ratios must remain untouched
        self.assertEqual(
            ssm_generator._reconcile_lab_row_flag(
                {"parametro": "PA", "valore": "120/80", "range_rif": "110/70", "flag": "N"}
            )["flag"],
            "N",
        )

        reports = [
            {
                "titolo_esame": "Emogasanalisi Venosa (VBG)",
                "categoria": "Emogasanalisi",
                "valori_tabella": [],
                "dati_grafico": {
                    "ega_ph": 7.12,
                    "ega_paco2": 58,
                    "ega_hco3": 18,
                    "ega_be": -8.5,
                    "ega_lattati": 6.5,
                },
            }
        ]
        normalized, _ = exam_reports.normalize_and_split_exam_reports(reports, lang="it")
        by_name = {r["parametro"]: r["flag"] for r in normalized[0]["valori_tabella"]}
        self.assertEqual(by_name["pH"], "L")
        self.assertEqual(by_name["PvCO₂"], "H")
        self.assertEqual(by_name["HCO₃⁻"], "L")
        self.assertEqual(by_name["Base Excess"], "L")
        self.assertEqual(by_name["Lattati"], "H")


class TestStorageAndGuidelines(unittest.TestCase):
    def test_bug2_history_oserror_does_not_overwrite_or_prune(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            sid = "sess_lock_test"
            storage.save_session_snapshot(sid, {"title": "Saved Case", "slots": []})
            snap_file = storage.SESSIONS_DIR / f"{sid}.json"
            self.assertTrue(snap_file.is_file())
            self.assertTrue(storage.HISTORY_FILE.is_file())

            orig_read_text = Path.read_text

            def _lock_history(self_path: Path, *args, **kwargs):
                if self_path == storage.HISTORY_FILE:
                    raise PermissionError("Simulated AV lock on session_history.json")
                return orig_read_text(self_path, *args, **kwargs)

            with patch.object(Path, "read_text", autospec=True, side_effect=_lock_history):
                with self.assertRaises(PermissionError):
                    storage.load_session_history()
            # Snapshot and history file remain intact
            self.assertTrue(snap_file.is_file())
            self.assertTrue(storage.HISTORY_FILE.is_file())
            self.assertEqual(len(storage.load_session_history()), 1)

            # During rebuild with transient OSError on a snapshot, do NOT overwrite index or prune locked file
            storage.HISTORY_FILE.unlink()
            orig_read_text2 = Path.read_text

            def _lock_snap(self_path: Path, *args, **kwargs):
                if self_path == snap_file:
                    raise PermissionError("Simulated lock on snapshot")
                return orig_read_text2(self_path, *args, **kwargs)

            with patch.object(Path, "read_text", autospec=True, side_effect=_lock_snap):
                rebuilt = storage._rebuild_history_from_disk(prune_orphans=False)
            self.assertEqual(rebuilt, [])
            self.assertTrue(snap_file.is_file())
            self.assertFalse(storage.HISTORY_FILE.exists())

            # Rebuild with prune_orphans=False preserves extra JSON files even when healthy
            sid2 = "sess_second"
            snap2 = storage.SESSIONS_DIR / f"{sid2}.json"
            snap2.write_text(json.dumps({"title": "Second", "slots": []}), encoding="utf-8")
            with patch.object(storage, "MAX_STORED_SESSIONS", 1):
                kept = storage._rebuild_history_from_disk(prune_orphans=False)
            self.assertEqual(len(kept), 1)
            self.assertTrue(snap_file.is_file())
            self.assertTrue(snap2.is_file())

    def test_bug8_guideline_profile_defaults_consistent(self) -> None:
        self.assertEqual(
            storage.resolve_guideline_profile("auto"),
            clinical_guidelines.resolve_guideline_profile("auto"),
        )
        self.assertEqual(clinical_guidelines.resolve_guideline_profile("auto"), "intl_who")
        self.assertEqual(clinical_guidelines.resolve_guideline_profile("auto", "it"), "it_eu")
        self.assertEqual(storage.resolve_guideline_profile("auto", "it"), "it_eu")

    def test_bug9_load_settings_with_raw_single_disk_pass(self) -> None:
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            storage.save_settings({"ui_language": "it", "guideline_profile": "auto"})
            with patch.object(storage, "_load_merged_settings_unlocked", wraps=storage._load_merged_settings_unlocked) as spy:
                resolved, raw = storage.load_settings_with_raw()
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(raw["guideline_profile"], "auto")
            self.assertEqual(resolved["guideline_profile"], "it_eu")


class TestHttpDeflateAndUrlSafety(unittest.TestCase):
    def test_bug4_requests_raw_deflate_zlib_deflate_and_max_bytes(self) -> None:
        payload = b'{"ok": true, "clinical": "troponin"}' * 60
        # Raw RFC 1951 deflate (wbits=-15)
        comp_raw = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        raw_deflate = comp_raw.compress(payload) + comp_raw.flush()
        # Standard zlib deflate (wbits=+15)
        zlib_deflate = zlib.compress(payload)

        sess = http_client.HttpSession()
        fake_req_sess = MagicMock()
        with patch.object(sess, "_get_thread_session", return_value=fake_req_sess):
            # Test tiny chunk size to exercise raw_prefix fallback
            fake_req_sess.request.return_value = _DummyRequestsResponse(
                200, {"Content-Encoding": "deflate"}, raw_deflate, chunk_size=3
            )
            resp_raw = sess.get("https://example.com/raw", max_bytes=4096)
            self.assertEqual(resp_raw.content, payload)

            fake_req_sess.request.return_value = _DummyRequestsResponse(
                200, {"Content-Encoding": "deflate"}, zlib_deflate, chunk_size=16
            )
            resp_zlib = sess.get("https://example.com/zlib", max_bytes=4096)
            self.assertEqual(resp_zlib.content, payload)

            fake_req_sess.request.return_value = _DummyRequestsResponse(
                200, {"Content-Encoding": "deflate"}, raw_deflate, chunk_size=64
            )
            with self.assertRaises(http_client.HttpError):
                sess.get("https://example.com/too-big", max_bytes=1024)

    def test_bug4_urllib_httperror_xgzip_and_raw_deflate(self) -> None:
        err_body = b'{"error": "bad request"}'
        comp_raw = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        raw_deflate = comp_raw.compress(err_body) + comp_raw.flush()
        import gzip

        gz_body = gzip.compress(err_body)

        sess = http_client.HttpSession()
        with patch.object(sess, "_get_thread_session", return_value=None):
            for enc, body in (("x-gzip", gz_body), ("deflate", raw_deflate)):
                http_err = HTTPError(
                    "https://example.com/api",
                    400,
                    "Bad Request",
                    {"Content-Encoding": enc},
                    io.BytesIO(body),
                )
                fake_opener = MagicMock()
                fake_opener.open.side_effect = http_err
                with patch.object(http_client, "build_opener", return_value=fake_opener):
                    resp = sess.get("https://example.com/api")
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.content, err_body)

    def test_bug10_url_validator_reused_across_modules(self) -> None:
        self.assertFalse(http_client.is_safe_external_url("https://localhost/test"))
        self.assertFalse(http_client.is_safe_external_url("https://127.0.0.1/test"))
        self.assertFalse(http_client.is_safe_external_url("https://evil.local/test"))
        self.assertTrue(http_client.is_safe_external_url("https://www.msdmanuals.com/professional"))

        # session_manager filters unsafe https URLs on load
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            sid = "sess_url_check"
            storage.save_session_snapshot(
                sid,
                {
                    "session_id": sid,
                    "title": "URL test",
                    "items": [
                        {
                            "index": 0,
                            "status": "ready",
                            "question": {"id": "q1", "opzioni": [{"lettera": "A", "testo": "Opt A", "corretta": True}]},
                            "tutor_chat": [
                                {
                                    "q": "Q",
                                    "a": "A",
                                    "verified_urls": [
                                        "https://127.0.0.1/secret",
                                        "https://localhost/internal",
                                        "https://www.ncbi.nlm.nih.gov/pmc/",
                                    ],
                                }
                            ],
                        }
                    ],
                },
            )
            loaded = session_manager.QBankSession.load(sid)
            assert loaded is not None
            self.assertEqual(
                loaded.slots[0].tutor_chat[0]["verified_urls"],
                ["https://www.ncbi.nlm.nih.gov/pmc/"],
            )


class TestMediaLoggingLlmAndRag(unittest.TestCase):
    def test_bug6_vision_worker_propagates_transient_error(self) -> None:
        prov = open_access_media.OpenAccessMediaProvider()
        fake_llm = MagicMock()
        fake_llm.has_gemini_key = True
        fake_llm.chat_vision_json = MagicMock()

        scored = [
            (90.0, {"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a0/x1.jpg", "title": "x1"}),
            (80.0, {"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a0/x2.jpg", "title": "x2"}),
        ]
        prov._reset_transient_error()
        with patch.object(prov._session, "get", side_effect=http_client.HttpConnectionError("timeout")):
            used, picked, rejected = prov._vision_rerank_candidates(
                llm_client=fake_llm,
                llm_model="gemini::gemini-2.5-flash-lite",
                scored=scored,
                modality="xray",
                exam_title="Chest X-ray",
                pathology_hint="pneumonia",
                wants_multi=False,
                desired_views=("frontal",),
            )
        self.assertFalse(used)
        self.assertEqual(picked, [])
        self.assertEqual(rejected, set())
        self.assertTrue(prov._had_transient_error())

    def test_bug7_log_file_created_with_0600_on_posix(self) -> None:
        if os.name != "posix":
            self.skipTest("POSIX permissions test")
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "clinsym.log"
            handler = logging_utils._PrivateRotatingFileHandler(
                str(log_path), maxBytes=64 * 1024, backupCount=2, encoding="utf-8", delay=True
            )
            try:
                stream = handler._open()
                stream.write("secure log line\n")
                stream.close()
                self.assertEqual(stat.S_IMODE(log_path.stat().st_mode), 0o600)
            finally:
                handler.close()

    def test_bug10_extract_json_safely_and_non_finite_embeddings(self) -> None:
        # Backslash outside string + invalid outer brace wrapping valid inner JSON
        obj = llm_client.extract_json_safely(r'Note: \ {not json {"diagnosis": "PE", "score": 1}}')
        self.assertEqual(obj["diagnosis"], "PE")

        obj2 = llm_client.extract_json_safely(r'Prefix \ {"ok": true}')
        self.assertTrue(obj2["ok"])

        with self.assertRaises(ValueError):
            llm_client._l2_normalize_vectors([[0.1, float("nan"), 0.2]])
        with self.assertRaises(ValueError):
            llm_client._l2_normalize_vectors([[0.1, float("inf"), 0.2]])

        client = llm_client.LLMClient(gemini_api_key="AIzaTestKey1234567890123456")
        fake_resp = MagicMock(status_code=200)
        fake_resp.json.return_value = {"embeddings": [{"values": [0.1] * 767 + [float("nan")]}]}
        try:
            with patch.object(client._session, "post", return_value=fake_resp):
                with self.assertRaises(RuntimeError):
                    client.embed_texts(["hello"], model="gemini::gemini-embedding-001")
        finally:
            client.close()

    def test_rag_localized_defaults_and_english_errors(self) -> None:
        from clinsym_for_anki.core.document_parser import ParsedDocument, ParsedPage

        doc = ParsedDocument(
            filename="guide.txt",
            file_hash="a" * 32,
            total_pages=1,
            pages=[
                ParsedPage(
                    page_num=1,
                    text=(
                        "Heart failure guideline content recommends evidence-based therapy "
                        "with ACE inhibitors, beta blockers, mineralocorticoid receptor antagonists, "
                        "and SGLT2 inhibitors for patients with reduced ejection fraction."
                    ),
                    headings=[],
                )
            ],
            chapters=[],
        )
        chunks_en = rag_engine.chunk_parsed_document(doc, lang="en")
        self.assertEqual(chunks_en[0].chapter_hint, "General Section")
        chunks_it = rag_engine.chunk_parsed_document(doc, lang="it")
        self.assertEqual(chunks_it[0].chapter_hint, "Sezione Generale")

        with self.assertRaises(ValueError) as ctx:
            rag_engine.LocalRAGEngine._validate_doc_hash("../escape")
        self.assertIn("Invalid document hash", str(ctx.exception))


class TestDialogOSErrorAndWorkerLifecycle(unittest.TestCase):
    @requires_pyqt6
    def test_bug3_and_bug10_dialogs_handle_oserror_and_worker_start_error(self) -> None:
        mods, _fake_aqt, _fake_utils, _app = make_aqt_stubs_with_real_pyqt6()
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)), patch.dict(sys.modules, mods):
            workers_mod = importlib.import_module("clinsym_for_anki.ui.workers")
            importlib.reload(workers_mod)
            hd_mod = importlib.import_module("clinsym_for_anki.ui.history_dialog")
            importlib.reload(hd_mod)
            sd_mod = importlib.import_module("clinsym_for_anki.ui.settings_dialog")
            importlib.reload(sd_mod)
            src_mod = importlib.import_module("clinsym_for_anki.ui.sources_dialog")
            importlib.reload(src_mod)
            from clinsym_for_anki.ui import SERVICES
            # HistoryDialog._reload handles OSError
            hd = hd_mod.HistoryDialog.__new__(hd_mod.HistoryDialog)
            hd.lang = "en"
            hd.dark = False
            hd._sf = 1.0
            hd._ctrl_h = 34
            hd.list_w = MagicMock()
            hd.lbl_stats = MagicMock()
            with patch.object(hd_mod, "load_session_history", side_effect=PermissionError("locked")), patch.object(
                hd_mod, "showWarning"
            ) as mock_warn:
                hd._reload()
                mock_warn.assert_called_once()

            # HistoryDialog._delete_session handles OSError
            with patch.object(hd_mod, "askUser", return_value=True), patch.object(
                hd_mod, "delete_session_snapshot", side_effect=PermissionError("locked")
            ), patch.object(hd_mod, "showWarning") as mock_warn2, patch.object(hd, "_reload") as mock_reload:
                hd._delete_session("sess1", "Case 1")
                mock_warn2.assert_called_once()
                mock_reload.assert_not_called()

            # SourcesDialog._reload_list uses _safe_update_settings on OSError
            sd_src = src_mod.SourcesDialog.__new__(src_mod.SourcesDialog)
            sd_src.lang = "en"
            sd_src.dark = False
            sd_src._sf = 1.0
            sd_src._ctrl_h = 34
            sd_src._indexing = False
            sd_src.settings = {"active_doc_hashes": ["a" * 32]}
            sd_src.list_docs = MagicMock()
            sd_src.btn_all = MagicMock()
            sd_src.btn_none = MagicMock()
            fake_rag = MagicMock()
            fake_rag.list_cached_documents.return_value = []
            with patch.object(src_mod, "get_services", return_value=MagicMock(rag=fake_rag)), patch.object(
                src_mod, "update_settings", side_effect=PermissionError("locked")
            ), patch.object(src_mod, "showWarning") as mock_src_warn:
                sd_src._reload_list()
                mock_src_warn.assert_called_once()

            # SettingsDialog._clear_rag handles OSError on update_settings
            st_dlg = sd_mod.SettingsDialog.__new__(sd_mod.SettingsDialog)
            sd_mod.QDialog.__init__(st_dlg)
            st_dlg.lang = "en"
            st_dlg.dark = False
            st_dlg.settings = {"active_doc_hashes": []}
            st_dlg.raw_settings = {}
            st_dlg._verify_req_id = 1
            st_dlg._closing = False
            st_dlg.lbl_gm_status = MagicMock()
            st_dlg.inp_gemini_key = MagicMock()
            st_dlg.inp_gemini_key.text.return_value = ""
            st_dlg.cmb_model = MagicMock()
            st_dlg.cmb_think_lvl = MagicMock()
            st_dlg.lbl_embed_info = MagicMock()
            st_dlg.chk_think = MagicMock()
            fake_rag2 = MagicMock()
            with patch.object(sd_mod, "askUser", return_value=True), patch.object(
                sd_mod, "get_services", return_value=MagicMock(rag=fake_rag2)
            ), patch.object(sd_mod, "update_settings", side_effect=PermissionError("locked")), patch.object(
                sd_mod, "showWarning"
            ) as mock_warn_st:
                st_dlg._clear_rag()
                mock_warn_st.assert_called_once()

            # SettingsDialog._run_verify untracks worker on start() exception and _on_verify_done clears it
            st_dlg._verify_worker = None
            with patch.object(sd_mod._VerifyWorker, "start", side_effect=RuntimeError("thread fail")), patch.object(
                SERVICES, "untrack_background_thread"
            ) as mock_untrack:
                st_dlg._run_verify()
                mock_untrack.assert_called_once()
                self.assertIsNone(st_dlg._verify_worker)

            st_dlg._verify_worker = MagicMock()
            st_dlg._on_verify_done(st_dlg._verify_req_id, {"chat_models": [], "thinking_support": {}})
            self.assertIsNone(st_dlg._verify_worker)


if __name__ == "__main__":
    unittest.main()
