"""Tests for HttpSession security/streaming/redaction and LLMClient Gemini API behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import gc
import gzip
import io
import json
import threading
import time
import types
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request as UrlRequest
import zlib

from clinsym_for_anki.core import http_client, llm_client, storage
from clinsym_for_anki.core.clinical_guidelines import (
    GUIDELINE_PROFILES,
    build_guideline_policy_prompt_block,
    get_guideline_profile_label,
)
from clinsym_for_anki.core.http_client import (
    HttpConnectionError,
    HttpError,
    HttpResponse,
    HttpSession,
    _bounded_decompress,
    redact_secrets,
    validate_http_url,
)
from clinsym_for_anki.core.llm_client import (
    LLMClient,
    LLMRequestCancelledError,
    extract_json_safely,
    format_model_display_name,
    validate_gemini_model_id,
)
from clinsym_for_anki.core.ssm_generator import analyze_and_search_clinical_context
from tests._helpers import make_sample_card


class TestHttpSessionAndSecurity(unittest.TestCase):
    """HTTP transport, URL validation, redirect secret stripping, gzip bombs, and thread safety."""

    def test_validate_url_and_secret_redaction_with_crlf_headers(self):
        with self.assertRaises(ValueError):
            validate_http_url("file:///etc/passwd")

        redacted = redact_secrets(
            "GET https://api.example?key=AIzaSySecretKey1234567890 failed",
            ("AIzaSySecretKey1234567890",),
        )
        self.assertNotIn("AIzaSySecretKey1234567890", redacted)
        self.assertIn("[REDACTED]", redacted)

        r1 = redact_secrets("prefix _AIzaSy1234567890abcdefghij suffix")
        self.assertNotIn("AIzaSy1234567890abcdefghij", r1)
        r2 = redact_secrets("key AIzaSy1234567890abcdefghij- end")
        self.assertNotIn("AIzaSy1234567890abcdefghij", r2)

        crlf_secret = "Secret\r\nKey12345"
        r3 = redact_secrets(f"Invalid header value: {repr(crlf_secret)}", secrets=(crlf_secret,))
        self.assertNotIn("Secret", r3)
        self.assertNotIn("Key12345", r3)

        sess = HttpSession()
        for bad_hdrs in (
            {"x-goog-api-key": "SecKey999\r\nX-Injected: evil"},
            {"x-goog-api-key": "SecKey999\nEvil"},
            {"x-goog-api-key": "SecKey999\x00Evil"},
            {"Bad\r\nHeader": "value"},
        ):
            with self.assertRaises(ValueError) as cm:
                sess.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    headers=bad_hdrs,
                    require_https=True,
                )
            self.assertNotIn("SecKey999", str(cm.exception))

    def test_close_from_another_thread_does_not_clobber_live_worker_and_fails_fast(self):
        sess = HttpSession()
        fake_worker_sess = MagicMock()
        ready_ev = threading.Event()
        release_ev = threading.Event()

        def _worker():
            sess._tls.session = fake_worker_sess
            import weakref as _wr

            with sess._headers_lock:
                sess._created_sessions.append((_wr.ref(threading.current_thread()), fake_worker_sess))
            ready_ev.set()
            release_ev.wait(timeout=3.0)

        t = threading.Thread(target=_worker)
        t.start()
        try:
            self.assertTrue(ready_ev.wait(timeout=2.0))
            sess.close()
            self.assertTrue(getattr(sess, "_closed", False))
            fake_worker_sess.close.assert_not_called()
            with self.assertRaises(HttpConnectionError):
                sess.get("https://generativelanguage.googleapis.com/v1beta/models", require_https=True)
        finally:
            release_ev.set()
            t.join(timeout=2.0)

    def test_bounded_decompress_supports_xgzip_zlib_and_raw_deflate(self):
        payload = b"hello ClinSym compressed"
        self.assertEqual(_bounded_decompress(gzip.compress(payload), 1024, "x-gzip"), payload)
        self.assertEqual(_bounded_decompress(zlib.compress(payload), 1024, "deflate"), payload)
        co = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        raw_def = co.compress(payload) + co.flush()
        self.assertEqual(_bounded_decompress(raw_def, 1024, "deflate"), payload)

    def test_urllib_fallback_gzip_and_redirect_secret_stripping(self):
        sess = HttpSession(default_headers={"X-Default": "1"})

        class _FakeUrllibResp:
            def __init__(self, body: bytes, status: int = 200, headers=None, url: str = "https://api.example.com/ok"):
                self._bio = io.BytesIO(body)
                self.status = status
                self.headers = headers or {}
                self._url = url

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def geturl(self) -> str:
                return self._url

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch.object(http_client, "_requests", None):
            gz_ok = gzip.compress(b'{"ok": true}')
            seen_reqs = []

            class _OpenerOk:
                def open(self, req, timeout=15.0):
                    seen_reqs.append(req)
                    return _FakeUrllibResp(gz_ok, 200, {"Content-Encoding": "gzip"}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerOk()):
                r = sess.get(
                    "https://api.example.com/v1/items",
                    params={"q": "ecg"},
                    require_https=True,
                    allowed_hosts=("api.example.com",),
                )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"ok": True})
            self.assertIn("q=ecg", seen_reqs[0].full_url)

            # Cross-origin redirect strips secrets; same-origin preserves them
            captured_handlers = []

            def _capture_opener(*handlers):
                captured_handlers.extend(handlers)
                return _OpenerOk()

            with patch.object(http_client, "build_opener", side_effect=_capture_opener):
                sess.get(
                    "https://a.example.com/start",
                    require_https=True,
                    allowed_hosts=("a.example.com", "b.example.com"),
                    allow_redirects=True,
                )
            redir_h = captured_handlers[0]
            orig_req = UrlRequest(
                "https://a.example.com/start",
                headers={
                    "x-goog-api-key": "SECRET1",
                    "Authorization": "Bearer SECRET2",
                    "Cookie": "sid=1",
                    "Accept": "application/json",
                },
            )
            cross_req = redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://b.example.com/next")
            all_cross_hdrs = {k.lower() for k in list(cross_req.headers.keys()) + list(cross_req.unredirected_hdrs.keys())}
            self.assertNotIn("x-goog-api-key", all_cross_hdrs)
            self.assertNotIn("authorization", all_cross_hdrs)
            self.assertNotIn("cookie", all_cross_hdrs)

            same_req = redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://a.example.com/other")
            all_same_hdrs = {k.lower() for k in list(same_req.headers.keys()) + list(same_req.unredirected_hdrs.keys())}
            self.assertIn("x-goog-api-key", all_same_hdrs)

            with self.assertRaises(ValueError):
                redir_h.redirect_request(orig_req, None, 302, "Found", {}, "https://evil.other.com/steal")
            with self.assertRaises(ValueError):
                redir_h.redirect_request(orig_req, None, 302, "Found", {}, "http://a.example.com/downgrade")

    def test_urllib_fallback_max_bytes_and_gzip_bomb_guards(self):
        sess = HttpSession()

        class _FakeUrllibResp:
            def __init__(self, body: bytes, status: int = 200, headers=None, url: str = "https://api.example.com/ok"):
                self._bio = io.BytesIO(body)
                self.status = status
                self.headers = headers or {}
                self._url = url

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def geturl(self) -> str:
                return self._url

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch.object(http_client, "_requests", None):
            class _OpenerBig:
                def open(self, req, timeout=15.0):
                    return _FakeUrllibResp(b"A" * 5000, 200, {}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerBig()):
                with self.assertRaises(HttpError):
                    sess.get("https://api.example.com/big", max_bytes=2048, require_https=True)

            gz_bomb = gzip.compress(b"B" * 200_000)

            class _OpenerBomb:
                def open(self, req, timeout=15.0):
                    return _FakeUrllibResp(gz_bomb, 200, {"Content-Encoding": "gzip"}, req.full_url)

            with patch.object(http_client, "build_opener", return_value=_OpenerBomb()):
                with self.assertRaises(HttpError):
                    sess.get("https://api.example.com/bomb", max_bytes=4096, require_https=True)

            class _OpenerErr500:
                def open(self, req, timeout=15.0):
                    raise HTTPError(req.full_url, 500, "Err", {"Content-Encoding": "gzip"}, io.BytesIO(gz_bomb))

            with patch.object(http_client, "build_opener", return_value=_OpenerErr500()):
                r_err = sess.get("https://api.example.com/err500", max_bytes=4096, require_https=True)
            self.assertEqual(r_err.status_code, 500)

    def test_urllib_httperror_always_closed_in_finally(self):
        close_calls = {"n": 0}

        class _TrackedHTTPError(HTTPError):
            def read(self, amt=None):
                return b'{"error":"bad request"}'

            def close(self):
                close_calls["n"] += 1

        fake_opener = MagicMock()
        fake_opener.open.side_effect = _TrackedHTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models",
            400,
            "Bad Request",
            hdrs={"Content-Type": "application/json"},
            fp=None,
        )
        sess = HttpSession()
        with patch.object(http_client, "_requests", None), patch.object(
            http_client, "build_opener", return_value=fake_opener
        ):
            resp = sess.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                require_https=True,
                allowed_hosts=("generativelanguage.googleapis.com",),
            )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(close_calls["n"], 1)

    def test_requests_branch_redirect_secret_stripping_and_hop_limit(self):
        req_sess_calls: list[dict] = []

        class _FakeReqResp:
            def __init__(self, status_code: int, headers: dict[str, str], body: bytes = b"ok", url: str = ""):
                self.status_code = status_code
                self.headers = headers
                self._body = body
                self.url = url

            def iter_content(self, chunk_size: int = 65536):
                yield self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeReqSession:
            def __init__(self, responses):
                self._responses = list(responses)

            def request(self, **kw):
                req_sess_calls.append(kw)
                return self._responses.pop(0)

            def close(self):
                pass

        fake_requests_mod = types.SimpleNamespace(
            Session=MagicMock,
            exceptions=types.SimpleNamespace(ConnectionError=ConnectionError, Timeout=TimeoutError),
        )
        with patch.object(http_client, "_requests", fake_requests_mod):
            s_req = HttpSession()
            fake_rs = _FakeReqSession(
                [
                    _FakeReqResp(302, {"Location": "https://b.example.com/final"}, url="https://a.example.com/start"),
                    _FakeReqResp(200, {}, b"done", url="https://b.example.com/final"),
                ]
            )
            with patch.object(s_req, "_get_thread_session", return_value=fake_rs):
                res_r = s_req.get(
                    "https://a.example.com/start",
                    headers={"x-goog-api-key": "SEC1", "Authorization": "Bearer SEC2", "Cookie": "c=1"},
                    require_https=True,
                    allowed_hosts=("a.example.com", "b.example.com"),
                )
            self.assertEqual(res_r.text, "done")
            hop2_hdrs = {k.lower() for k in req_sess_calls[1]["headers"]}
            self.assertNotIn("x-goog-api-key", hop2_hdrs)
            self.assertNotIn("authorization", hop2_hdrs)
            self.assertNotIn("cookie", hop2_hdrs)

            loop_resps = [_FakeReqResp(302, {"Location": "https://a.example.com/loop"}) for _ in range(7)]
            with patch.object(s_req, "_get_thread_session", return_value=_FakeReqSession(loop_resps)):
                with self.assertRaises(HttpError):
                    s_req.get("https://a.example.com/loop", require_https=True, allowed_hosts=("a.example.com",))

    def test_requests_branch_bounded_gzip_and_thread_finalizer_cleanup(self):
        bomb_gz = gzip.compress(b"A" * 200_000)
        small_plain = b'{"ok":true}'
        small_gz = gzip.compress(small_plain)

        class _FakeRawStream:
            def __init__(self, payload: bytes):
                self._buf = io.BytesIO(payload)
                self.decode_content_flags: list[bool] = []

            def read(self, amt: int = 65536, decode_content: bool = True) -> bytes:
                self.decode_content_flags.append(decode_content)
                return self._buf.read(amt)

        class _FakeGzResp:
            def __init__(self, gz_payload: bytes):
                self.status_code = 200
                self.headers = {"Content-Encoding": "gzip", "Content-Type": "application/json"}
                self.url = "https://generativelanguage.googleapis.com/v1beta/models"
                self.raw = _FakeRawStream(gz_payload)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_content(self, chunk_size=65536):
                raise AssertionError("iter_content must not bypass bounded gzip decompression")

        closed_sessions: list[int] = []

        class _TrackedSession:
            def __init__(self):
                self.closed = False
                self._next_payload = bomb_gz

            def request(self, **kwargs):
                return _FakeGzResp(self._next_payload)

            def close(self):
                if not self.closed:
                    self.closed = True
                    closed_sessions.append(1)

        fake_requests_mod2 = types.SimpleNamespace(
            Session=_TrackedSession,
            exceptions=types.SimpleNamespace(ConnectionError=ConnectionError, Timeout=TimeoutError),
        )
        with patch.object(http_client, "_requests", fake_requests_mod2):
            req_http = HttpSession()
            with self.assertRaises(HttpError):
                req_http.get(
                    "https://generativelanguage.googleapis.com/v1beta/models",
                    max_bytes=4096,
                    require_https=True,
                )
            req_http._tls.session._next_payload = small_gz
            ok_resp = req_http.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                max_bytes=4096,
                require_https=True,
            )
            self.assertEqual(ok_resp.content, small_plain)

            before_closed = len(closed_sessions)

            def _worker():
                req_http._get_thread_session()

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=2.0)
            del t
            gc.collect()
            self.assertGreaterEqual(len(closed_sessions), before_closed + 1)
            req_http.close()


class TestLLMClientGemini(unittest.TestCase):
    """Gemini API status, caching, model validation, grounding, embeddings, retries, and JSON parsing."""

    def test_format_model_display_name(self):
        self.assertEqual(format_model_display_name("gemini::gemini-2.5-flash"), "Gemini • gemini-2.5-flash")

    def test_status_uses_api_key_header_not_query_param(self):
        client = LLMClient(gemini_api_key="AIzaSySecretKey1234567890")
        captured: dict[str, object] = {}

        def _fake_get(url, params=None, headers=None, timeout=4.5, **kw):
            captured["params"] = params
            captured["headers"] = headers
            body = json.dumps(
                {"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]}
            ).encode("utf-8")
            return HttpResponse(200, body)

        with patch.object(client._session, "get", side_effect=_fake_get):
            st = client.check_gemini_status(force_refresh=True)
        self.assertTrue(st["online"])
        self.assertEqual((captured["headers"] or {}).get("x-goog-api-key"), "AIzaSySecretKey1234567890")
        self.assertNotIn("key", captured["params"] or {})

    def test_shared_status_caches_flash_lite_default_and_latest_thinking(self):
        key_a = "AIzaSyAud010SharedKeyA1234567890"
        key_b = "AIzaSyAud010UncachedKeyB98765432"
        c1 = LLMClient(gemini_api_key=key_a)
        c1.invalidate_status_caches()

        models_payload = {
            "models": [
                {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"], "thinking": True},
                {"name": "models/gemini-2.5-flash-lite", "supportedGenerationMethods": ["generateContent"], "thinking": True},
                {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"], "thinking": True},
            ]
        }
        with patch.object(c1._session, "get", return_value=HttpResponse(200, json.dumps(models_payload).encode("utf-8"))):
            st = c1.check_gemini_status(force_refresh=True)
        self.assertTrue(st["online"])

        c2 = LLMClient(gemini_api_key=key_a)
        self.assertEqual(c2.resolve_fast_vision_model("gemini::gemini-2.5-pro"), "gemini::gemini-2.5-flash-lite")
        self.assertTrue(c2.supports_thinking("gemini::gemini-flash-latest"))

        c3 = LLMClient(gemini_api_key=key_b)
        c3.invalidate_status_caches()
        self.assertEqual(c3.resolve_fast_vision_model("gemini::gemini-2.5-pro"), "gemini::gemini-2.5-flash-lite")
        self.assertTrue(c3.supports_thinking("gemini::gemini-flash-latest"))
        self.assertTrue(c3.supports_thinking("gemini::gemini-pro-latest"))
        self.assertFalse(c3.supports_thinking("gemini::gemini-2.0-flash"))
        self.assertFalse(c3.supports_thinking("gemini::gemini-2.0-flash-thinking-exp"))

        c1.invalidate_status_caches()
        with patch.object(
            c2._session, "get", return_value=HttpResponse(200, json.dumps(models_payload).encode("utf-8"))
        ) as m_get:
            c2.check_gemini_status(force_refresh=False)
            m_get.assert_called_once()

    def test_transient_status_error_does_not_poison_shared_cache(self):
        key = "AIzaSyFinding10TestKey123456789012"
        c1 = LLMClient(gemini_api_key=key)
        c1.invalidate_status_caches()
        with patch.object(c1._session, "get", side_effect=ConnectionError("transient blip")):
            st1 = c1.check_gemini_status(force_refresh=True)
        self.assertFalse(st1["online"])

        c2 = LLMClient(gemini_api_key=key)
        ok_payload = {
            "models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]
        }
        with patch.object(
            c2._session, "get", return_value=HttpResponse(200, json.dumps(ok_payload).encode("utf-8"))
        ) as m_get:
            st2 = c2.check_gemini_status(force_refresh=False)
        self.assertTrue(st2["online"])
        m_get.assert_called_once()

    def test_strict_gemini_model_id_validation(self):
        bad_models = [
            "gemini::gemini-2.5-flash/../../v1/other?foo=bar#baz",
            "models/gemini-2.5-flash?key=injected",
            "gemini-2.5-flash#fragment",
            "gemini-2.5-flash/subpath",
            "gemini-2.5..flash",
            "gemini-2.5 flash",
            "gemini::../secrets",
        ]
        for bm in bad_models:
            self.assertEqual(storage._sanitize_settings({"selected_model": bm})["selected_model"], "")
            with self.assertRaises(ValueError):
                validate_gemini_model_id(bm)

        self.assertEqual(
            storage._sanitize_settings({"selected_model": "gemini::gemini-2.5-flash"})["selected_model"],
            "gemini::gemini-2.5-flash",
        )
        self.assertEqual(
            storage._sanitize_settings({"selected_model": "models/gemini-2.5-pro"})["selected_model"],
            "gemini::gemini-2.5-pro",
        )
        self.assertEqual(validate_gemini_model_id("gemini::gemini-2.5-flash"), "gemini-2.5-flash")
        self.assertEqual(validate_gemini_model_id("gemini::gemini-embedding-001", allow_embedding=True), "gemini-embedding-001")
        self.assertEqual(validate_gemini_model_id("text-embedding-004", allow_embedding=True), "text-embedding-004")

        client = LLMClient(gemini_api_key="AIzaSyMed01TestKey123456789")
        try:
            with patch.object(client._session, "post") as mock_post:
                with self.assertRaises(ValueError):
                    client.chat("gemini::gemini-2.5-flash/../other?x=1", [{"role": "user", "content": "hi"}])
                with self.assertRaises(ValueError):
                    client.embed_texts(["hello"], model="gemini::gemini-embedding-001/../../bad")
                mock_post.assert_not_called()
        finally:
            client.close()

    def test_embeddings_no_silent_fallback_strict_dim_and_retry_backoff(self):
        client = LLMClient(gemini_api_key="AIzaSyAud011EmbedKey123456789")

        called_urls: list[str] = []

        def _post_404(url, **kw):
            called_urls.append(url)
            return HttpResponse(404, b'{"error": {"message": "not found"}}')

        with patch.object(client._session, "post", side_effect=_post_404):
            with self.assertRaises(RuntimeError):
                client.embed_texts(["test text"], batch_size=1, timeout=10.0)
        self.assertTrue(all("text-embedding-004" not in u for u in called_urls))

        bad_dim_body = json.dumps({"embeddings": [{"values": [0.1] * 512}]}).encode("utf-8")
        with patch.object(client._session, "post", return_value=HttpResponse(200, bad_dim_body)):
            with self.assertRaises(RuntimeError):
                client.embed_texts(["test text"], batch_size=1, timeout=10.0)

        good_vec = [0.0] * 768
        good_vec[0] = 3.0
        good_vec[1] = 4.0
        good_body = json.dumps({"embeddings": [{"values": good_vec}]}).encode("utf-8")
        seq = [
            HttpResponse(429, b'{"error":"rate limit"}', headers={"Retry-After": "0.01"}),
            HttpResponse(500, b'{"error":"internal"}'),
            HttpConnectionError("temporary reset"),
            HttpResponse(200, good_body),
        ]
        attempts = [0]

        def _post_flaky(url, **kw):
            idx = attempts[0]
            attempts[0] += 1
            nxt = seq[idx]
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

        with patch.object(client._session, "post", side_effect=_post_flaky), patch.object(
            client, "_sleep_interruptible"
        ) as mock_sleep:
            vecs = client.embed_texts(["clinical chunk"], batch_size=1, timeout=15.0)

        self.assertEqual(attempts[0], 4)
        self.assertEqual(mock_sleep.call_count, 3)
        self.assertAlmostEqual(mock_sleep.call_args_list[0][0][0], 0.01, places=3)
        self.assertEqual(len(vecs), 1)
        self.assertEqual(len(vecs[0]), 768)
        self.assertAlmostEqual(vecs[0][0], 0.6, places=5)

    def test_stop_event_and_closed_session_fail_fast(self):
        client = LLMClient(gemini_api_key="AIzaSyTestKey123456789012345")
        stop_ev = threading.Event()
        stop_ev.set()

        with patch.object(client._session, "post") as mock_post:
            with self.assertRaises(RuntimeError):
                client.chat_json("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}], stop_event=stop_ev)
            mock_post.assert_not_called()

        with patch.object(client._session, "get") as mock_get:
            with self.assertRaises(LLMRequestCancelledError):
                client.check_status(timeout=3.0, force_refresh=True, stop_event=stop_ev)
            mock_get.assert_not_called()

        stop_ev2 = threading.Event()
        call_count = 0

        def _rate_limit_then_cancel(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            stop_ev2.set()
            return HttpResponse(429, b'{"error":"rate limit"}')

        t0 = time.monotonic()
        with patch.object(client._session, "post", side_effect=_rate_limit_then_cancel):
            with self.assertRaises(RuntimeError):
                client.embed_texts(["alpha", "beta"], batch_size=1, timeout=15.0, stop_event=stop_ev2)
        self.assertLess(time.monotonic() - t0, 0.5)
        self.assertEqual(call_count, 1)

        offline_llm = LLMClient(gemini_api_key="AIzaSyTestKey123456789012345")
        with patch.object(offline_llm._session, "post", side_effect=HttpConnectionError("Network unreachable")):
            with self.assertRaises(HttpConnectionError):
                analyze_and_search_clinical_context(
                    llm=offline_llm,
                    model="gemini::gemini-2.5-flash",
                    cards=[make_sample_card()],
                    guideline_profile="it_eu",
                    question_lang="it",
                    timeout=10,
                )

        c_closed = LLMClient(gemini_api_key="AIzaSyLow05TestKey1234567890")
        c_closed.close()
        t0 = time.monotonic()
        with self.assertRaises(HttpConnectionError):
            c_closed.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hi"}])
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_non_dict_json_root_safety_max_tokens_retry_after_and_json_parser(self):
        secret_key = "AIzaSyRun004TestSecretKey12345678"
        client = LLMClient(gemini_api_key=secret_key)
        list_resp = HttpResponse(200, b'["not","a","dict"]')

        with patch.object(client._session, "post", return_value=list_resp):
            with self.assertRaises(RuntimeError) as cm_chat:
                client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hi"}])
            self.assertNotIn(secret_key, str(cm_chat.exception))

            with self.assertRaises(RuntimeError) as cm_emb:
                client.embed_texts(["hello"])
            self.assertNotIn(secret_key, str(cm_emb.exception))

        with patch.object(client._session, "get", return_value=list_resp):
            st = client.check_gemini_status(force_refresh=True)
            self.assertFalse(st["online"])
            self.assertTrue(st["error"])
            self.assertNotIn(secret_key, str(st["error"]))

        # promptFeedback.blockReason produces readable message without raw JSON dump
        blocked_payload = {
            "promptFeedback": {"blockReason": "SAFETY", "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT"}]}
        }
        with patch.object(
            client._session, "post", return_value=HttpResponse(200, json.dumps(blocked_payload).encode("utf-8"), {})
        ):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}])
        self.assertIn("SAFETY", str(ctx.exception))
        self.assertNotIn("safetyRatings", str(ctx.exception))

        # SAFETY candidate finishReason updates last_finish_reason
        safety_body = json.dumps({"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}).encode("utf-8")
        with patch.object(client._session, "post", return_value=HttpResponse(200, safety_body)):
            with self.assertRaises(RuntimeError):
                client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}])
        self.assertEqual(client.last_finish_reason, "SAFETY")

        # HTTP-date Retry-After on 429
        future_dt = datetime.now(timezone.utc) + timedelta(seconds=2)
        ra_date = format_datetime(future_dt, usegmt=True)
        ok_body = json.dumps({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}]}).encode("utf-8")
        sleeps: list[float] = []
        with patch.object(
            client._session,
            "post",
            side_effect=[
                HttpResponse(429, b"rate limited", headers={"Retry-After": ra_date}),
                HttpResponse(200, ok_body),
            ],
        ), patch.object(client, "_sleep_interruptible", side_effect=lambda d, _s=None: sleeps.append(d)):
            out_ok = client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "hello"}])
        self.assertEqual(out_ok, "OK")
        self.assertEqual(len(sleeps), 1)
        self.assertGreaterEqual(sleeps[0], 0.5)
        self.assertLessEqual(sleeps[0], 4.0)

        # MAX_TOKENS partial text includes truncation notice
        trunc_payload = {
            "candidates": [
                {
                    "finishReason": "MAX_TOKENS",
                    "content": {"parts": [{"text": "Spiegazione parziale interrotta a meta"}]},
                }
            ]
        }
        with patch.object(
            client._session, "post", return_value=HttpResponse(200, json.dumps(trunc_payload).encode("utf-8"), {})
        ):
            out = client.chat("gemini::gemini-2.5-flash", [{"role": "user", "content": "test"}], json_mode=False)
        self.assertEqual(client.last_finish_reason, "MAX_TOKENS")
        self.assertNotEqual(out.strip(), "Spiegazione parziale interrotta a meta")

        # Bounded chat_json repair payload
        huge_broken_raw = '{"a": "' + ("x" * 10000)
        seen_repair_msgs: list[list[dict]] = []

        def _fake_chat(**kw):
            seen_repair_msgs.append(kw["messages"])
            return huge_broken_raw if len(seen_repair_msgs) == 1 else '{"ok": true}'

        with patch.object(client, "chat", side_effect=_fake_chat):
            self.assertEqual(client.chat_json("gemini::gemini-2.5-flash", [{"role": "user", "content": "give json"}]), {"ok": True})
        assistant_msg = [m for m in seen_repair_msgs[1] if m["role"] == "assistant"][0]["content"]
        self.assertLessEqual(len(assistant_msg), 2000)

        # extract_json_safely edge cases
        self.assertEqual(extract_json_safely('```json\n{"a": 1, "b": "ok"}\n```'), {"a": 1, "b": "ok"})
        tricky = 'Intro:\n```json\n{not valid json}\n```\nActual response:\n{"ok": true, "value": 7}'
        self.assertEqual(extract_json_safely(tricky), {"ok": True, "value": 7})
        with_str_commas = 'Here is JSON: {"note": "range [a, ] and {b, }", "x": 1,}'
        parsed2 = extract_json_safely(with_str_commas)
        self.assertEqual(parsed2["note"], "range [a, ] and {b, }")
        self.assertEqual(parsed2["x"], 1)
        self.assertEqual(llm_client._humanize_bare_domain("www.escardio.org/"), "European Society of Cardiology (ESC)")

    def test_native_google_search_grounding_filters_xss_and_guidelines_block(self):
        client = LLMClient(gemini_api_key="AIzaSySecretKey1234567890")
        captured_bodies: list[dict] = []

        def _fake_post(url, headers=None, json=None, timeout=120, **kw):
            captured_bodies.append({"url": url, "headers": headers, "body": json})
            payload = {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Secondo le linee guida ESC 2023 la PCI primaria va eseguita entro 120 minuti."}]},
                        "groundingMetadata": {
                            "groundingChunks": [
                                {"web": {"uri": "https://www.escardio.org/Guidelines/STEMI", "title": "ESC 2023 ACS Guidelines"}},
                                {"web": {"uri": "https://www.msdmanuals.com/it/professionale/stemi", "title": "Manuale MSD — IMA"}},
                                {"web": {"uri": "javascript:alert(1)", "title": "XSS"}},
                            ]
                        },
                    }
                ]
            }
            return HttpResponse(200, __import__("json").dumps(payload).encode("utf-8"))

        with patch.object(client._session, "post", side_effect=_fake_post):
            text, sources = client.chat_with_search(
                model="gemini::gemini-2.5-flash",
                messages=[{"role": "user", "content": "Linee guida STEMI"}],
            )
        self.assertIn("ESC 2023", text)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["url"], "https://www.escardio.org/Guidelines/STEMI")
        self.assertEqual(captured_bodies[0]["body"]["tools"], [{"google_search": {}}])
        self.assertNotIn("responseMimeType", captured_bodies[0]["body"]["generationConfig"])
        self.assertEqual(captured_bodies[0]["headers"]["x-goog-api-key"], "AIzaSySecretKey1234567890")

        self.assertIn("it_eu", GUIDELINE_PROFILES)
        self.assertIn("ESC", get_guideline_profile_label("it_eu", "it"))
        pol = build_guideline_policy_prompt_block("it_eu", "local_priority", "it")
        self.assertIn("SNLG-ISS", pol)

    def test_gemini3_thinking_level_thought_retry_schema_400_fallback_and_grounding_supports(self):
        import copy

        # 1. Gemini 3.x thinkingLevel + thought-only response triggers clean retry
        client = LLMClient(gemini_api_key="AIzaSyTestKey1234567890")
        seen_bodies: list[dict] = []

        def _fake_g3(url, headers=None, json=None, timeout=120, **kw):
            seen_bodies.append(copy.deepcopy(json))
            if len(seen_bodies) == 1:
                return HttpResponse(200, b'{"candidates":[{"content":{"parts":[{"text":"internal thought","thought":true}]}}]}')
            return HttpResponse(200, b'{"candidates":[{"content":{"parts":[{"text":"Risposta definitiva."}]}}]}')

        with patch.object(client._session, "post", side_effect=_fake_g3):
            txt = client.chat("gemini::gemini-3-flash-preview", [{"role": "user", "content": "Caso"}], think=True, thinking_level="high")
        self.assertEqual(txt, "Risposta definitiva.")
        self.assertEqual(seen_bodies[0]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "high"})
        self.assertEqual(seen_bodies[1]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "minimal"})

        # 2. Structured Outputs responseSchema 400 fallback to responseMimeType JSON
        req_bodies: list[dict] = []

        def _fake_schema(url, headers=None, json=None, timeout=90, **kw):
            req_bodies.append(copy.deepcopy(json))
            if len(req_bodies) == 1:
                return HttpResponse(400, b'{"error":{"message":"Invalid responseSchema nesting"}}')
            return HttpResponse(200, b'{"candidates":[{"content":{"parts":[{"text":"{\\"ok\\": true}"}]}}]}')

        with patch.object(client._session, "post", side_effect=_fake_schema):
            out = client.chat_json(
                "gemini::gemini-2.5-flash",
                [{"role": "user", "content": "Test"}],
                response_schema={"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}},
            )
        self.assertTrue(out["ok"])
        self.assertIn("responseSchema", req_bodies[0]["generationConfig"])
        self.assertNotIn("responseSchema", req_bodies[1]["generationConfig"])

        # 3. groundingSupports per-source excerpt extraction & domain humanization
        grounding_payload = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "Alfa-1 vasocostrizione. Seno coronarico. https://fake-prose.example/x"}]},
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc1", "title": "nih.gov"}},
                            {"web": {"uri": "https://www.escardio.org/Guidelines/Test", "title": "ESC Guidelines"}},
                        ],
                        "groundingSupports": [
                            {"segment": {"text": "Alfa-1 vasocostrizione."}, "groundingChunkIndices": [0]},
                            {"segment": {"text": "Seno coronarico."}, "groundingChunkIndices": [1]},
                        ],
                    },
                }
            ]
        }
        with patch.object(client._session, "post", return_value=HttpResponse(200, json.dumps(grounding_payload).encode("utf-8"))):
            _g_txt, g_srcs = client.chat_with_search("gemini::gemini-2.5-flash", [{"role": "user", "content": "Cardio"}])
        self.assertEqual(len(g_srcs), 2)
        self.assertEqual(g_srcs[0]["title"], "NIH / National Library of Medicine")
        self.assertIn("vasocostrizione", g_srcs[0]["excerpt"])
        self.assertIn("Seno coronarico", g_srcs[1]["excerpt"])


if __name__ == "__main__":
    unittest.main()
