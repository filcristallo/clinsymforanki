"""
Zero-dependency resilient, thread-safe HTTP client for ClinSym for Anki.
Uses `requests` when bundled in Anki's Python runtime (via per-thread Sessions) and
transparently falls back to Python stdlib `urllib.request` (with optional `certifi` CA bundle on macOS).
Includes strict HTTP(S) scheme validation, bounded streaming/decompression, case-insensitive headers,
and automatic secret redaction on errors.
"""

from __future__ import annotations

import ipaddress
import json as json_mod
import re
import socket
import ssl
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zlib

try:
    import requests as _requests  # type: ignore
except ImportError:  # pragma: no cover
    _requests = None

try:
    import certifi as _certifi  # type: ignore
except ImportError:  # pragma: no cover
    _certifi = None


DEFAULT_MAX_BYTES = 15 * 1024 * 1024  # 15 MB hard ceiling per HTTP response
_KEY_PARAM_RE = re.compile(r"([?&](?:key|api_key|apikey|token)=)([^&\s'\"]+)", re.IGNORECASE)
_GEMINI_KEY_RE = re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z\-_]{20,}")
_HEADER_SECRET_RE = re.compile(
    r"((?:x-goog-api-key|authorization)['\"]?\s*[:=]\s*['\"]?(?:bearer\s+)?)([^\s'\",;\}]+)",
    re.IGNORECASE,
)
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _validate_headers(headers: dict[str, str]) -> None:
    """Reject control characters (CR/LF/NUL) in HTTP header names or values without leaking secrets."""
    for hk, hv in headers.items():
        k_str = str(hk)
        v_str = str(hv)
        if not k_str or not _HEADER_NAME_RE.fullmatch(k_str):
            raise ValueError("Invalid control character in HTTP header.")
        if any(ch in v_str for ch in ("\r", "\n", "\x00")):
            raise ValueError("Invalid control character in HTTP header.")


def redact_secrets(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Strip API keys/tokens from URLs, headers, or exception messages before logging or UI display."""
    out = str(text or "")
    out = _KEY_PARAM_RE.sub(r"\1[REDACTED]", out)
    out = _HEADER_SECRET_RE.sub(r"\1[REDACTED]", out)
    out = _GEMINI_KEY_RE.sub("[REDACTED]", out)
    needles: set[str] = set()
    for sec in secrets:
        raw_s = str(sec or "")
        s = raw_s.strip()
        for cand in (raw_s, s, repr(raw_s)[1:-1], repr(s)[1:-1]):
            if len(cand) >= 6:
                needles.add(cand)
    for needle in sorted(needles, key=len, reverse=True):
        if needle in out:
            out = out.replace(needle, "[REDACTED]")
    return out


_HOST_CHARS_RE = re.compile(r"^[a-z0-9.\-:]+$")


def validate_http_url(
    url: str,
    *,
    require_https: bool = False,
    allowed_hosts: tuple[str, ...] | None = None,
) -> str:
    """Validate that `url` is a clean HTTP(S) URL (blocks non-HTTP schemes, userinfo, backslashes, non-standard ports, control chars)."""
    raw = str(url or "").strip()
    if not raw or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw):
        raise ValueError("Invalid HTTP URL.")
    parsed = urlparse(raw)
    if "\\" in (parsed.netloc or ""):
        raise ValueError("Invalid backslash in URL authority.")
    scheme = (parsed.scheme or "").lower()
    if require_https:
        if scheme != "https":
            raise ValueError(f"Disallowed URL scheme (https required): {scheme!r}")
    elif scheme not in ("http", "https"):
        raise ValueError(f"Disallowed URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Credentials in URL are not allowed.")
    host = (parsed.hostname or "").lower()
    if not host or not _HOST_CHARS_RE.fullmatch(host):
        raise ValueError("Missing or invalid hostname in URL.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid port in URL.") from exc
    valid_ports = (None, 443) if require_https else (None, 80, 443)
    if port not in valid_ports:
        raise ValueError(f"Disallowed URL port: {port}")
    if allowed_hosts is not None:
        low_allowed = tuple(str(ah).lower().strip() for ah in allowed_hosts if ah)
        ok = any(host == ah or host.endswith("." + ah) for ah in low_allowed)
        if not ok:
            raise ValueError(f"Unauthorized host for this request: {host}")
    return raw


_SAFE_TLD_RE = re.compile(r"^(?:[a-z]{2,63}|xn--[a-z0-9-]{2,59})$")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def is_safe_external_url(url: str) -> bool:
    """Validate that `url` is a public HTTPS URL safe to persist, render as clickable link, and open externally."""
    raw = str(url or "").strip()
    if not raw or "\\" in raw or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw):
        return False
    try:
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https":
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        port = parsed.port  # Validates port range (raises ValueError on invalid/out-of-range port)
        if port not in (None, 443):
            return False
        host = (parsed.hostname or "").lower().rstrip(".")
        if (
            not host
            or "\\" in host
            or host in ("localhost", "localhost.localdomain")
            or host.endswith((".local", ".internal", ".localhost", ".localdomain"))
        ):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            return bool(
                ip.is_global
                and not ip.is_private
                and not ip.is_loopback
                and not ip.is_link_local
                and not ip.is_multicast
                and not ip.is_reserved
                and not ip.is_unspecified
            )
        except ValueError:
            pass
        # Reject decimal, hex, octal, or shorthand IPv4 literals (e.g., 2130706433, 0x7f000001, 127.1)
        try:
            socket.inet_aton(host)
            return False
        except OSError:
            pass
        # Require a multi-label public-style hostname with valid RFC 1123 LDH labels and valid TLD
        if len(host) > 253 or "." not in host:
            return False
        labels = host.split(".")
        if not all(_DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
            return False
        if not _SAFE_TLD_RE.fullmatch(labels[-1]):
            return False
        return True
    except Exception:
        return False


def _bounded_decompress(raw: bytes, max_bytes: int, encoding: str = "gzip") -> bytes:
    enc = str(encoding or "gzip").strip().lower()
    if enc in ("gzip", "x-gzip"):
        wbits_candidates = (16 + zlib.MAX_WBITS,)
        label = "gzip"
    elif enc == "deflate":
        wbits_candidates = (zlib.MAX_WBITS, -zlib.MAX_WBITS)
        label = "deflate"
    else:
        return raw
    last_exc: zlib.error | None = None
    for wb in wbits_candidates:
        try:
            decomp = zlib.decompressobj(wb)
            out = decomp.decompress(raw, max_bytes + 1)
            if len(out) > max_bytes or decomp.unconsumed_tail:
                raise HttpError(f"{label.capitalize()} response exceeds maximum allowed size ({max_bytes} bytes).")
            tail = decomp.flush()
            if len(out) + len(tail) > max_bytes:
                raise HttpError(f"{label.capitalize()} response exceeds maximum allowed size ({max_bytes} bytes).")
            return out + tail
        except zlib.error as exc:
            last_exc = exc
    raise HttpError(f"Corrupt or invalid {label} response: {last_exc}") from last_exc


def _bounded_gzip_decompress(raw: bytes, max_bytes: int) -> bytes:
    return _bounded_decompress(raw, max_bytes, "gzip")


def _build_ssl_context() -> ssl.SSLContext:
    if _certifi is not None:
        try:
            return ssl.create_default_context(cafile=_certifi.where())
        except Exception:
            pass
    return ssl.create_default_context()


class HttpResponse:
    """Unified lightweight HTTP response compatible with requests.Response semantics."""

    def __init__(
        self,
        status_code: int,
        content: bytes,
        headers: dict[str, str] | None = None,
        url: str = "",
    ) -> None:
        self.status_code = int(status_code)
        self.content = content or b""
        self.headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self._headers_lower = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        self.url = redact_secrets(url)

    def get_header(self, name: str, default: str = "") -> str:
        return self._headers_lower.get(str(name).lower(), default)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json_mod.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise HttpError(
                f"HTTP {self.status_code}: {redact_secrets(self.text[:260])}",
                status_code=self.status_code,
            )


class HttpError(RuntimeError):
    def __init__(self, message: str, status_code: int = 0) -> None:
        super().__init__(redact_secrets(message))
        self.status_code = status_code


class HttpConnectionError(ConnectionError):
    pass


def _close_session_quiet(sess: Any) -> None:
    try:
        sess.close()
    except Exception:
        pass


class HttpSession:
    """Thread-safe HTTP client with per-thread requests.Session and stdlib urllib fallback."""

    def __init__(self, default_headers: dict[str, str] | None = None) -> None:
        self._headers_lock = threading.RLock()
        self.headers: dict[str, str] = dict(default_headers or {})
        self._tls = threading.local()
        self._created_sessions: list[Any] = []
        self._closed = False
        self._ssl_ctx: ssl.SSLContext | None = None
        self._ca_bundle: str | bool = True
        if _certifi is not None:
            try:
                self._ca_bundle = str(_certifi.where())
            except Exception:
                self._ca_bundle = True

    def set_header(self, key: str, value: str) -> None:
        with self._headers_lock:
            self.headers[str(key)] = str(value)

    def _get_thread_session(self) -> Any:
        if _requests is None:
            return None
        sess = getattr(self._tls, "session", None)
        if sess is None:
            import weakref as _weakref

            sess = _requests.Session()
            self._tls.session = sess
            cur_t = threading.current_thread()
            fin = _weakref.finalize(cur_t, _close_session_quiet, sess)
            with self._headers_lock:
                # Reap sessions owned by dead threads so ephemeral worker threads never leak pools
                alive_entries: list[Any] = []
                for entry in self._created_sessions:
                    if isinstance(entry, tuple) and len(entry) >= 2:
                        t_ref = entry[0]
                        old_s = entry[1]
                        old_fin = entry[2] if len(entry) >= 3 else None
                        t_obj = t_ref()
                        if t_obj is not None and t_obj.is_alive():
                            alive_entries.append(entry)
                        else:
                            if old_fin is not None:
                                old_fin.detach()
                            _close_session_quiet(old_s)
                    else:
                        alive_entries.append(entry)
                alive_entries.append((_weakref.ref(cur_t), sess, fin))
                self._created_sessions = alive_entries
        return sess

    def close_current_thread_session(self) -> None:
        sess = getattr(self._tls, "session", None)
        if sess is not None:
            self._tls.session = None
            with self._headers_lock:
                kept: list[Any] = []
                for e in self._created_sessions:
                    e_sess = e[1] if isinstance(e, tuple) and len(e) >= 2 else e
                    if e_sess is sess:
                        if isinstance(e, tuple) and len(e) >= 3 and e[2] is not None:
                            e[2].detach()
                    else:
                        kept.append(e)
                self._created_sessions = kept
            _close_session_quiet(sess)

    def close(self) -> None:
        dead_sessions: list[Any] = []
        with self._headers_lock:
            self._closed = True
            alive_entries: list[Any] = []
            for entry in self._created_sessions:
                if isinstance(entry, tuple) and len(entry) >= 2:
                    t_ref = entry[0]
                    old_s = entry[1]
                    old_fin = entry[2] if len(entry) >= 3 else None
                    t_obj = t_ref()
                    if t_obj is not None and t_obj.is_alive():
                        alive_entries.append(entry)
                    else:
                        if old_fin is not None:
                            old_fin.detach()
                        dead_sessions.append(old_s)
                else:
                    dead_sessions.append(entry)
            self._created_sessions = alive_entries
        self.close_current_thread_session()
        for s in dead_sessions:
            _close_session_quiet(s)

    def _get_ssl_ctx(self) -> ssl.SSLContext:
        with self._headers_lock:
            if self._ssl_ctx is None:
                self._ssl_ctx = _build_ssl_context()
            return self._ssl_ctx

    def request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        json: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        require_https: bool = False,
        allowed_hosts: tuple[str, ...] | None = None,
        allow_redirects: bool = True,
        stop_event: threading.Event | None = None,
    ) -> HttpResponse:
        def _check_cancelled() -> None:
            if self._closed or (stop_event is not None and stop_event.is_set()):
                raise HttpConnectionError("HTTP request cancelled.")

        _check_cancelled()
        clean_url = validate_http_url(url, require_https=require_https, allowed_hosts=allowed_hosts)
        with self._headers_lock:
            merged_headers = dict(self.headers)
        if headers:
            merged_headers.update(headers)
        _validate_headers(merged_headers)
        byte_cap = max(1024, int(max_bytes or DEFAULT_MAX_BYTES))

        req_sess = self._get_thread_session()
        t_val = max(1.0, float(timeout))
        deadline = time.monotonic() + t_val + 2.0
        if req_sess is not None:
            try:
                cur_url = clean_url
                cur_params = params
                cur_method = method.upper()
                cur_json = json
                cur_headers = dict(merged_headers)
                max_hops = 5 if allow_redirects else 0
                for _hop in range(max_hops + 1):
                    _check_cancelled()
                    rem_hop = deadline - time.monotonic()
                    if rem_hop <= 0.3:
                        raise HttpConnectionError("HTTP request deadline exceeded.")
                    hop_t = min(t_val, max(0.5, rem_hop))
                    with req_sess.request(
                        method=cur_method,
                        url=cur_url,
                        params=cur_params,
                        json=cur_json,
                        headers=cur_headers,
                        timeout=(min(10.0, hop_t), hop_t),
                        stream=True,
                        allow_redirects=False,
                        verify=self._ca_bundle,
                    ) as resp:
                        loc = resp.headers.get("Location") or resp.headers.get("location")
                        if allow_redirects and resp.status_code in (301, 302, 303, 307, 308) and loc:
                            if _hop >= max_hops:
                                raise HttpError("Too many HTTP redirects.")
                            from urllib.parse import urljoin as _urljoin

                            prev_p = urlparse(cur_url)
                            prev_origin = (prev_p.scheme.lower(), (prev_p.hostname or "").lower(), prev_p.port)
                            next_url = _urljoin(cur_url, str(loc).strip())
                            cur_url = validate_http_url(
                                next_url, require_https=require_https, allowed_hosts=allowed_hosts
                            )
                            next_p = urlparse(cur_url)
                            next_origin = (next_p.scheme.lower(), (next_p.hostname or "").lower(), next_p.port)
                            if next_origin != prev_origin:
                                cur_headers = {
                                    hk: hv
                                    for hk, hv in cur_headers.items()
                                    if hk.lower() not in ("authorization", "x-goog-api-key", "cookie")
                                }
                            cur_params = None
                            if resp.status_code == 303 or (resp.status_code in (301, 302) and cur_method == "POST"):
                                cur_method = "GET"
                                cur_json = None
                            continue
                        chunks: list[bytes] = []
                        total = 0
                        enc_req = str(
                            resp.headers.get("Content-Encoding") or resp.headers.get("content-encoding") or ""
                        ).strip().lower()
                        raw_stream = getattr(resp, "raw", None)
                        used_bounded_raw = False
                        if (
                            enc_req in ("gzip", "x-gzip", "deflate")
                            and raw_stream is not None
                            and callable(getattr(raw_stream, "read", None))
                        ):
                            try:
                                is_gzip = "gzip" in enc_req
                                wbits = (16 + zlib.MAX_WBITS) if is_gzip else zlib.MAX_WBITS
                                decomp = zlib.decompressobj(wbits)
                                tried_raw_deflate = is_gzip
                                raw_prefix = bytearray()
                                while True:
                                    _check_cancelled()
                                    if time.monotonic() > deadline:
                                        raise HttpConnectionError("HTTP response stream timeout exceeded.")
                                    try:
                                        raw_chunk = raw_stream.read(65536, decode_content=False)
                                    except TypeError:
                                        chunks.clear()
                                        total = 0
                                        used_bounded_raw = False
                                        break
                                    used_bounded_raw = True
                                    if not raw_chunk:
                                        break
                                    if not tried_raw_deflate and total == 0 and len(raw_prefix) < 65536:
                                        raw_prefix.extend(raw_chunk)
                                    try:
                                        part = decomp.decompress(raw_chunk, (byte_cap - total) + 1)
                                    except zlib.error:
                                        if not tried_raw_deflate and total == 0:
                                            tried_raw_deflate = True
                                            decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                                            part = decomp.decompress(bytes(raw_prefix), byte_cap + 1)
                                        else:
                                            raise
                                    total += len(part)
                                    if total > byte_cap or decomp.unconsumed_tail:
                                        raise HttpError(f"HTTP response exceeds maximum allowed size ({byte_cap} bytes).")
                                    if part:
                                        chunks.append(part)
                                if used_bounded_raw:
                                    tail = decomp.flush()
                                    total += len(tail)
                                    if total > byte_cap:
                                        raise HttpError(f"HTTP response exceeds maximum allowed size ({byte_cap} bytes).")
                                    if tail:
                                        chunks.append(tail)
                            except zlib.error as zexc:
                                raise HttpError(f"Corrupt or invalid compressed response: {zexc}") from zexc
                        if not used_bounded_raw:
                            for chunk in resp.iter_content(chunk_size=65536):
                                _check_cancelled()
                                if time.monotonic() > deadline:
                                    raise HttpConnectionError("HTTP response stream timeout exceeded.")
                                if not chunk:
                                    continue
                                total += len(chunk)
                                if total > byte_cap:
                                    raise HttpError(f"HTTP response exceeds maximum allowed size ({byte_cap} bytes).")
                                chunks.append(chunk)
                        return HttpResponse(
                            status_code=resp.status_code,
                            content=b"".join(chunks),
                            headers=dict(resp.headers),
                            url=str(resp.url),
                        )
                raise HttpError("Too many HTTP redirects.")
            except (HttpError, HttpConnectionError, ValueError):
                raise
            except (_requests.exceptions.ConnectionError, _requests.exceptions.Timeout) as exc:
                raise HttpConnectionError(redact_secrets(str(exc))) from exc
            except Exception as exc:
                raise RuntimeError(redact_secrets(str(exc))) from exc
            finally:
                if self._closed:
                    self.close_current_thread_session()

        # Pure-stdlib urllib fallback
        full_url = clean_url
        if params:
            clean_params = {k: v for k, v in params.items() if v is not None}
            if clean_params:
                sep = "&" if "?" in full_url else "?"
                full_url = f"{full_url}{sep}{urlencode(clean_params, doseq=True)}"

        data_bytes: bytes | None = None
        if json is not None:
            data_bytes = json_mod.dumps(json, ensure_ascii=False).encode("utf-8")
            if not any(k.lower() == "content-type" for k in merged_headers):
                merged_headers["Content-Type"] = "application/json; charset=utf-8"

        req = Request(full_url, data=data_bytes, headers=merged_headers, method=method.upper())
        try:
            from urllib.request import HTTPSHandler

            if not allow_redirects:

                class _NoRedirect(HTTPRedirectHandler):
                    def redirect_request(self, *_args: Any, **_kwargs: Any) -> Any:
                        return None

                opener = build_opener(_NoRedirect(), HTTPSHandler(context=self._get_ssl_ctx()))
            else:
                req_https_flag = require_https
                hosts_allow = allowed_hosts

                class _ValidatedRedirect(HTTPRedirectHandler):
                    max_redirections = 5

                    def redirect_request(
                        self,
                        req_in: Any,
                        fp: Any,
                        code: int,
                        msg: str,
                        headers_in: Any,
                        newurl: str,
                    ) -> Any:
                        validate_http_url(newurl, require_https=req_https_flag, allowed_hosts=hosts_allow)
                        next_req = super().redirect_request(req_in, fp, code, msg, headers_in, newurl)
                        if next_req is not None:
                            old_p = urlparse(req_in.full_url)
                            new_p = urlparse(newurl)
                            old_origin = (old_p.scheme.lower(), (old_p.hostname or "").lower(), old_p.port)
                            new_origin = (new_p.scheme.lower(), (new_p.hostname or "").lower(), new_p.port)
                            if new_origin != old_origin:
                                # urllib normalizes headers via .capitalize() (e.g. 'X-goog-api-key'); strip case-insensitively!
                                for hdr_dict in (next_req.headers, next_req.unredirected_hdrs):
                                    for hk in [k for k in list(hdr_dict.keys()) if k.lower() in ("authorization", "x-goog-api-key", "cookie")]:
                                        hdr_dict.pop(hk, None)
                        return next_req

                opener = build_opener(_ValidatedRedirect(), HTTPSHandler(context=self._get_ssl_ctx()))

            _check_cancelled()
            ctx_resp = opener.open(req, timeout=t_val)
            with ctx_resp as resp:
                chunks_u: list[bytes] = []
                total_u = 0
                while True:
                    _check_cancelled()
                    if time.monotonic() > deadline:
                        raise HttpConnectionError("HTTP response stream timeout exceeded.")
                    block = resp.read(65536)
                    if not block:
                        break
                    total_u += len(block)
                    if total_u > byte_cap:
                        raise HttpError(f"HTTP response exceeds maximum allowed size ({byte_cap} bytes).")
                    chunks_u.append(block)
                raw = b"".join(chunks_u)
                resp_headers = dict(resp.headers.items())
                enc = {k.lower(): v for k, v in resp_headers.items()}.get("content-encoding", "").lower()
                if enc in ("gzip", "x-gzip", "deflate"):
                    raw = _bounded_decompress(raw, byte_cap, enc)
                return HttpResponse(
                    status_code=getattr(resp, "status", 200),
                    content=raw,
                    headers=resp_headers,
                    url=str(resp.geturl()),
                )
        except (HttpError, HttpConnectionError, ValueError):
            raise
        except HTTPError as exc:
            try:
                if allow_redirects and exc.code in (301, 302, 303, 307, 308):
                    msg_low = str(getattr(exc, "msg", "") or "").lower()
                    if "not allowed" in msg_low:
                        raise ValueError(redact_secrets(str(exc.msg))) from exc
                    if "infinite loop" in msg_low or "redirect" in msg_low:
                        raise HttpError("Too many HTTP redirects.", status_code=exc.code) from exc
                raw_err = b""
                err_headers = dict(exc.headers.items()) if exc.headers else {}
                try:
                    raw_err = exc.read(min(byte_cap, 262144))
                    enc_err = {k.lower(): v for k, v in err_headers.items()}.get("content-encoding", "").strip().lower()
                    if enc_err in ("gzip", "x-gzip", "deflate") and raw_err:
                        raw_err = _bounded_decompress(raw_err, min(byte_cap, 262144), enc_err)
                except Exception:
                    pass
                return HttpResponse(
                    status_code=exc.code,
                    content=raw_err,
                    headers=err_headers,
                    url=full_url,
                )
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
        except (URLError, TimeoutError, socket.timeout, OSError) as exc:
            reason = getattr(exc, "reason", None) or exc
            raise HttpConnectionError(redact_secrets(str(reason))) from exc

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        require_https: bool = False,
        allowed_hosts: tuple[str, ...] | None = None,
        allow_redirects: bool = True,
        stop_event: threading.Event | None = None,
    ) -> HttpResponse:
        return self.request(
            "GET",
            url,
            params=params,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            require_https=require_https,
            allowed_hosts=allowed_hosts,
            allow_redirects=allow_redirects,
            stop_event=stop_event,
        )

    def post(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        json: Any = None,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        require_https: bool = False,
        allowed_hosts: tuple[str, ...] | None = None,
        allow_redirects: bool = True,
        stop_event: threading.Event | None = None,
    ) -> HttpResponse:
        return self.request(
            "POST",
            url,
            params=params,
            json=json,
            headers=headers,
            timeout=timeout,
            max_bytes=max_bytes,
            require_https=require_https,
            allowed_hosts=allowed_hosts,
            allow_redirects=allow_redirects,
            stop_event=stop_event,
        )
