"""
Google Gemini API Client for ClinSym for Anki (Zero external dependencies):
- Exclusive Google Gemini REST API (`https://generativelanguage.googleapis.com/v1beta`)
- Native Google Search Grounding (`tools: [{"google_search": {}}]`) with structured extraction of
  verified `groundingMetadata.groundingChunks` (human-readable titles & clickable URLs) — ZERO web scraping!
- Full Thinking Mode & Level compatibility across Gemini 2.5 (`thinkingBudget`) and Gemini 3.x (`thinkingLevel`)
- Resilient JSON parsing (`strict=False` + repair retry) & role-alternation coalescing
- L2-normalized Gemini embeddings (`gemini-embedding-001` / `text-embedding-004`) with 429/503 backoff
- Header-only authentication (`x-goog-api-key`), `allow_redirects=False`, HTTPS host pinning, and thread-safe caching.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from .http_client import HttpConnectionError, HttpSession, redact_secrets
from .i18n import DEFAULT_LANGUAGE, normalize_lang, tr


def _strip_prefix(s: str, prefix: str) -> str:
    return s[len(prefix) :] if s.startswith(prefix) else s


def _api_key_fingerprint(key: str) -> str:
    clean = str(key or "").strip()
    if not clean:
        return ""
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]


def _parse_retry_after(resp: Any) -> float | None:
    if resp is None or not hasattr(resp, "get_header"):
        return None
    raw = str(resp.get_header("retry-after", "") or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
        if val > 0:
            return max(0.01, min(30.0, val))
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if delta > 0:
            return max(0.01, min(30.0, delta))
    except Exception:
        pass
    return None


_SHARED_CACHE_LOCK = threading.RLock()
_SHARED_MODELS_CACHE: dict[str, tuple[float, bool, list[str], Optional[str]]] = {}
_SHARED_THINKING_CACHE: dict[str, dict[str, bool]] = {}


class LLMRequestCancelledError(RuntimeError):
    """Raised when an in-flight LLM/embedding request is cancelled via stop_event."""


GEMINI_PREFIX = "gemini::"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_ALLOWED_HOSTS: tuple[str, ...] = ("generativelanguage.googleapis.com",)

DEFAULT_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
)

THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high")

THINKING_LEVEL_BUDGETS_GEMINI: dict[str, int] = {
    "none": 0,
    "low": 1024,
    "medium": 4096,
    "high": 12288,
}


_GEMINI_MODEL_ID_RE = re.compile(r"^gemini-[A-Za-z0-9._-]{1,100}$", re.IGNORECASE)
_EMBED_MODEL_ID_RE = re.compile(r"^(?:gemini|text-embedding)-[A-Za-z0-9._-]{1,100}$", re.IGNORECASE)


def is_gemini_model_id(model_name: str) -> bool:
    clean = str(model_name or "").strip().lower()
    return clean.startswith(GEMINI_PREFIX) or clean.startswith("models/gemini-") or clean.startswith("gemini-")


def strip_gemini_prefix(model_name: str) -> str:
    clean = str(model_name or "").strip()
    if clean.lower().startswith(GEMINI_PREFIX):
        clean = clean[len(GEMINI_PREFIX) :]
    if clean.lower().startswith("models/"):
        clean = clean[len("models/") :]
    return clean.strip()


def validate_gemini_model_id(model_name: str, *, allow_embedding: bool = False) -> str:
    """Validate and return a clean Gemini model ID free of path traversal or query injection characters."""
    clean = strip_gemini_prefix(model_name)
    pattern = _EMBED_MODEL_ID_RE if allow_embedding else _GEMINI_MODEL_ID_RE
    if not clean or ".." in clean or not pattern.fullmatch(clean):
        raise ValueError(f"Invalid Gemini model ID: {clean!r}")
    return clean


def format_model_display_name(model_id: str) -> str:
    clean = strip_gemini_prefix(model_id)
    return f"Gemini • {clean}" if clean else "Google Gemini"


def _parse_gemini_version(model_name: str) -> float:
    g_id = strip_gemini_prefix(model_name).lower()
    m_ver = re.search(r"gemini-(\d+(?:\.\d+)?)", g_id)
    if not m_ver:
        return 0.0
    try:
        return float(m_ver.group(1))
    except ValueError:
        return 0.0


def strip_thinking_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<unused94>thought.*?<unused95>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|thought\|>.*?<\|channel\|>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _strip_trailing_commas_outside_strings(text: str) -> str:
    """Remove trailing commas before `}` or `]` strictly outside JSON string literals."""
    out: list[str] = []
    n = len(text)
    in_str = False
    escape = False
    i = 0
    while i < n:
        ch = text[i]
        if escape:
            out.append(ch)
            escape = False
            i += 1
            continue
        if in_str:
            out.append(ch)
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _try_parse_json_dict(candidate: str) -> dict[str, Any] | None:
    if not candidate:
        return None
    for variant in (candidate, _strip_trailing_commas_outside_strings(candidate)):
        for strict_flag in (True, False):
            try:
                parsed = json.loads(variant, strict=strict_flag)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    candidate_single_line = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        " ",
        _strip_trailing_commas_outside_strings(candidate),
    )
    try:
        parsed = json.loads(candidate_single_line, strict=False)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return None


def extract_json_safely(raw_text: str) -> dict[str, Any]:
    cleaned = strip_thinking_blocks(raw_text)
    for strict_flag in (True, False):
        try:
            parsed = json.loads(cleaned, strict=strict_flag)
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                return {"items": parsed}
        except Exception:
            pass

    for fence_match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE):
        parsed_f = _try_parse_json_dict(fence_match.group(1))
        if parsed_f is not None:
            return parsed_f

    search_pos = 0
    n_clean = len(cleaned)
    while search_pos < n_clean:
        start_idx = cleaned.find("{", search_pos)
        if start_idx == -1:
            break
        depth = 0
        in_str = False
        escape = False
        end_idx = -1
        for i in range(start_idx, n_clean):
            ch = cleaned[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = i
                        break
        candidate = cleaned[start_idx : end_idx + 1] if end_idx != -1 else cleaned[start_idx:]
        parsed_obj = _try_parse_json_dict(candidate)
        if parsed_obj is not None:
            return parsed_obj
        search_pos = (end_idx + 1) if end_idx != -1 else (start_idx + 1)

    raise ValueError(
        f"Invalid structured JSON response from Gemini model. Detail: {cleaned[:260]}"
    )


def _l2_normalize_vectors(vectors: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for vec in vectors:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm < 1e-12:
            out.append([0.0 for _ in vec])
        else:
            inv = 1.0 / norm
            out.append([float(v) * inv for v in vec])
    return out


def _is_valid_http_url(url: str) -> bool:
    raw = str(url or "").strip()
    if not raw or any(ch in raw for ch in ("\r", "\n", "\x00", "\t", " ")):
        return False
    try:
        p = urlparse(raw)
        return p.scheme.lower() in ("http", "https") and bool(p.hostname)
    except Exception:
        return False


_MEDICAL_DOMAIN_LABELS: dict[str, str] = {
    "nih.gov": "NIH / National Library of Medicine",
    "ncbi.nlm.nih.gov": "NCBI / PubMed Central",
    "pubmed.ncbi.nlm.nih.gov": "PubMed (NIH)",
    "pmc.ncbi.nlm.nih.gov": "PubMed Central (NIH)",
    "msdmanuals.com": "MSD Manuals Professional",
    "merckmanuals.com": "Merck Manuals Professional",
    "escardio.org": "European Society of Cardiology (ESC)",
    "academic.oup.com": "Oxford Academic (ESC/Clinical Journals)",
    "ersjournals.com": "European Respiratory Society (ERS)",
    "erj.ersjournals.com": "European Respiratory Journal (ERS)",
    "who.int": "World Health Organization (WHO)",
    "nice.org.uk": "NICE Clinical Guidelines",
    "iss.it": "Istituto Superiore di Sanità (SNLG-ISS)",
    "aifa.gov.it": "AIFA (Agenzia Italiana del Farmaco)",
    "cdc.gov": "CDC",
    "nejm.org": "New England Journal of Medicine (NEJM)",
    "thelancet.com": "The Lancet",
    "jamanetwork.com": "JAMA Network",
    "bmj.com": "BMJ",
    "acc.org": "American College of Cardiology (ACC)",
    "heart.org": "American Heart Association (AHA)",
    "ahajournals.org": "AHA Journals",
    "uptodate.com": "UpToDate",
    "radiopaedia.org": "Radiopaedia",
    "nccn.org": "NCCN Guidelines",
    "aiom.it": "AIOM (Associazione Italiana di Oncologia Medica)",
    "esmo.org": "ESMO Clinical Practice Guidelines",
    "idsociety.org": "IDSA Guidelines",
    "kdigo.org": "KDIGO Clinical Guidelines",
    "easl.eu": "EASL Clinical Practice Guidelines",
    "eular.org": "EULAR Recommendations",
}

_STEP1_HDR_LINE_RE = re.compile(
    r"^(?:TOPIC|ENGLISH_TOPIC|SPECIALTY|CORE_CONCEPT|BRIEF)\s*:\s*",
    re.IGNORECASE,
)


def _humanize_bare_domain(domain: str) -> str:
    d = _strip_prefix(str(domain or "").lower(), "www.").rstrip("/").strip()
    if not d:
        return ""
    if d in _MEDICAL_DOMAIN_LABELS:
        return _MEDICAL_DOMAIN_LABELS[d]
    for suf, lbl in _MEDICAL_DOMAIN_LABELS.items():
        if d.endswith("." + suf):
            return lbl
    return d


def _extract_grounding_sources(candidate: dict[str, Any], raw_text: str = "") -> list[dict[str, str]]:
    """
    Extract deduplicated, verified web sources EXCLUSIVELY from Gemini `groundingMetadata.groundingChunks`,
    enriching each source with its real cited text excerpts from `groundingMetadata.groundingSupports`.
    Never harvests unverified URLs from generated prose.
    """
    _ = raw_text
    meta = candidate.get("groundingMetadata") if isinstance(candidate, dict) else None
    chunks = meta.get("groundingChunks") if isinstance(meta, dict) else None
    if not isinstance(chunks, list) or not chunks:
        return []

    by_url: dict[str, dict[str, Any]] = {}
    url_order: list[str] = []
    chunk_idx_to_url: dict[int, str] = {}

    for raw_idx, ch in enumerate(chunks):
        if not isinstance(ch, dict):
            continue
        web = ch.get("web")
        if not isinstance(web, dict):
            continue
        url = str(web.get("uri") or web.get("url") or "").strip()
        if not _is_valid_http_url(url):
            continue
        chunk_idx_to_url[raw_idx] = url
        if url in by_url:
            continue

        domain = _strip_prefix(str(web.get("domain") or "").strip().lower(), "www.").rstrip("/")
        if "vertexaisearch.cloud.google.com" in domain:
            domain = ""
        if not domain:
            try:
                h = _strip_prefix(str(urlparse(url).hostname or "").strip().lower(), "www.")
                if h and "vertexaisearch.cloud.google.com" not in h:
                    domain = h
            except Exception:
                domain = ""

        raw_title = " ".join(str(web.get("title") or "").split()).strip()
        title = re.sub(r"[\[\]]+", "", raw_title).strip()
        if not domain and title and re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", title.lower()):
            domain = _strip_prefix(title.lower(), "www.")
        if not title or "vertexaisearch.cloud.google.com" in title.lower():
            title = _humanize_bare_domain(domain) or "Google Web Search"
        elif domain and _strip_prefix(title.lower(), "www.").rstrip("/") == domain:
            human = _humanize_bare_domain(domain)
            title = human or domain

        if len(title) > 160:
            t_cut = title[:160]
            title = t_cut.rsplit(" ", 1)[0].rstrip(" ,;:-–—") if " " in t_cut else t_cut.rstrip(" ,;:-–—")

        by_url[url] = {
            "title": title,
            "url": url,
            "domain": domain[:80],
            "excerpts": [],
            "support_count": 0,
            "first_pos": len(url_order),
        }
        url_order.append(url)

    # Map real per-source grounded passages from `groundingSupports` using raw chunk indices
    def _safe_start_idx(sup_obj: dict[str, Any]) -> int:
        seg_o = sup_obj.get("segment")
        if not isinstance(seg_o, dict):
            return 0
        raw_si = seg_o.get("startIndex")
        if isinstance(raw_si, bool) or raw_si is None:
            return 0
        try:
            return int(raw_si)
        except (ValueError, TypeError):
            return 0

    supports = meta.get("groundingSupports") if isinstance(meta, dict) else None
    if isinstance(supports, list):
        ordered_sups = sorted(
            [s for s in supports if isinstance(s, dict)],
            key=_safe_start_idx,
        )
        for sup in ordered_sups:
            seg = sup.get("segment")
            if not isinstance(seg, dict):
                continue
            seg_lines = []
            for ln in str(seg.get("text") or "").splitlines():
                # Strip markdown list markers (#, >, -, •, or single leading '* ') WITHOUT eating opening '**bold**'!
                cl = re.sub(r"^(?:[#>\-•]+\s*|\*(?!\*)\s*)+", "", ln.strip())
                if not cl:
                    continue
                if re.match(r"^(?:\*\*)?(?:TOPIC|ENGLISH_TOPIC|SPECIALTY|CORE_CONCEPT)(?:\*\*)?\s*:", cl, re.IGNORECASE):
                    continue
                cl = re.sub(r"^(?:\*\*BRIEF\s*:\*\*|\*\*BRIEF\*\*\s*:|BRIEF\s*:)\s*", "", cl, flags=re.IGNORECASE)
                cl = _STEP1_HDR_LINE_RE.sub("", cl).strip()
                if cl:
                    seg_lines.append(cl)
            seg_clean = " ".join(seg_lines).strip()
            if len(seg_clean) < 12:
                continue
            indices = sup.get("groundingChunkIndices") or []
            if not isinstance(indices, list):
                continue
            for c_idx in indices:
                if isinstance(c_idx, bool):
                    continue
                if isinstance(c_idx, float) and not c_idx.is_integer():
                    continue
                try:
                    u_hit = chunk_idx_to_url.get(int(c_idx))
                except (ValueError, TypeError):
                    continue
                if u_hit and u_hit in by_url:
                    entry = by_url[u_hit]
                    entry["support_count"] += 1
                    # Deduplicate exact & overlapping/contained passages cleanly
                    ex_list_cur: list[str] = entry["excerpts"]
                    low_new = seg_clean.lower()
                    if any(low_new in ex.lower() for ex in ex_list_cur):
                        continue
                    replaced = False
                    for ei, existing in enumerate(ex_list_cur):
                        if existing.lower() in low_new:
                            ex_list_cur[ei] = seg_clean
                            replaced = True
                            break
                    if not replaced and len(ex_list_cur) < 4:
                        ex_list_cur.append(seg_clean)

    # Prioritize sources with verified groundingSupports while preserving original order among ties
    ranked_urls = sorted(
        url_order,
        key=lambda u: (0 if by_url[u]["support_count"] > 0 else 1, by_url[u]["first_pos"]),
    )[:6]

    sources: list[dict[str, str]] = []
    for u in ranked_urls:
        entry = by_url[u]
        ex_list: list[str] = entry["excerpts"]
        if len(ex_list) > 1:
            excerpt_txt = "\n".join(f"- {s}" for s in ex_list)
        elif ex_list:
            excerpt_txt = ex_list[0]
        else:
            excerpt_txt = ""
        sources.append(
            {
                "title": str(entry["title"]),
                "url": str(entry["url"]),
                "domain": str(entry["domain"]),
                "excerpt": excerpt_txt,
            }
        )
    return sources


class LLMClient:
    """Thread-safe Google Gemini API client with native Google Search Grounding."""

    def __init__(
        self,
        default_think: bool = False,
        default_thinking_level: str = "medium",
        gemini_api_key: Optional[str] = None,
    ) -> None:
        self.default_think = bool(default_think)
        self.default_thinking_level = (
            default_thinking_level if default_thinking_level in THINKING_LEVELS else "medium"
        )
        if gemini_api_key is None:
            self.gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        else:
            self.gemini_api_key = str(gemini_api_key).strip()
        self._lock = threading.RLock()
        self._tls = threading.local()
        self.ui_language = DEFAULT_LANGUAGE
        self._session = HttpSession()
        self._thinking_support_cache: dict[str, bool] = {}
        self._gemini_models_cache: tuple[float, str, bool, list[str], Optional[str]] = (0.0, "", False, [], None)

    @property
    def last_finish_reason(self) -> str:
        return str(getattr(self._tls, "last_finish_reason", "") or "")

    @property
    def has_gemini_key(self) -> bool:
        with self._lock:
            return bool(str(self.gemini_api_key or "").strip())

    def invalidate_status_caches(self) -> None:
        with self._lock:
            fp = _api_key_fingerprint(self.gemini_api_key)
            self._thinking_support_cache.clear()
            self._gemini_models_cache = (0.0, "", False, [], None)
        if fp:
            with _SHARED_CACHE_LOCK:
                _SHARED_MODELS_CACHE.pop(fp, None)
                _SHARED_THINKING_CACHE.pop(fp, None)

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def configure_from_settings(self, settings: dict[str, Any]) -> None:
        self.configure(
            default_think=bool(settings.get("thinking_mode", False)),
            default_thinking_level=str(settings.get("thinking_level") or "medium"),
            gemini_api_key=str(settings.get("gemini_api_key") or ""),
            ui_language=str(settings.get("ui_language") or DEFAULT_LANGUAGE),
        )

    def configure(
        self,
        default_think: Optional[bool] = None,
        default_thinking_level: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        ui_language: Optional[str] = None,
    ) -> None:
        with self._lock:
            if default_think is not None:
                self.default_think = bool(default_think)
            if default_thinking_level in THINKING_LEVELS:
                self.default_thinking_level = str(default_thinking_level)
            if ui_language is not None:
                self.ui_language = normalize_lang(ui_language)
            if gemini_api_key is not None:
                clean_k = str(gemini_api_key).strip()
                if clean_k != self.gemini_api_key:
                    self.gemini_api_key = clean_k
                    self._gemini_models_cache = (0.0, "", False, [], None)

    def _ui_lang(self) -> str:
        with self._lock:
            return self.ui_language

    def _snapshot_config(self) -> tuple[str, bool, str]:
        with self._lock:
            return self.gemini_api_key.strip(), bool(self.default_think), str(self.default_thinking_level or "medium")

    def _redact(self, msg: Any, key_override: str | None = None) -> str:
        k = key_override if key_override is not None else self._snapshot_config()[0]
        return redact_secrets(str(msg or ""), secrets=(k,))

    def supports_thinking(self, model_name: str, timeout: float = 2.0) -> bool:
        _ = timeout
        g_id = strip_gemini_prefix(model_name).lower()
        if not g_id:
            return False
        with self._lock:
            if g_id in self._thinking_support_cache:
                return self._thinking_support_cache[g_id]
            fp = _api_key_fingerprint(self.gemini_api_key)
        if fp:
            with _SHARED_CACHE_LOCK:
                shared_t = _SHARED_THINKING_CACHE.get(fp)
                if shared_t and g_id in shared_t:
                    val = shared_t[g_id]
                    with self._lock:
                        self._thinking_support_cache[g_id] = val
                    return val
        ver = _parse_gemini_version(g_id)
        # Only Gemini 2.5+ models and unversioned *-latest aliases accept configurable thinkingConfig;
        # 2.0-thinking / 1.5 / 1.0 reject thinkingBudget
        is_modern_latest = g_id.endswith("-latest") and not any(old in g_id for old in ("1.0", "1.5", "2.0"))
        supported = ver >= 2.5 or is_modern_latest
        with self._lock:
            self._thinking_support_cache[g_id] = supported
        return supported

    def check_gemini_status(
        self,
        force_refresh: bool = False,
        timeout: float = 4.5,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self._check_stop(stop_event)
        with self._lock:
            key = self.gemini_api_key.strip()
            if not key:
                return {"online": False, "models": [], "error": None}
            now = time.time()
            fp = _api_key_fingerprint(key)
            c_ts, c_key, c_ok, c_models, c_err = self._gemini_models_cache
            if not force_refresh and c_key == key and (now - c_ts) < 120.0:
                return {"online": c_ok, "models": list(c_models), "error": c_err}
        if not force_refresh and fp:
            with _SHARED_CACHE_LOCK:
                shared_entry = _SHARED_MODELS_CACHE.get(fp)
                if shared_entry is not None:
                    s_ts, s_ok, s_models, s_err = shared_entry
                    if (now - s_ts) < 120.0:
                        with self._lock:
                            self._gemini_models_cache = (s_ts, key, s_ok, list(s_models), s_err)
                            shared_t = _SHARED_THINKING_CACHE.get(fp)
                            if shared_t:
                                self._thinking_support_cache.update(shared_t)
                        return {"online": s_ok, "models": list(s_models), "error": s_err}

        discovered: list[str] = []
        thinking_updates: dict[str, bool] = {}
        page_token = ""
        list_deadline = time.monotonic() + max(3.0, float(timeout)) + 2.0
        try:
            for _page in range(5):
                self._check_stop(stop_event)
                rem_page = list_deadline - time.monotonic()
                if rem_page <= 0.6:
                    break
                params: dict[str, Any] = {"pageSize": 100}
                if page_token:
                    params["pageToken"] = page_token
                get_kw: dict[str, Any] = {
                    "params": params,
                    "headers": {"x-goog-api-key": key},
                    "timeout": min(float(timeout), rem_page),
                    "require_https": True,
                    "allowed_hosts": GEMINI_ALLOWED_HOSTS,
                    "allow_redirects": False,
                }
                if stop_event is not None:
                    get_kw["stop_event"] = stop_event
                resp = self._session.get(f"{GEMINI_API_BASE}/models", **get_kw)
                self._check_stop(stop_event)
                if resp.status_code >= 400:
                    err_msg = self._redact(f"HTTP {resp.status_code}: {resp.text[:180]}", key_override=key)
                    with self._lock:
                        self._gemini_models_cache = (time.time(), key, False, [], err_msg)
                    return {"online": False, "models": [], "error": err_msg}
                try:
                    payload = resp.json()
                except Exception as exc:
                    err_msg = self._redact(f"Invalid JSON from Gemini API: {exc}", key_override=key)
                    with self._lock:
                        self._gemini_models_cache = (time.time(), key, False, [], err_msg)
                    return {"online": False, "models": [], "error": err_msg}
                if not isinstance(payload, dict):
                    err_msg = self._redact(
                        f"Unexpected JSON root from Gemini API ({type(payload).__name__})",
                        key_override=key,
                    )
                    with self._lock:
                        self._gemini_models_cache = (time.time(), key, False, [], err_msg)
                    return {"online": False, "models": [], "error": err_msg}

                for m in payload.get("models") or []:
                    if not isinstance(m, dict):
                        continue
                    name_raw = str(m.get("name") or "").replace("models/", "").strip()
                    methods = [str(x) for x in (m.get("supportedGenerationMethods") or [])]
                    low_n = name_raw.lower()
                    if (
                        "generateContent" in methods
                        and low_n.startswith("gemini-")
                        and not any(
                            x in low_n
                            for x in (
                                "embedding", "imagen", "veo", "aqa", "tts", "audio",
                                "vision-latest", "-image", "robotics", "computer-use", "live",
                            )
                        )
                    ):
                        prefixed = f"{GEMINI_PREFIX}{name_raw}"
                        if prefixed not in discovered:
                            discovered.append(prefixed)
                        if isinstance(m.get("thinking"), bool):
                            ver = _parse_gemini_version(name_raw)
                            thinking_updates[low_n] = bool(m["thinking"]) and (ver == 0.0 or ver >= 2.5)

                page_token = str(payload.get("nextPageToken") or "").strip()
                if not page_token:
                    break

            ordered: list[str] = []
            for std in DEFAULT_GEMINI_MODELS:
                p_std = f"{GEMINI_PREFIX}{std}"
                if p_std in discovered or not discovered:
                    ordered.append(p_std)
            for dm in discovered:
                if dm not in ordered:
                    ordered.append(dm)

            now_done = time.time()
            with self._lock:
                self._thinking_support_cache.update(thinking_updates)
                self._gemini_models_cache = (now_done, key, True, ordered, None)
            if fp:
                with _SHARED_CACHE_LOCK:
                    _SHARED_MODELS_CACHE[fp] = (now_done, True, list(ordered), None)
                    _SHARED_THINKING_CACHE.setdefault(fp, {}).update(thinking_updates)
            return {"online": True, "models": list(ordered), "error": None}
        except LLMRequestCancelledError:
            raise
        except Exception as exc:
            self._check_stop(stop_event)
            err_s = self._redact(exc, key_override=key)
            now_err = time.time()
            with self._lock:
                self._gemini_models_cache = (now_err, key, False, [], err_s)
            if fp:
                with _SHARED_CACHE_LOCK:
                    _SHARED_MODELS_CACHE[fp] = (now_err, False, [], err_s)
            return {"online": False, "models": [], "error": err_s}

    def check_status(
        self,
        timeout: float = 4.0,
        force_refresh: bool = False,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self._check_stop(stop_event)
        key, _, _ = self._snapshot_config()
        lang = self._ui_lang()
        missing_key_err = tr(
            lang,
            it="Chiave API mancante",
            en="API key missing",
            es="Falta la clave API",
            fr="Clé API manquante",
            de="API-Schlüssel fehlt",
        )
        gem_status = (
            self.check_gemini_status(
                force_refresh=force_refresh,
                timeout=min(max(timeout, 2.0), 5.0),
                stop_event=stop_event,
            )
            if key
            else {"online": False, "models": [], "error": missing_key_err}
        )
        gem_online = bool(gem_status.get("online"))
        gem_models: list[str] = list(gem_status.get("models") or [])
        embed_model_resolved = f"{GEMINI_PREFIX}gemini-embedding-001" if gem_online else "bm25_only"

        return {
            "online": gem_online,
            "gemini_online": gem_online,
            "chat_models": gem_models,
            "gemini_models": gem_models,
            "has_semantic_embed": gem_online,
            "embed_model_name": embed_model_resolved,
            "error": None if gem_online else gem_status.get("error"),
            "gemini_error": gem_status.get("error"),
        }

    def resolve_active_model(self, settings: dict[str, Any], status: dict[str, Any] | None = None) -> str:
        st = status if status is not None else self.check_status(timeout=2.5)
        chat_models = list(st.get("chat_models") or [])
        if not chat_models:
            return ""
        preferred = str(settings.get("selected_model") or "").strip()
        if preferred:
            norm_pref = f"{GEMINI_PREFIX}{strip_gemini_prefix(preferred)}"
            if norm_pref in chat_models:
                return norm_pref
        return chat_models[0]

    @staticmethod
    def _check_stop(stop_event: threading.Event | None) -> None:
        if stop_event is not None and stop_event.is_set():
            raise LLMRequestCancelledError("Google Gemini request cancelled.")

    @staticmethod
    def _sleep_interruptible(delay: float, stop_event: threading.Event | None) -> None:
        if delay <= 0:
            return
        if stop_event is not None:
            if stop_event.wait(delay):
                raise LLMRequestCancelledError("Google Gemini request cancelled.")
        else:
            time.sleep(delay)

    def embed_texts(
        self,
        texts: list[str],
        model: str = "gemini::gemini-embedding-001",
        batch_size: int = 32,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        timeout: float = 120.0,
        stop_event: threading.Event | None = None,
    ) -> list[list[float]]:
        self._check_stop(stop_event)
        if not texts:
            return []
        key, _, _ = self._snapshot_config()
        lang = self._ui_lang()
        if not key:
            raise RuntimeError(
                tr(
                    lang,
                    it="Chiave API Google Gemini mancante per l'indicizzazione semantica.",
                    en="Missing Google Gemini API key for semantic indexing.",
                    es="Falta la clave API de Google Gemini para la indexación semántica.",
                    fr="Clé API Google Gemini manquante pour l'indexation sémantique.",
                    de="Fehlender Google Gemini API-Schlüssel für die semantische Indizierung.",
                )
            )
        all_vectors: list[list[float]] = []
        total = len(texts)
        chosen = validate_gemini_model_id(model or "gemini-embedding-001", allow_embedding=True)
        expected_dim = 768
        auth_headers = {"x-goog-api-key": key}
        t_val = max(3.0, float(timeout))
        overall_deadline = time.monotonic() + t_val
        max_attempts = 4

        for start in range(0, total, batch_size):
            self._check_stop(stop_event)
            batch = texts[start : start + batch_size]
            resp = None
            for attempt in range(max_attempts):
                self._check_stop(stop_event)
                rem = overall_deadline - time.monotonic()
                if rem <= 1.0:
                    raise RuntimeError(
                        tr(
                            lang,
                            it="Tempo massimo superato per la richiesta Gemini Embeddings.",
                            en="Gemini Embeddings request deadline exceeded.",
                            es="Tiempo máximo superado para la solicitud de Gemini Embeddings.",
                            fr="Délai dépassé pour la requête Gemini Embeddings.",
                            de="Zeitüberschreitung bei der Gemini-Embeddings-Anfrage.",
                        )
                    )
                reqs = [
                    {
                        "model": f"models/{chosen}",
                        "content": {"parts": [{"text": t[:6000]}]},
                        **(
                            {"outputDimensionality": expected_dim}
                            if chosen == "gemini-embedding-001"
                            else {}
                        ),
                    }
                    for t in batch
                ]
                post_kw: dict[str, Any] = {
                    "headers": auth_headers,
                    "json": {"requests": reqs},
                    "timeout": min(t_val, rem),
                    "require_https": True,
                    "allowed_hosts": GEMINI_ALLOWED_HOSTS,
                    "allow_redirects": False,
                }
                if stop_event is not None:
                    post_kw["stop_event"] = stop_event
                try:
                    resp = self._session.post(
                        f"{GEMINI_API_BASE}/models/{chosen}:batchEmbedContents",
                        **post_kw,
                    )
                except HttpConnectionError as exc:
                    self._check_stop(stop_event)
                    if getattr(self._session, "_closed", False):
                        raise HttpConnectionError(self._redact(exc, key_override=key)) from exc
                    if attempt < max_attempts - 1:
                        delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                        rem_after = overall_deadline - time.monotonic()
                        if rem_after > delay + 1.5:
                            self._sleep_interruptible(delay, stop_event)
                            continue
                    raise HttpConnectionError(self._redact(exc, key_override=key)) from exc
                except Exception as exc:
                    self._check_stop(stop_event)
                    raise RuntimeError(self._redact(exc, key_override=key)) from exc

                if resp.status_code in (429, 500, 503, 504) and attempt < max_attempts - 1:
                    retry_after = _parse_retry_after(resp)
                    delay = retry_after if retry_after is not None else (0.5 * (2**attempt) + random.uniform(0.0, 0.25))
                    rem_after = overall_deadline - time.monotonic()
                    if rem_after > delay + 1.0:
                        self._sleep_interruptible(delay, stop_event)
                        continue
                break

            assert resp is not None
            if resp.status_code >= 400:
                raise RuntimeError(
                    self._redact(f"Gemini Embeddings error ({resp.status_code}): {resp.text[:240]}", key_override=key)
                )
            try:
                data = resp.json()
            except Exception as exc:
                raise RuntimeError(self._redact(f"Invalid JSON from Gemini Embeddings: {exc}", key_override=key)) from exc
            if not isinstance(data, dict):
                raise RuntimeError(
                    self._redact(
                        f"Invalid JSON root from Gemini Embeddings ({type(data).__name__}).",
                        key_override=key,
                    )
                )

            embs = data.get("embeddings") or []
            if len(embs) != len(batch):
                raise RuntimeError("Gemini Embeddings returned an unexpected vector count.")
            for emb_obj in embs:
                if not isinstance(emb_obj, dict):
                    raise RuntimeError("Gemini Embeddings returned an invalid vector entry.")
                vals = [float(x) for x in (emb_obj.get("values") or [])]
                if len(vals) != expected_dim:
                    raise RuntimeError(
                        f"Gemini Embeddings returned unexpected vector dimension {len(vals)} (expected {expected_dim})."
                    )
                all_vectors.append(vals)
            if progress_callback:
                progress_callback(min(start + len(batch), total), total)
        return _l2_normalize_vectors(all_vectors)

    def resolve_fast_vision_model(self, active_model: str = "") -> str:
        """Select the fastest available Gemini Flash-Lite multimodal model for thumbnail vision reranking."""
        with self._lock:
            cached_models = list(self._gemini_models_cache[3])
            fp = _api_key_fingerprint(self.gemini_api_key)
        if not cached_models and fp:
            with _SHARED_CACHE_LOCK:
                shared_entry = _SHARED_MODELS_CACHE.get(fp)
                if shared_entry is not None and shared_entry[1] and shared_entry[2]:
                    cached_models = list(shared_entry[2])
        if cached_models:
            for pref in ("gemini::gemini-2.5-flash-lite", "gemini::gemini-flash-lite-latest", "gemini::gemini-2.0-flash-lite"):
                if pref in cached_models:
                    return pref
            for m in cached_models:
                if "flash-lite" in m.lower():
                    return m
            for m in cached_models:
                if "flash" in m.lower():
                    return m
        clean_active = strip_gemini_prefix(active_model)
        if clean_active and "flash-lite" in clean_active.lower():
            return f"gemini::{clean_active}"
        return "gemini::gemini-2.5-flash-lite"

    def _call_gemini(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.25,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        use_google_search: bool = False,
        think: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        timeout: int = 90,
        max_output_tokens: Optional[int] = None,
        extra_user_parts: list[dict[str, Any]] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, list[dict[str, str]]]:
        self._check_stop(stop_event)
        self._tls.last_finish_reason = ""
        key, def_think, def_lvl = self._snapshot_config()
        lang = self._ui_lang()
        if not key:
            raise RuntimeError(
                tr(
                    lang,
                    it="Chiave API Google Gemini non configurata nelle Impostazioni.",
                    en="Google Gemini API key not configured in Settings.",
                    es="La clave API de Google Gemini no está configurada en Ajustes.",
                    fr="Clé API Google Gemini non configurée dans Paramètres.",
                    de="Google Gemini API-Schlüssel ist nicht in den Einstellungen konfiguriert.",
                )
            )
        gem_model = validate_gemini_model_id(model_id or DEFAULT_GEMINI_MODELS[0])
        ver = _parse_gemini_version(gem_model)

        sys_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role") or "user").lower()
            text = str(msg.get("content") or "").strip()
            if not text:
                continue
            if role == "system":
                sys_parts.append({"text": text})
                continue
            g_role = "model" if role == "assistant" else "user"
            # Coalesce consecutive turns with the same role (required by Gemini REST API)
            if contents and contents[-1]["role"] == g_role:
                contents[-1]["parts"].append({"text": text})
            else:
                contents.append({"role": g_role, "parts": [{"text": text}]})
        if not contents:
            contents.append({"role": "user", "parts": [{"text": "OK"}]})
        if extra_user_parts:
            if contents[-1]["role"] == "user":
                contents[-1]["parts"].extend(extra_user_parts)
            else:
                contents.append({"role": "user", "parts": list(extra_user_parts)})

        gen_cfg: dict[str, Any] = {"temperature": float(temperature)}
        if json_mode and not use_google_search:
            gen_cfg["responseMimeType"] = "application/json"
            if isinstance(response_schema, dict) and response_schema:
                gen_cfg["responseSchema"] = response_schema

        can_think = self.supports_thinking(gem_model)
        resolved_think = bool(def_think if think is None else think) and can_think
        lvl = str(thinking_level or def_lvl or "medium").lower()
        if lvl not in THINKING_LEVELS:
            lvl = "medium"

        thinking_headroom = 0
        if can_think:
            if ver >= 3.0:
                if resolved_think:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl}
                    thinking_headroom = max(1024, THINKING_LEVEL_BUDGETS_GEMINI[lvl])
                else:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "low" if "pro" in gem_model.lower() else "minimal"}
                    thinking_headroom = 512 if "pro" in gem_model.lower() else 0
            else:
                # Covers explicit Gemini 2.5+ AND unversioned thinking-capable aliases (e.g. gemini-flash-latest)
                if resolved_think:
                    budget = max(1024, THINKING_LEVEL_BUDGETS_GEMINI[lvl])
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}
                    thinking_headroom = budget
                else:
                    min_off = 128 if "pro" in gem_model.lower() else 0
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": min_off}
                    thinking_headroom = min_off

        if isinstance(max_output_tokens, int) and max_output_tokens >= 256:
            # Gemini 2.5+ counts thoughtsTokenCount + candidatesTokenCount together under maxOutputTokens
            gen_cfg["maxOutputTokens"] = min(65536, max_output_tokens + thinking_headroom)

        body: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        if use_google_search:
            body["tools"] = [{"google_search": {}}]

        url = f"{GEMINI_API_BASE}/models/{gem_model}:generateContent"
        auth_headers = {"x-goog-api-key": key}
        overall_deadline = time.monotonic() + max(10.0, float(timeout))

        def _post_with_400_fallbacks(req_body: dict[str, Any]) -> Any:
            resp_local = None
            transient_retries = 0
            for _attempt in range(6):
                self._check_stop(stop_event)
                remaining = overall_deadline - time.monotonic()
                if remaining <= 2.0:
                    raise RuntimeError(
                        tr(
                            lang,
                            it="Tempo massimo superato per la richiesta Google Gemini.",
                            en="Google Gemini request deadline exceeded.",
                            es="Tiempo máximo superado para la solicitud a Google Gemini.",
                            fr="Délai dépassé pour la requête Google Gemini.",
                            de="Zeitüberschreitung bei der Google-Gemini-Anfrage.",
                        )
                    )
                rem = min(float(timeout), remaining)
                post_kw: dict[str, Any] = {
                    "headers": auth_headers,
                    "json": req_body,
                    "timeout": rem,
                    "require_https": True,
                    "allowed_hosts": GEMINI_ALLOWED_HOSTS,
                    "allow_redirects": False,
                }
                if stop_event is not None:
                    post_kw["stop_event"] = stop_event
                try:
                    resp_local = self._session.post(url, **post_kw)
                except HttpConnectionError as exc:
                    self._check_stop(stop_event)
                    if getattr(self._session, "_closed", False):
                        raise HttpConnectionError(self._redact(exc, key_override=key)) from exc
                    if transient_retries < 2 and (overall_deadline - time.monotonic()) > 8.0:
                        transient_retries += 1
                        self._sleep_interruptible(1.0 * transient_retries, stop_event)
                        continue
                    raise HttpConnectionError(self._redact(exc, key_override=key)) from exc
                except Exception as exc:
                    self._check_stop(stop_event)
                    raise RuntimeError(self._redact(exc, key_override=key)) from exc

                if resp_local.status_code in (429, 500, 503, 504) and transient_retries < 2 and (overall_deadline - time.monotonic()) > 8.0:
                    transient_retries += 1
                    parsed_ra = _parse_retry_after(resp_local)
                    retry_after = min(4.0, max(0.5, parsed_ra)) if parsed_ra is not None else 0.0
                    delay = retry_after or (1.0 if transient_retries == 1 else 2.2)
                    if (overall_deadline - time.monotonic()) > delay + 4.0:
                        self._sleep_interruptible(delay, stop_event)
                        continue

                if resp_local.status_code != 400:
                    break
                err_low = resp_local.text.lower()
                mutated = False
                if "responseSchema" in req_body.get("generationConfig", {}) and any(
                    k in err_low
                    for k in (
                        "schema",
                        "responseschema",
                        "additionalproperties",
                        "nesting",
                        "controlled generation",
                        "constraint",
                    )
                ):
                    req_body["generationConfig"].pop("responseSchema", None)
                    mutated = True
                elif "responseMimeType" in req_body.get("generationConfig", {}) and any(
                    k in err_low for k in ("responsemimetype", "json mode", "mime type", "mimetype")
                ):
                    req_body["generationConfig"].pop("responseMimeType", None)
                    mutated = True
                elif "thinkingConfig" in req_body.get("generationConfig", {}) and any(
                    k in err_low for k in ("thinking", "budget", "level")
                ):
                    tc_cur = req_body["generationConfig"].get("thinkingConfig")
                    if isinstance(tc_cur, dict) and tc_cur.get("thinkingLevel") == "minimal":
                        req_body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low"}
                    else:
                        req_body["generationConfig"].pop("thinkingConfig", None)
                    mutated = True
                elif "tools" in req_body and any(
                    k in err_low for k in ("google_search", "tool", "search", "grounding")
                ):
                    req_body.pop("tools", None)
                    mutated = True
                if not mutated:
                    break
            return resp_local

        resp = _post_with_400_fallbacks(body)
        if resp.status_code >= 400:
            raise RuntimeError(
                self._redact(f"Google Gemini API error ({resp.status_code}): {resp.text[:320]}", key_override=key)
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise RuntimeError(
                self._redact(
                    tr(
                        lang,
                        it=f"JSON non valido dall'API Google Gemini: {exc}",
                        en=f"Invalid JSON from Google Gemini API: {exc}",
                        es=f"JSON no válido de la API de Google Gemini: {exc}",
                        fr=f"JSON invalide renvoyé par l'API Google Gemini : {exc}",
                        de=f"Ungültiges JSON von der Google-Gemini-API: {exc}",
                    ),
                    key_override=key,
                )
            ) from exc

        if not isinstance(data, dict):
            raise RuntimeError(
                self._redact(
                    tr(
                        lang,
                        it=f"Risposta JSON inattesa dall'API Google Gemini ({type(data).__name__}).",
                        en=f"Unexpected JSON root from Google Gemini API ({type(data).__name__}).",
                        es=f"Raíz JSON inesperada de la API de Google Gemini ({type(data).__name__}).",
                        fr=f"Racine JSON inattendue de l'API Google Gemini ({type(data).__name__}).",
                        de=f"Unerwartetes JSON-Root-Objekt von der Google-Gemini-API ({type(data).__name__}).",
                    ),
                    key_override=key,
                )
            )

        candidates = data.get("candidates") or []
        if not candidates:
            prompt_fb = data.get("promptFeedback") if isinstance(data.get("promptFeedback"), dict) else {}
            block_reason = str(prompt_fb.get("blockReason") or "").strip().upper()
            if block_reason:
                self._tls.last_finish_reason = block_reason
                raise RuntimeError(
                    tr(
                        lang,
                        it=f"Gemini ha bloccato la richiesta ({block_reason}). Riprova o riformula il quesito clinico.",
                        en=f"Gemini blocked the prompt ({block_reason}). Retry or rephrase the clinical request.",
                        es=f"Gemini bloqueó la solicitud ({block_reason}). Inténtalo de nuevo o reformula la consulta clínica.",
                        fr=f"Gemini a bloqué la requête ({block_reason}). Réessayez ou reformulez la demande clinique.",
                        de=f"Gemini hat die Anfrage blockiert ({block_reason}). Bitte erneut versuchen oder umformulieren.",
                    )
                )
            raise RuntimeError(
                tr(
                    lang,
                    it="Nessun candidato restituito dall'API Google Gemini. Riprova tra qualche istante.",
                    en="No candidate returned by Google Gemini API. Please retry in a moment.",
                    es="La API de Google Gemini no devolvió candidatos. Inténtalo de nuevo en unos instantes.",
                    fr="Aucun candidat renvoyé par l'API Google Gemini. Réessayez dans un instant.",
                    de="Kein Kandidat von der Google-Gemini-API zurückgegeben. Bitte kurz erneut versuchen.",
                )
            )
        first_cand = candidates[0] if isinstance(candidates[0], dict) else {}
        parts = ((first_cand.get("content") or {}).get("parts")) or []
        visible = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and not p.get("thought")]
        finish_reason = str(first_cand.get("finishReason") or "").upper()

        # If thinking tokens exhausted output leaving zero visible answer, retry once with minimal thinking budget
        if (
            not any(t.strip() for t in visible)
            and finish_reason not in ("SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST")
            and "thinkingConfig" in body.get("generationConfig", {})
            and (overall_deadline - time.monotonic()) > 6.0
        ):
            if ver >= 3.0:
                body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": "low" if "pro" in gem_model.lower() else "minimal"}
            elif can_think:
                body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 128 if "pro" in gem_model.lower() else 0}
            else:
                body["generationConfig"].pop("thinkingConfig", None)
            resp2 = _post_with_400_fallbacks(body)
            if resp2.status_code < 400:
                try:
                    data2 = resp2.json()
                    if isinstance(data2, dict):
                        cands2 = data2.get("candidates") or []
                        if cands2 and isinstance(cands2[0], dict):
                            first_cand = cands2[0]
                            finish_reason = str(first_cand.get("finishReason") or "").upper()
                            parts = ((first_cand.get("content") or {}).get("parts")) or []
                            visible = [str(p.get("text") or "") for p in parts if isinstance(p, dict) and not p.get("thought")]
                except Exception:
                    pass

        self._tls.last_finish_reason = finish_reason

        if not any(t.strip() for t in visible):
            if finish_reason in ("SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST"):
                raise RuntimeError(
                    tr(
                        lang,
                        it=f"Gemini ha bloccato la risposta ({finish_reason}). Riprova o riformula la richiesta clinica.",
                        en=f"Gemini blocked the response ({finish_reason}). Retry or rephrase the clinical prompt.",
                        es=f"Gemini bloqueó la respuesta ({finish_reason}). Inténtalo de nuevo o reformula la consulta clínica.",
                        fr=f"Gemini a bloqué la réponse ({finish_reason}). Réessayez ou reformulez la demande clinique.",
                        de=f"Gemini hat die Antwort blockiert ({finish_reason}). Bitte erneut versuchen oder umformulieren.",
                    )
                )
            reason_txt = finish_reason or tr(
                lang,
                it="budget token esaurito",
                en="token budget exhausted",
                es="presupuesto de tokens agotado",
                fr="budget de jetons épuisé",
                de="Token-Budget erschöpft",
            )
            raise RuntimeError(
                tr(
                    lang,
                    it=f"Gemini ha restituito una risposta vuota ({reason_txt}). Riprova o riduci il livello di ragionamento.",
                    en=f"Gemini returned an empty response ({reason_txt}). Retry or lower Thinking Level.",
                    es=f"Gemini devolvió una respuesta vacía ({reason_txt}). Inténtalo de nuevo o reduce el nivel de razonamiento.",
                    fr=f"Gemini a renvoyé une réponse vide ({reason_txt}). Réessayez ou réduisez le niveau de raisonnement.",
                    de=f"Gemini hat eine leere Antwort zurückgegeben ({reason_txt}). Bitte erneut versuchen oder Thinking-Level senken.",
                )
            )

        # Concatenate parts without injecting artificial mid-sentence newlines (Gemini API splits text chunks across parts)
        text_out = strip_thinking_blocks("".join(t for t in visible if t))
        if finish_reason == "MAX_TOKENS" and not json_mode:
            trunc_note = tr(
                lang,
                it="\n\n*[Risposta troncata per limite token — chiedi di continuare o riduci il livello di ragionamento.]*",
                en="\n\n*[Response truncated due to token limit — ask to continue or lower Thinking Level.]*",
                es="\n\n*[Respuesta truncada por límite de tokens — pide continuar o reduce el nivel de razonamiento.]*",
                fr="\n\n*[Réponse tronquée en raison de la limite de jetons — demandez la suite ou réduisez le niveau de raisonnement.]*",
                de="\n\n*[Antwort wegen Token-Limit abgeschnitten — bitte um Fortsetzung oder senke das Thinking-Level.]*",
            )
            text_out = f"{text_out}{trunc_note}"
        used_search = bool("tools" in body and use_google_search)
        grounded_sources = _extract_grounding_sources(first_cand, raw_text=text_out) if used_search else []
        return text_out, grounded_sources

    def chat_with_search(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        think: Optional[bool] = False,
        thinking_level: Optional[str] = None,
        timeout: int = 45,
        max_output_tokens: Optional[int] = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[str, list[dict[str, str]]]:
        """Run Gemini with native Google Search Grounding and return `(answer_text, verified_web_sources)`."""
        return self._call_gemini(
            model_id=model,
            messages=messages,
            temperature=temperature,
            json_mode=False,
            use_google_search=True,
            think=think,
            thinking_level=thinking_level,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            stop_event=stop_event,
        )

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.25,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        use_google_search: bool = False,
        think: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        timeout: int = 90,
        max_output_tokens: Optional[int] = None,
        stop_event: threading.Event | None = None,
    ) -> str:
        text_out, _sources = self._call_gemini(
            model_id=model,
            messages=messages,
            temperature=temperature,
            json_mode=json_mode,
            response_schema=response_schema,
            use_google_search=use_google_search,
            think=think,
            thinking_level=thinking_level,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            stop_event=stop_event,
        )
        return text_out

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        think: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        response_schema: dict[str, Any] | None = None,
        timeout: int = 90,
        max_output_tokens: Optional[int] = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        self._check_stop(stop_event)
        t0 = time.monotonic()
        raw = self.chat(
            model=model,
            messages=messages,
            temperature=temperature,
            json_mode=True,
            response_schema=response_schema,
            think=think,
            thinking_level=thinking_level,
            timeout=timeout,
            max_output_tokens=max_output_tokens,
            stop_event=stop_event,
        )
        try:
            return extract_json_safely(raw)
        except ValueError:
            self._check_stop(stop_event)
            remaining = float(timeout) - (time.monotonic() - t0)
            if remaining < 5.0:
                raise
            rem_repair = min(32, max(5, int(remaining)))
            raw_snip = raw or "(empty)"
            if len(raw_snip) > 1800:
                raw_snip = raw_snip[:1200] + "\n...[truncated]...\n" + raw_snip[-400:]
            repair_messages = messages + [
                {"role": "assistant", "content": raw_snip},
                {
                    "role": "user",
                    "content": (
                        "The previous response was not a valid complete JSON object. "
                        "Return ONLY the valid, complete, concise JSON object properly closed with '}'."
                    ),
                },
            ]
            repaired_raw = self.chat(
                model=model,
                messages=repair_messages,
                temperature=0.1,
                json_mode=True,
                response_schema=response_schema,
                think=False,
                timeout=rem_repair,
                max_output_tokens=max_output_tokens,
                stop_event=stop_event,
            )
            return extract_json_safely(repaired_raw)

    def chat_vision_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images: list[tuple[str, bytes]],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        timeout: int = 16,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run fast multimodal vision JSON curation (e.g. Gemini Flash-Lite thumbnail reranking)."""
        self._check_stop(stop_event)
        img_parts: list[dict[str, Any]] = []
        for idx, (mime, raw_bytes) in enumerate(images[:4]):
            if not raw_bytes or len(raw_bytes) > 1_500_000:
                continue
            img_parts.append({"text": f"[CANDIDATE IMAGE #{idx}]"})
            img_parts.append(
                {
                    "inlineData": {
                        "mimeType": mime or "image/jpeg",
                        "data": base64.b64encode(raw_bytes).decode("ascii"),
                    }
                }
            )
        if not img_parts:
            return {}
        raw, _ = self._call_gemini(
            model_id=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            json_mode=True,
            response_schema=response_schema,
            use_google_search=False,
            think=False,
            timeout=timeout,
            extra_user_parts=img_parts,
            stop_event=stop_event,
        )
        return extract_json_safely(raw)
