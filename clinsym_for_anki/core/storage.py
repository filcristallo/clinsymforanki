"""
Local persistence for ClinSym for Anki inside `user_files/` (preserved across Anki add-on updates)
with seamless synchronization of non-secret preferences to Anki's `mw.addonManager`.
- Secrets (`gemini_api_key`) are stored exclusively in `user_files/settings.json` with atomic `0600` permissions
  and are NEVER written to Anki's world-readable `meta.json`.
- Session cache is strictly bounded to the last `MAX_STORED_SESSIONS` (10) sessions on disk and in history.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any

from .i18n import normalize_lang, normalize_question_lang
from .logging_utils import log_exception


ADDON_ROOT = Path(__file__).resolve().parent.parent
_EXT_USER_DIR = os.environ.get("CLINSYM_ANKI_USER_DIR", "").strip()
USER_FILES_DIR = (
    Path(_EXT_USER_DIR).expanduser()
    if _EXT_USER_DIR
    else (ADDON_ROOT / "user_files")
)

SETTINGS_FILE = USER_FILES_DIR / "settings.json"
SESSIONS_DIR = USER_FILES_DIR / "sessions"
HISTORY_FILE = USER_FILES_DIR / "session_history.json"
MEDIA_CACHE_DIR = USER_FILES_DIR / "open_media_cache"
RAG_CACHE_DIR = USER_FILES_DIR / "rag_cache"

MAX_STORED_SESSIONS = 10

_IO_LOCK = threading.RLock()
_DOC_HASH_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")


DEFAULT_SETTINGS: dict[str, Any] = {
    "ui_language": "auto",
    "question_language": "auto",
    "theme_mode": "auto",
    "ui_scale": "normal",
    "gemini_api_key": "",
    "selected_model": "",
    "gemini_web_search_enabled": True,
    "thinking_mode": False,
    "thinking_level": "medium",
    "guideline_profile": "auto",
    "guideline_conflict_mode": "local_priority",
    "default_source_mode": "hybrid",
    "default_difficulty": "Intermedio",
    "default_question_type": "mixed",
    "default_card_filter": "all",
    "exclude_suspended": True,
    "default_sampling_strategy": "spread",
    "open_access_media_enabled": True,
    "browser_toolbar_button": True,
    "browser_shortcut": "Ctrl+Shift+K",
    "active_doc_hashes": [],
}


def ensure_user_dirs() -> None:
    for d in (
        USER_FILES_DIR,
        SESSIONS_DIR,
        MEDIA_CACHE_DIR,
        RAG_CACHE_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def atomic_write_bytes(target: Path, data: bytes, *, mode: int | None = None) -> None:
    """Atomically write `data` to `target` via a unique temp file in the same directory."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        if mode is not None and os.name == "posix":
            fd, raw_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
            tmp_path = Path(raw_name)
            fd_owned = True
            try:
                os.fchmod(fd, mode)
                fh = os.fdopen(fd, "wb")
                fd_owned = False
                with fh:
                    fh.write(data)
            except Exception:
                if fd_owned:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                raise
        else:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{target.name}.",
                suffix=".tmp",
                dir=str(target.parent),
                delete=False,
            ) as tf:
                tmp_path = Path(tf.name)
                tf.write(data)
            if mode is not None:
                try:
                    os.chmod(tmp_path, mode)
                except OSError:
                    pass
        os.replace(str(tmp_path), str(target))
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def atomic_write_text(target: Path, text: str, *, mode: int | None = None) -> None:
    atomic_write_bytes(target, text.encode("utf-8"), mode=mode)


def _get_anki_addon_manager() -> tuple[Any, str] | tuple[None, str]:
    try:
        from aqt import mw  # type: ignore

        if mw is not None and getattr(mw, "addonManager", None) is not None:
            am = mw.addonManager
            pkg = ""
            if hasattr(am, "addonFromModule"):
                try:
                    pkg = str(am.addonFromModule(__name__.split(".")[0]) or "")
                except Exception:
                    pkg = ""
            if not pkg:
                pkg = ADDON_ROOT.name
            return am, pkg
    except Exception:
        pass
    return None, ""


def detect_default_anki_language() -> str:
    """Detect Anki's current UI language on first launch; fallback to English (`en`) internationally."""
    raw = ""
    try:
        import anki.lang as _anki_lang  # type: ignore

        raw = str(getattr(_anki_lang, "current_lang", "") or "").strip()
    except Exception:
        raw = ""
    if raw:
        prefix = raw.replace("-", "_").split("_")[0].strip().lower()
        if prefix in ("it", "en", "es", "fr", "de"):
            return prefix
    return "en"


def _default_guideline_profile_for_lang(lang: str) -> str:
    return "it_eu" if lang == "it" else "intl_who"


def _migrate_legacy_keys(cfg: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy config keys (`language` -> `ui_language`) on a single layer before dict merge."""
    d = dict(cfg)
    if "ui_language" not in d and "language" in d and str(d.get("language") or "").strip():
        d["ui_language"] = d["language"]
    return d


def _sanitize_settings(raw: dict[str, Any]) -> dict[str, Any]:
    src = dict(raw or {})
    out = dict(DEFAULT_SETTINGS)

    # Seamless legacy migration (`language` -> `ui_language`, `unsuspended` -> `all` + `exclude_suspended=True`)
    raw_legacy_lang = str(src.get("language") or "").strip().lower()
    raw_ui_before = str(src.get("ui_language") or "").strip().lower()
    if raw_legacy_lang and raw_legacy_lang != "auto" and raw_ui_before in ("", "auto"):
        src["ui_language"] = raw_legacy_lang
    elif "ui_language" not in src and "language" in src:
        src["ui_language"] = src["language"]
    if str(src.get("default_card_filter") or "").strip().lower() == "unsuspended":
        src["default_card_filter"] = "all"
        src.setdefault("exclude_suspended", True)

    for k, v in src.items():
        if k in DEFAULT_SETTINGS:
            out[k] = v

    raw_ui_lang = str(out.get("ui_language") or "").strip().lower()
    if not raw_ui_lang or raw_ui_lang == "auto":
        out["ui_language"] = detect_default_anki_language()
    else:
        out["ui_language"] = normalize_lang(raw_ui_lang)
    out["question_language"] = normalize_question_lang(out.get("question_language", "auto"))

    if out["theme_mode"] not in ("auto", "light", "dark"):
        out["theme_mode"] = "auto"
    if out["ui_scale"] not in ("compact", "normal", "large", "xlarge"):
        out["ui_scale"] = "normal"
    if out["thinking_level"] not in ("low", "medium", "high"):
        out["thinking_level"] = "medium"
    if out["guideline_profile"] not in ("it_eu", "us_msd", "uk_nice", "intl_who"):
        out["guideline_profile"] = _default_guideline_profile_for_lang(out["ui_language"])
    if out["guideline_conflict_mode"] not in ("local_priority", "active_comparison"):
        out["guideline_conflict_mode"] = "local_priority"
    if out["default_source_mode"] not in ("hybrid", "cards_only", "cards_rag"):
        out["default_source_mode"] = "hybrid"
    if out["default_difficulty"] not in ("Principiante", "Intermedio", "Esperto"):
        out["default_difficulty"] = "Intermedio"
    if out["default_question_type"] not in ("mixed", "diagnosis", "workup", "therapy", "mechanism"):
        out["default_question_type"] = "mixed"
    if out["default_card_filter"] not in ("all", "lapsed", "new_learning", "mature"):
        out["default_card_filter"] = "all"
    if out["default_sampling_strategy"] not in ("spread", "lapses_first", "random", "order"):
        out["default_sampling_strategy"] = "spread"

    out["exclude_suspended"] = bool(out["exclude_suspended"])
    out["gemini_web_search_enabled"] = bool(out["gemini_web_search_enabled"])
    out["thinking_mode"] = bool(out["thinking_mode"])
    out["open_access_media_enabled"] = bool(out["open_access_media_enabled"])
    out["browser_toolbar_button"] = bool(out["browser_toolbar_button"])
    out["gemini_api_key"] = str(out["gemini_api_key"] or "").strip()

    # Keep only valid Gemini model IDs (normalize models/ prefix and lowercase gemini::)
    raw_model = str(out["selected_model"] or "").strip()
    low_m = raw_model.lower()
    if low_m.startswith("gemini::"):
        clean_m = raw_model[len("gemini::") :].strip()
        if clean_m.lower().startswith("models/"):
            clean_m = clean_m[len("models/") :].strip()
        out["selected_model"] = f"gemini::{clean_m}" if clean_m.lower().startswith("gemini-") else ""
    elif low_m.startswith("models/gemini-"):
        out["selected_model"] = f"gemini::{raw_model[len('models/'):].strip()}"
    elif low_m.startswith("gemini-"):
        out["selected_model"] = f"gemini::{raw_model}"
    else:
        out["selected_model"] = ""

    out["browser_shortcut"] = str(out["browser_shortcut"] or "Ctrl+Shift+K").strip() or "Ctrl+Shift+K"
    if not isinstance(out["active_doc_hashes"], list):
        out["active_doc_hashes"] = []
    out["active_doc_hashes"] = [
        str(h).strip()
        for h in out["active_doc_hashes"]
        if _DOC_HASH_RE.fullmatch(str(h).strip())
    ]
    return out


def load_settings() -> dict[str, Any]:
    with _IO_LOCK:
        ensure_user_dirs()
        merged = dict(DEFAULT_SETTINGS)

        cfg_json = ADDON_ROOT / "config.json"
        if cfg_json.is_file():
            try:
                data = json.loads(cfg_json.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
            except Exception as exc:
                log_exception("storage.load_settings.config_json", exc)

        am, pkg = _get_anki_addon_manager()
        if am is not None and pkg:
            try:
                anki_cfg = am.getConfig(pkg)
                if isinstance(anki_cfg, dict):
                    merged.update(_migrate_legacy_keys(anki_cfg))
            except Exception as exc:
                log_exception("storage.load_settings.anki_config", exc)

        if SETTINGS_FILE.is_file():
            try:
                uf_cfg = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                if isinstance(uf_cfg, dict):
                    merged.update(_migrate_legacy_keys(uf_cfg))
                else:
                    raise ValueError(f"Expected dict in settings.json, got {type(uf_cfg).__name__}")
            except Exception as exc:
                try:
                    bak_path = SETTINGS_FILE.with_name(f"{SETTINGS_FILE.name}.corrupt.bak")
                    atomic_write_bytes(bak_path, SETTINGS_FILE.read_bytes(), mode=0o600)
                except OSError:
                    pass
                log_exception("storage.load_settings.settings_file", exc)

        return _sanitize_settings(merged)


def save_settings(settings: dict[str, Any]) -> dict[str, Any]:
    with _IO_LOCK:
        ensure_user_dirs()
        clean = _sanitize_settings(settings)

        atomic_write_text(
            SETTINGS_FILE,
            json.dumps(clean, ensure_ascii=False, indent=2),
            mode=0o600,
        )

        # Sync non-secret preferences to Anki's addonManager (NEVER write API keys into meta.json)
        am, pkg = _get_anki_addon_manager()
        if am is not None and pkg:
            try:
                meta_safe = dict(clean)
                meta_safe["gemini_api_key"] = ""
                am.writeConfig(pkg, meta_safe)
            except Exception as exc:
                log_exception("storage.save_settings.anki_write_config", exc)
        return clean


def get_directory_size_bytes(target_path: Path) -> int:
    if not target_path.exists():
        return 0
    if target_path.is_file():
        try:
            return int(target_path.stat().st_size)
        except OSError:
            return 0
    total = 0
    try:
        for entry in target_path.rglob("*"):
            if entry.is_file():
                try:
                    total += int(entry.stat().st_size)
                except OSError:
                    continue
    except OSError:
        pass
    return total


def format_bytes_human(num_bytes: int) -> str:
    b = max(0, int(num_bytes))
    if b < 1024:
        return f"{b} B"
    if b < 1024 * 1024:
        return f"{b / 1024.0:.1f} KB"
    if b < 1024 * 1024 * 1024:
        return f"{b / (1024.0 * 1024.0):.2f} MB"
    return f"{b / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def _json_safe(val: Any) -> Any:
    if isinstance(val, (bytes, bytearray)):
        return None
    if isinstance(val, float):
        import math as _math

        return val if _math.isfinite(val) else None
    if isinstance(val, set):
        return [_json_safe(x) for x in val]
    if isinstance(val, list):
        return [_json_safe(x) for x in val]
    if isinstance(val, tuple):
        return [_json_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items() if not isinstance(v, (bytes, bytearray))}
    return val


def _sanitize_session_id(session_id: str) -> str:
    return "".join(c for c in str(session_id or "") if c.isalnum() or c in ("_", "-"))[:64]


def session_snapshot_exists(session_id: str) -> bool:
    with _IO_LOCK:
        safe_id = _sanitize_session_id(session_id)
        if not safe_id:
            return False
        return (SESSIONS_DIR / f"{safe_id}.json").is_file()


def session_pool_exists(session_id: str) -> bool:
    with _IO_LOCK:
        safe_id = _sanitize_session_id(session_id)
        if not safe_id:
            return False
        return (SESSIONS_DIR / f"{safe_id}.pool").is_file()


def _prune_session_files(keep_ids: set[str]) -> None:
    """Delete any session JSON/pool file on disk not in `keep_ids`, enforcing the last-10-sessions bound."""
    clean_keep = {_sanitize_session_id(k) for k in keep_ids if _sanitize_session_id(k)}
    try:
        if not SESSIONS_DIR.is_dir():
            return
        for pattern in ("*.json", "*.pool"):
            for fp in SESSIONS_DIR.glob(pattern):
                if fp.stem not in clean_keep:
                    try:
                        fp.unlink(missing_ok=True)
                    except OSError:
                        pass
    except Exception:
        pass


def _safe_int_val(val: Any, default: int = 0) -> int:
    try:
        return int(val) if val is not None and not isinstance(val, bool) else default
    except (ValueError, TypeError):
        return default


def _safe_float_val(val: Any, default: float = 0.0) -> float:
    import math as _math

    try:
        f = float(val) if val is not None and not isinstance(val, bool) else default
        return f if _math.isfinite(f) else default
    except (ValueError, TypeError):
        return default


def _build_history_entry_from_snapshot(session_id: str, data: dict[str, Any], updated_at: float | None = None) -> dict[str, Any]:
    meta = data.get("summary_meta") if isinstance(data.get("summary_meta"), dict) else {}
    q_params = data.get("quiz_params") if isinstance(data.get("quiz_params"), dict) else {}
    now_ts = _safe_float_val(updated_at, time.time()) if updated_at is not None else time.time()
    created_ts = _safe_float_val(data.get("created_at"), now_ts)
    items_raw = data.get("items")
    items_len = len(items_raw) if isinstance(items_raw, list) else 0
    return {
        "session_id": _sanitize_session_id(session_id),
        "title": str(data.get("title") or "Sessione ClinSym"),
        "created_at": created_ts,
        "updated_at": now_ts,
        "difficulty": str(q_params.get("difficulty") or data.get("difficulty") or "Intermedio"),
        "total_questions": _safe_int_val(data.get("total_questions"), items_len) or items_len,
        "answered_count": _safe_int_val(meta.get("answered_count"), 0),
        "correct_count": _safe_int_val(meta.get("correct_count"), 0),
        "wrong_count": _safe_int_val(meta.get("wrong_count"), 0),
        "revealed_count": _safe_int_val(meta.get("revealed_count"), 0),
        "accuracy_pct": _safe_float_val(meta.get("accuracy_pct"), 0.0),
        "completed": bool(data.get("completed", False)),
        "source_cards_count": _safe_int_val(data.get("source_cards_count"), 0),
    }


def _rebuild_history_from_disk() -> list[dict[str, Any]]:
    """Recover session history from valid snapshot JSONs on disk if `session_history.json` is missing or corrupt."""
    recovered: list[dict[str, Any]] = []
    if not SESSIONS_DIR.is_dir():
        return recovered
    for fp in SESSIONS_DIR.glob("*.json"):
        sid = _sanitize_session_id(fp.stem)
        if not sid or sid != fp.stem:
            continue
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            mtime = float(fp.stat().st_mtime)
            recovered.append(_build_history_entry_from_snapshot(sid, raw, updated_at=mtime))
        except Exception:
            continue
    recovered.sort(key=lambda e: (float(e.get("updated_at") or 0.0), float(e.get("created_at") or 0.0)), reverse=True)
    kept = recovered[:MAX_STORED_SESSIONS]
    _write_history_index(kept)
    _prune_session_files({str(h["session_id"]) for h in kept})
    return kept


def save_session_snapshot(session_id: str, data: dict[str, Any], *, write_pool: bool = True) -> None:
    with _IO_LOCK:
        ensure_user_dirs()
        safe_id = _sanitize_session_id(session_id)
        if not safe_id:
            return
        path = SESSIONS_DIR / f"{safe_id}.json"
        pool_path = SESSIONS_DIR / f"{safe_id}.pool"
        payload = dict(data)
        pool_cards = payload.pop("pool_cards", None)
        if isinstance(pool_cards, list) and pool_cards:
            payload["pool_external"] = True
            if write_pool or not pool_path.is_file():
                atomic_write_text(
                    pool_path,
                    json.dumps(_json_safe(pool_cards), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                )
        elif payload.get("pool_external") and pool_path.is_file():
            payload["pool_external"] = True
        atomic_write_text(
            path,
            json.dumps(_json_safe(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        )
        _update_history_index(safe_id, payload)


def load_session_snapshot(session_id: str) -> dict[str, Any] | None:
    with _IO_LOCK:
        ensure_user_dirs()
        safe_id = _sanitize_session_id(session_id)
        if not safe_id:
            return None
        path = SESSIONS_DIR / f"{safe_id}.json"
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            pool_path = SESSIONS_DIR / f"{safe_id}.pool"
            if (raw.get("pool_external") or "pool_cards" not in raw) and pool_path.is_file():
                try:
                    pool_raw = json.loads(pool_path.read_text(encoding="utf-8"))
                    if isinstance(pool_raw, list):
                        raw["pool_cards"] = pool_raw
                except Exception:
                    pass
            return raw
        except Exception:
            return None


def _load_session_history_unlocked(*, prune_orphans: bool = False) -> list[dict[str, Any]]:
    ensure_user_dirs()
    if not HISTORY_FILE.is_file():
        return _rebuild_history_from_disk()
    try:
        raw = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return _rebuild_history_from_disk()
        clean: list[dict[str, Any]] = []
        seen: set[str] = set()
        dirty = False
        for x in raw:
            if not isinstance(x, dict):
                dirty = True
                continue
            sid = _sanitize_session_id(str(x.get("session_id") or ""))
            snap_file = (SESSIONS_DIR / f"{sid}.json") if sid else None
            if not sid or sid in seen or snap_file is None:
                dirty = True
                continue
            try:
                st = snap_file.stat()
            except FileNotFoundError:
                dirty = True
                continue
            except OSError:
                # Transient OS/antivirus lock or permission error: NEVER unlink or drop the session entry
                st = None
            if st is not None and st.st_size <= 0:
                dirty = True
                continue
            seen.add(sid)
            if sid != x.get("session_id"):
                x = dict(x)
                x["session_id"] = sid
                dirty = True
            clean.append(x)
        if len(clean) > MAX_STORED_SESSIONS:
            clean = clean[:MAX_STORED_SESSIONS]
            dirty = True
        keep_ids = {str(h["session_id"]) for h in clean}
        if dirty:
            _write_history_index(clean)
        if prune_orphans:
            _prune_session_files(keep_ids)
        return clean
    except Exception:
        return _rebuild_history_from_disk()


def delete_session_snapshot(session_id: str) -> None:
    with _IO_LOCK:
        ensure_user_dirs()
        safe_id = _sanitize_session_id(session_id)
        if not safe_id:
            return
        for ext in (".json", ".pool"):
            path = SESSIONS_DIR / f"{safe_id}{ext}"
            if path.exists():
                path.unlink(missing_ok=True)
        hist = _load_session_history_unlocked(prune_orphans=False)
        hist = [h for h in hist if _sanitize_session_id(str(h.get("session_id") or "")) != safe_id]
        kept = hist[:MAX_STORED_SESSIONS]
        _write_history_index(kept)
        _prune_session_files({str(h.get("session_id") or "") for h in kept})


def _update_history_index(session_id: str, data: dict[str, Any]) -> None:
    safe_id = _sanitize_session_id(session_id)
    if not safe_id:
        return
    # Do NOT prune before inserting the newly written `safe_id`, otherwise the fresh snapshot would be deleted!
    hist = _load_session_history_unlocked(prune_orphans=False)
    entry = _build_history_entry_from_snapshot(safe_id, data, updated_at=time.time())
    hist = [h for h in hist if _sanitize_session_id(str(h.get("session_id") or "")) != safe_id]
    hist.insert(0, entry)
    kept = hist[:MAX_STORED_SESSIONS]
    _write_history_index(kept)
    _prune_session_files({str(h.get("session_id") or "") for h in kept})


def _write_history_index(entries: list[dict[str, Any]]) -> None:
    ensure_user_dirs()
    atomic_write_text(HISTORY_FILE, json.dumps(_json_safe(entries), ensure_ascii=False, indent=2, allow_nan=False))


def load_session_history() -> list[dict[str, Any]]:
    with _IO_LOCK:
        return _load_session_history_unlocked(prune_orphans=False)


def clear_all_sessions() -> None:
    with _IO_LOCK:
        if SESSIONS_DIR.exists():
            shutil.rmtree(SESSIONS_DIR, ignore_errors=True)
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink(missing_ok=True)
        ensure_user_dirs()
