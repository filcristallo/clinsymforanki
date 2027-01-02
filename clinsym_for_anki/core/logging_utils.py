"""
Redacted rotating file logger for ClinSym for Anki (`user_files/clinsym.log`).
- Zero external dependencies (Python stdlib `logging.handlers.RotatingFileHandler`).
- Every message and formatted traceback is passed through `redact_secrets()` before writing.
- Re-binds cleanly if `storage.USER_FILES_DIR` changes (e.g. during isolated tests) and closes
  file handlers via `atexit` so zero `ResourceWarning`s occur.
"""

from __future__ import annotations

import atexit
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import threading
import traceback
from typing import Any

from .http_client import redact_secrets


_LOG_LOCK = threading.RLock()
_LOGGER_NAME = "clinsym"
_CURRENT_LOG_PATH: Path | None = None
_HANDLER: RotatingFileHandler | None = None


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        raw = super().format(record)
        return redact_secrets(raw)


class _PrivateRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that keeps both active and rotated log files restricted to 0600 on POSIX."""

    def _open(self) -> Any:
        if os.name == "nt":
            return super()._open()
        flags = os.O_CREAT | os.O_WRONLY
        flags |= os.O_APPEND if "a" in self.mode else os.O_TRUNC
        fd = os.open(self.baseFilename, flags, 0o600)
        try:
            os.chmod(self.baseFilename, 0o600)
        except OSError:
            pass
        return os.fdopen(fd, self.mode, encoding=self.encoding, errors=self.errors)

    def _chmod_all_files(self) -> None:
        if os.name == "nt":
            return
        candidates = [self.baseFilename] + [
            f"{self.baseFilename}.{idx}" for idx in range(1, max(0, int(self.backupCount)) + 1)
        ]
        for fname in candidates:
            try:
                p = Path(fname)
                if p.is_file():
                    os.chmod(p, 0o600)
            except OSError:
                pass

    def doRollover(self) -> None:
        super().doRollover()
        self._chmod_all_files()


def _resolve_log_path() -> Path:
    from . import storage

    return Path(storage.USER_FILES_DIR) / "clinsym.log"


def close_log_handlers() -> None:
    """Close and detach active file handler(s) cleanly."""
    global _HANDLER, _CURRENT_LOG_PATH
    with _LOG_LOCK:
        logger = logging.getLogger(_LOGGER_NAME)
        if _HANDLER is not None:
            try:
                logger.removeHandler(_HANDLER)
            except Exception:
                pass
            try:
                _HANDLER.flush()
            except Exception:
                pass
            try:
                _HANDLER.close()
            except Exception:
                pass
            _HANDLER = None
        _CURRENT_LOG_PATH = None


atexit.register(close_log_handlers)


def _ensure_handler() -> logging.Logger:
    global _HANDLER, _CURRENT_LOG_PATH
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    target_path = _resolve_log_path()
    with _LOG_LOCK:
        if _HANDLER is not None and _CURRENT_LOG_PATH == target_path:
            return logger
        close_log_handlers()
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            handler = _PrivateRotatingFileHandler(
                str(target_path),
                maxBytes=512 * 1024,
                backupCount=2,
                encoding="utf-8",
                delay=True,
            )
            handler.setFormatter(
                _RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            )
            logger.addHandler(handler)
            _HANDLER = handler
            _CURRENT_LOG_PATH = target_path
        except Exception:
            pass
    return logger


def log_exception(context: str, exc: BaseException, *, secrets: tuple[str, ...] = ()) -> None:
    """Log an exception with redacted traceback into `user_files/clinsym.log` without ever raising."""
    try:
        logger = _ensure_handler()
        tb_txt = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        msg = redact_secrets(f"{context}: {type(exc).__name__}: {exc}\n{tb_txt.strip()}", secrets=secrets)
        with _LOG_LOCK:
            logger.error("%s", msg)
            if _HANDLER is not None:
                try:
                    _HANDLER.flush()
                except Exception:
                    pass
                try:
                    if _CURRENT_LOG_PATH is not None and _CURRENT_LOG_PATH.is_file() and os.name != "nt":
                        os.chmod(_CURRENT_LOG_PATH, 0o600)
                except OSError:
                    pass
    except Exception:
        pass
