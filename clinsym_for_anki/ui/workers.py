"""
Shared cancellable QThread base class for ClinSym for Anki background AI/RAG workers.
Eliminates duplicated `_stop_event` / `_llm_lock` / `_attach_llm` / `request_stop` boilerplate
across QBank, Settings, and Sources dialogs.
"""

from __future__ import annotations

import threading
from typing import Any

from aqt.qt import QThread  # type: ignore


class CancellableLLMWorker(QThread):
    """QThread base class with thread-safe cancellation and `LLMClient` attachment."""

    def __init__(self) -> None:
        super().__init__()
        self._stop_event = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm: Any = None

    def _attach_llm(self, llm: Any) -> bool:
        with self._llm_lock:
            if self._stop_event.is_set():
                close_now = True
            else:
                self._llm = llm
                close_now = False
        if close_now:
            try:
                llm.close()
            except Exception:
                pass
            return False
        return True

    def _detach_llm(self) -> None:
        with self._llm_lock:
            self._llm = None

    def request_stop(self) -> None:
        self._stop_event.set()
        with self._llm_lock:
            llm_ref = self._llm
        if llm_ref is not None:
            try:
                llm_ref.close()
            except Exception:
                pass
