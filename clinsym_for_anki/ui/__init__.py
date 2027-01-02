"""
UI package and shared singleton service registry for ClinSym for Anki.
- Keeps strong references to modeless ClinSym windows so Qt never garbage-collects them.
- Tracks active background `QThread`s until their `finished` signal fires so closing a dialog
  or window mid-request NEVER triggers Qt's fatal "QThread: Destroyed while thread is still running".
- Provides profile-close cleanup and live theme/settings refresh across open windows.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from ..core.llm_client import LLMClient
from ..core.open_access_media import OpenAccessMediaProvider, clear_data_uri_mem_cache
from ..core.rag_engine import LocalRAGEngine
from ..core.storage import load_settings


_ABANDONED_THREADS: set[Any] = set()


class _ServiceRegistry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.llm: LLMClient | None = None
        self.rag: LocalRAGEngine | None = None
        self.media: OpenAccessMediaProvider | None = None
        self.open_windows: list[Any] = []
        self._active_threads: set[Any] = set()
        self._settings_hooks: list[Any] = []

    def register_settings_hook(self, callback: Any) -> None:
        """Register a zero-arg callback fired on `notify_settings_changed()` (avoids cyclic imports)."""
        with self._lock:
            if callback not in self._settings_hooks:
                self._settings_hooks.append(callback)

    def ensure_initialized(self, settings: dict[str, Any] | None = None) -> None:
        cfg = settings if isinstance(settings, dict) else load_settings()
        with self._lock:
            if self.llm is None:
                self.llm = LLMClient()
            self.llm.configure_from_settings(cfg)
            if self.rag is None:
                self.rag = LocalRAGEngine(self.llm)
            if self.media is None:
                self.media = OpenAccessMediaProvider()

    def track_background_thread(self, worker: Any) -> None:
        """Retain a strong reference to `worker` until Qt emits `finished`, preventing premature GC SIGABRT."""
        if worker is None:
            return
        with self._lock:
            self._active_threads.add(worker)

        def _cleanup(w: Any = worker) -> None:
            with self._lock:
                self._active_threads.discard(w)
                _ABANDONED_THREADS.discard(w)
            try:
                if hasattr(w, "deleteLater"):
                    w.deleteLater()
            except Exception:
                pass

        try:
            worker.finished.connect(_cleanup)
        except Exception:
            pass

    def untrack_background_thread(self, worker: Any) -> None:
        if worker is None:
            return
        with self._lock:
            self._active_threads.discard(worker)
            _ABANDONED_THREADS.discard(worker)
        try:
            if hasattr(worker, "isRunning") and not worker.isRunning() and hasattr(worker, "deleteLater"):
                worker.deleteLater()
        except Exception:
            pass

    def register_window(self, win: Any) -> None:
        if win not in self.open_windows:
            self.open_windows.append(win)

    def unregister_window(self, win: Any) -> None:
        self.open_windows = [w for w in self.open_windows if w is not win]

    def find_window_for_session(self, session_id: str) -> Any | None:
        target = str(session_id or "").strip()
        if not target:
            return None
        for win in list(self.open_windows):
            try:
                sess = getattr(win, "session", None)
                if sess is not None and str(getattr(sess, "session_id", "")) == target:
                    return win
            except Exception:
                continue
        return None

    def notify_settings_changed(self, ai_changed: bool = False) -> None:
        """Refresh settings, theme, language, scale, and (only if AI config changed) AI status across open windows."""
        self.ensure_initialized()
        with self._lock:
            hooks = list(self._settings_hooks)
        for cb in hooks:
            try:
                cb()
            except Exception:
                pass
        for win in list(self.open_windows):
            try:
                if hasattr(win, "refresh_from_settings"):
                    try:
                        win.refresh_from_settings(ai_changed=ai_changed)
                    except TypeError:
                        win.refresh_from_settings()
            except Exception:
                continue

    def notify_theme_changed(self) -> None:
        """Live-sync Light/Dark appearance across all open ClinSym windows when Anki switches theme."""
        for win in list(self.open_windows):
            try:
                if hasattr(win, "refresh_theme"):
                    win.refresh_theme()
            except Exception:
                continue

    def close_all_windows(self) -> None:
        """Cleanly close every open ClinSym window and stop background threads on profile switch/exit."""
        for win in list(self.open_windows):
            try:
                win.close()
            except Exception:
                continue
        self.open_windows.clear()
        with self._lock:
            threads = list(self._active_threads)
        for t in threads:
            try:
                if hasattr(t, "request_stop"):
                    t.request_stop()
            except Exception:
                pass
        # Close shared HTTP pools BEFORE waiting so workers blocked on sockets unblock immediately,
        # and reset service singletons so the next profile cleanly re-initializes fresh sessions.
        with self._lock:
            if self.llm is not None:
                try:
                    self.llm.close()
                except Exception:
                    pass
            if self.media is not None:
                try:
                    if hasattr(self.media, "close"):
                        self.media.close()
                    elif hasattr(self.media, "_session"):
                        self.media._session.close()
                except Exception:
                    pass
            self.llm = None
            self.rag = None
            self.media = None
        # Clear cached base64 data URIs from memory on profile switch / exit
        clear_data_uri_mem_cache()
        # Shared 1.5s wall-clock wait budget; keep any still-running QThread referenced so GC never SIGABRTs
        deadline = time.monotonic() + 1.5
        for t in threads:
            try:
                rem_ms = int(max(0.0, (deadline - time.monotonic()) * 1000.0))
                if hasattr(t, "isRunning") and t.isRunning() and hasattr(t, "wait") and rem_ms > 0:
                    t.wait(rem_ms)
                with self._lock:
                    if hasattr(t, "isRunning") and t.isRunning():
                        _ABANDONED_THREADS.add(t)
                    else:
                        _ABANDONED_THREADS.discard(t)
            except Exception:
                pass


SERVICES = _ServiceRegistry()


def get_services(settings: dict[str, Any] | None = None) -> _ServiceRegistry:
    SERVICES.ensure_initialized(settings=settings)
    return SERVICES
