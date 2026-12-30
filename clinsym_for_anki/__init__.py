"""
ClinSym for Anki — On-Demand Clinical MCQ Add-on powered by Google Gemini (Structured Outputs + Google Search Grounding) + Local RAG.
Compatible with Anki Desktop (Qt6 & Qt5).
"""

from __future__ import annotations


def _init_addon() -> None:
    try:
        from aqt import mw  # type: ignore
    except ImportError:
        # Imported outside Anki (e.g. unit tests)
        return

    from .core.storage import ensure_user_dirs
    from .ui.browser_integration import register_hooks
    from .ui.settings_dialog import open_settings_dialog

    ensure_user_dirs()
    register_hooks()

    # Connect Anki's native Tools > Add-ons > Config button to ClinSym's graphical Settings dialog
    if mw is not None and getattr(mw, "addonManager", None) is not None:
        try:
            mw.addonManager.setConfigAction(__name__, lambda: open_settings_dialog(parent=mw))
        except Exception:
            pass


_init_addon()
