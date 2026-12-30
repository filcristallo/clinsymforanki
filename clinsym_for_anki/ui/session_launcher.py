"""
Direct On-Demand ClinSym Session Launcher from Anki Browser selection or sidebar Deck/Tag.
Opens the ClinSym Qbank window immediately without asking for an upfront question count:
the user can view and adjust all quiz parameters live inside the window before Question #1
and between every subsequent question.
"""

from __future__ import annotations

from typing import Any

from aqt.utils import showWarning  # type: ignore

from ..core.card_extractor import ExtractedCard
from ..core.i18n import normalize_lang, tr
from ..core.session_manager import QBankSession
from ..core.storage import load_settings
from .qbank_window import ClinSymQBankWindow


def launch_session_from_cards(
    extracted_cards: list[ExtractedCard],
    default_title: str = "",
    auto_generate_first: bool = False,
    parent: Any = None,
) -> ClinSymQBankWindow | None:
    settings = load_settings()
    if not extracted_cards:
        ui_lang = normalize_lang(settings.get("ui_language", "it"))
        showWarning(
            tr(
                ui_lang,
                it="Seleziona almeno una flashcard con testo nella finestra Sfoglia (Browse) prima di avviare ClinSym.",
                en="Select at least one flashcard with text in the Browse window before launching ClinSym.",
                es="Selecciona al menos una tarjeta con texto en la ventana Explorar (Browse) antes de iniciar ClinSym.",
                fr="Sélectionnez au moins une carte contenant du texte dans la fenêtre Parcourir avant de lancer ClinSym.",
                de="Wähle mindestens eine Karteikarte mit Text in der Kartenverwaltung (Browse) aus, bevor du ClinSym startest.",
            ),
            title="ClinSym",
            parent=parent,
        )
        return None
    sess = QBankSession.create_from_cards(
        cards=extracted_cards,
        title=default_title,
        settings=settings,
    )
    win = ClinSymQBankWindow(sess, auto_generate_first=auto_generate_first)
    win.show()
    win.raise_()
    win.activateWindow()
    return win
