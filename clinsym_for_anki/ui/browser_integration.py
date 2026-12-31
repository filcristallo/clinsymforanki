"""
Anki Browser & Main Window integration for ClinSym for Anki.

ISOLATION GUARANTEES:
1. NEVER monkey-patches `DeckBrowser`, `Toolbar`, `Overview`, `Reviewer`, or global `QApplication` stylesheets.
2. Uses ONLY official `aqt.gui_hooks`:
   - `browser_menus_did_init` -> adds ClinSym menu + scoped pill button in Browser search area + shortcut
   - `browser_will_show_context_menu` -> adds ClinSym actions to right-click menu on selected cards
   - `browser_sidebar_will_show_context_menu` -> right-click any Deck or Tag in Browser sidebar
   - `theme_did_change` -> live-syncs Light/Dark styles across Browser pill & open ClinSym windows
   - `profile_will_close` -> cleanly closes open ClinSym windows on profile switch / quit
   - `mw.form.menuTools` -> clean "ClinSym" submenu accessible from any screen
3. Every UI insertion is defensively wrapped and uses weakrefs to prevent reference cycles with Browser windows.
"""

from __future__ import annotations

from typing import Any
import weakref

from aqt import dialogs, gui_hooks, mw  # type: ignore
from aqt.qt import QAction, QKeySequence, QMenu, QPushButton  # type: ignore
from aqt.utils import openLink, showWarning  # type: ignore

from ..core.card_extractor import extract_cards_from_anki_collection
from ..core.i18n import normalize_lang, tr
from ..core.logging_utils import log_exception
from ..core.storage import load_settings
from . import SERVICES
from .history_dialog import open_history_dialog
from .session_launcher import launch_session_from_cards
from .settings_dialog import open_settings_dialog
from .sources_dialog import open_sources_dialog
from .theme import (
    get_browser_pill_stylesheet,
    is_dark_mode,
    load_clinsym_icon,
    load_clinsym_mono_icon,
    qt_text,
)


_HOOKS_REGISTERED = False
_BROWSER_BTNS: list[Any] = []
_BROWSER_MENU_ACTIONS: list[tuple[Any, ...]] = []
MAX_BROWSER_SELECTION_CARDS = 2000
MAX_SIDEBAR_CARDS = 500


def _format_native_shortcut(shortcut_str: str) -> str:
    try:
        seq = QKeySequence(shortcut_str)
        fmt = getattr(QKeySequence, "SequenceFormat", QKeySequence)
        native = getattr(fmt, "NativeText", None)
        txt = seq.toString(native) if native is not None else seq.toString()
        return str(txt or shortcut_str)
    except Exception:
        return shortcut_str


def _extract_browser_selection_with_info(
    browser: Any,
    max_cards: int = MAX_BROWSER_SELECTION_CARDS,
) -> tuple[list[Any], int, int]:
    if mw is None or mw.col is None or browser is None:
        return [], 0, max_cards
    cids: list[int] = []
    nids: list[int] = []
    try:
        cids = list(browser.selectedCards() or [])
    except Exception:
        cids = []
    if not cids:
        try:
            nids = list(browser.selectedNotes() or [])
        except Exception:
            nids = []
    cap = max(1, int(max_cards))
    total_selected = len(cids) if cids else len(nids)
    if cids and len(cids) > cap:
        cids = cids[:cap]
    elif nids and len(nids) > cap:
        nids = nids[:cap]
    cards = extract_cards_from_anki_collection(mw.col, card_ids=cids, note_ids=nids, deduplicate_notes=True)
    return cards, total_selected, cap


def _extract_browser_selection(browser: Any) -> list[Any]:
    cards, _total, _cap = _extract_browser_selection_with_info(browser)
    return cards


def _trigger_from_browser(browser: Any, auto_generate_first: bool = False) -> None:
    if browser is None:
        return
    cards, total_selected, cap_used = _extract_browser_selection_with_info(browser)
    ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
    if not cards:
        showWarning(
            tr(
                ui_lang,
                it="Nessuna flashcard selezionata nella finestra Sfoglia (Browse).\n\nSeleziona una o più carte nella lista (o premi Cmd+A / Ctrl+A) e poi clicca su «ClinSym».",
                en="No flashcards selected in the Browse window.\n\nSelect one or more cards (or press Cmd+A / Ctrl+A) and click «ClinSym».",
                es="No hay tarjetas seleccionadas en Explorar (Browse).\n\nSelecciona una o más tarjetas (o pulsa Cmd+A / Ctrl+A) y haz clic en «ClinSym».",
                fr="Aucune carte sélectionnée dans la fenêtre Parcourir.\n\nSélectionnez une ou plusieurs cartes (ou Cmd+A / Ctrl+A) puis cliquez sur « ClinSym ».",
                de="Keine Karteikarten in der Kartenverwaltung (Browse) ausgewählt.\n\nWähle eine oder mehrere Karten (oder Cmd+A / Ctrl+A) und klicke auf «ClinSym».",
            ),
            title="ClinSym",
            parent=browser,
        )
        return
    if total_selected > cap_used:
        showWarning(
            tr(
                ui_lang,
                it=f"Hai selezionato {total_selected} elementi: per mantenere Anki reattivo, ClinSym ha caricato i primi {cap_used}.",
                en=f"You selected {total_selected} items: to keep Anki responsive, ClinSym loaded the first {cap_used}.",
                es=f"Has seleccionado {total_selected} elementos: para mantener Anki ágil, ClinSym cargó los primeros {cap_used}.",
                fr=f"Vous avez sélectionné {total_selected} éléments : pour garder Anki réactif, ClinSym a chargé les {cap_used} premiers.",
                de=f"Du hast {total_selected} Einträge ausgewählt: Damit Anki flüssig bleibt, hat ClinSym die ersten {cap_used} geladen.",
            ),
            title="ClinSym",
            parent=browser,
        )
    launch_session_from_cards(cards, auto_generate_first=auto_generate_first, parent=browser)


def _inject_browser_toolbar_button(browser: Any) -> None:
    """
    Insert a clean, strictly scoped 'ClinSym' button right beside the Browser search bar.
    Defensively checks layout structure so it NEVER interferes with Anki layouts or different Anki versions.
    """
    settings = load_settings()
    if getattr(browser, "_clinsym_btn_injected", False):
        return

    try:
        form = getattr(browser, "form", None)
        if form is None:
            return
        search_btn = getattr(form, "searchButton", None) or getattr(form, "searchEdit", None)
        if search_btn is None:
            return
        parent_widget = search_btn.parentWidget()
        parent_layout = parent_widget.layout() if parent_widget is not None else None
        if parent_layout is None:
            return

        ui_lang = normalize_lang(settings.get("ui_language", "it"))
        btn = QPushButton("ClinSym", parent_widget)
        btn.setObjectName("clinsymBrowserBtn")
        shortcut_disp = _format_native_shortcut(str(settings.get("browser_shortcut") or "Ctrl+Shift+K"))
        btn.setToolTip(
            tr(
                ui_lang,
                it=f"Avvia ClinSym sulle flashcard selezionate per generare quesiti clinici interattivi ({shortcut_disp})",
                en=f"Launch ClinSym on selected flashcards to generate interactive clinical MCQs ({shortcut_disp})",
                es=f"Inicia ClinSym con las tarjetas seleccionadas para generar casos clínicos interactivos ({shortcut_disp})",
                fr=f"Lancer ClinSym sur les cartes sélectionnées pour générer des cas cliniques interactifs ({shortcut_disp})",
                de=f"ClinSym mit den ausgewählten Karten starten, um interaktive klinische Fälle zu erstellen ({shortcut_disp})",
            )
        )
        icon = load_clinsym_mono_icon()
        if icon is not None:
            btn.setIcon(icon)
        btn.setStyleSheet(get_browser_pill_stylesheet(is_dark_mode(settings)))
        btn.setVisible(bool(settings.get("browser_toolbar_button", True)))

        b_ref = weakref.ref(browser)
        btn.clicked.connect(lambda _chk=False, ref=b_ref: _trigger_from_browser(ref(), auto_generate_first=False))

        if hasattr(parent_layout, "getItemPosition"):
            idx = parent_layout.indexOf(search_btn)
            if idx != -1:
                row, _col, rspan, _cspan = parent_layout.getItemPosition(idx)
                parent_layout.addWidget(btn, row, parent_layout.columnCount(), rspan, 1)
            else:
                parent_layout.addWidget(btn)
        else:
            parent_layout.addWidget(btn)

        browser._clinsym_btn_injected = True
        browser._clinsym_toolbar_btn = btn
        try:
            _BROWSER_BTNS.append(weakref.ref(btn))
        except TypeError:
            pass
    except Exception as exc:
        log_exception("browser_integration._inject_browser_toolbar_button", exc)


def on_browser_menus_did_init(browser: Any) -> None:
    """Register ClinSym menu, keyboard shortcut, and toolbar pill inside Anki Browser."""
    settings = load_settings()
    ui_lang = normalize_lang(settings.get("ui_language", "it"))
    shortcut_str = str(settings.get("browser_shortcut") or "Ctrl+Shift+K").strip()
    b_ref = weakref.ref(browser)

    try:
        menubar = browser.form.menubar
        cs_menu = QMenu("ClinSym", browser)

        act_session = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Avvia ClinSym sulle carte selezionate...",
                    en="Launch ClinSym on selected cards...",
                    es="Iniciar ClinSym con las tarjetas seleccionadas...",
                    fr="Lancer ClinSym sur les cartes sélectionnées...",
                    de="ClinSym für ausgewählte Karten starten...",
                )
            ),
            browser,
        )
        if shortcut_str:
            act_session.setShortcut(QKeySequence(shortcut_str))
        act_session.triggered.connect(lambda _chk=False, ref=b_ref: _trigger_from_browser(ref(), auto_generate_first=False))
        cs_menu.addAction(act_session)

        act_quick = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Genera subito un quesito ClinSym",
                    en="Generate a ClinSym question now",
                    es="Generar una pregunta ClinSym ahora",
                    fr="Générer une question ClinSym maintenant",
                    de="Jetzt eine ClinSym-Frage erstellen",
                )
            ),
            browser,
        )
        act_quick.triggered.connect(lambda _chk=False, ref=b_ref: _trigger_from_browser(ref(), auto_generate_first=True))
        cs_menu.addAction(act_quick)

        cs_menu.addSeparator()

        act_hist = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Sessioni e storico ClinSym...",
                    en="ClinSym Sessions & History...",
                    es="Sesiones e historial de ClinSym...",
                    fr="Sessions et historique ClinSym...",
                    de="ClinSym-Sitzungen & Verlauf...",
                )
            ),
            browser,
        )
        act_hist.triggered.connect(lambda _chk=False, ref=b_ref: open_history_dialog(parent=ref()))
        cs_menu.addAction(act_hist)

        act_src = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Fonti Cliniche Locali (RAG)...",
                    en="Local Clinical Documents (RAG)...",
                    es="Documentos clínicos locales (RAG)...",
                    fr="Documents cliniques locaux (RAG)...",
                    de="Lokale klinische Dokumente (RAG)...",
                )
            ),
            browser,
        )
        act_src.triggered.connect(lambda _chk=False, ref=b_ref: open_sources_dialog(parent=ref()))
        cs_menu.addAction(act_src)

        act_cfg = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Impostazioni ClinSym...",
                    en="ClinSym Settings...",
                    es="Ajustes de ClinSym...",
                    fr="Paramètres ClinSym...",
                    de="ClinSym-Einstellungen...",
                )
            ),
            browser,
        )
        act_cfg.triggered.connect(lambda _chk=False, ref=b_ref: open_settings_dialog(parent=ref()))
        cs_menu.addAction(act_cfg)

        menubar.addMenu(cs_menu)
        browser._clinsym_menu = cs_menu
        try:
            _BROWSER_MENU_ACTIONS.append(
                (
                    weakref.ref(act_session),
                    weakref.ref(act_quick),
                    weakref.ref(act_hist),
                    weakref.ref(act_src),
                    weakref.ref(act_cfg),
                )
            )
        except TypeError:
            pass
    except Exception as exc:
        log_exception("browser_integration.on_browser_menus_did_init", exc)

    _inject_browser_toolbar_button(browser)


def on_browser_will_show_context_menu(browser: Any, menu: QMenu) -> None:
    """Add right-click ClinSym actions directly to the Browser card-list context menu."""
    try:
        sel_cards = list(browser.selectedCards() or [])
        sel_notes = list(browser.selectedNotes() or [])
        count = len(sel_cards) if sel_cards else len(sel_notes)
        if count <= 0:
            return

        ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
        b_ref = weakref.ref(browser)
        menu.addSeparator()
        act_create = menu.addAction(
            qt_text(
                tr(
                    ui_lang,
                    it=f"ClinSym: Avvia sulle carte selezionate ({count})...",
                    en=f"ClinSym: Launch on selected cards ({count})...",
                    es=f"ClinSym: Iniciar en las tarjetas seleccionadas ({count})...",
                    fr=f"ClinSym : Lancer sur les cartes sélectionnées ({count})...",
                    de=f"ClinSym: Für ausgewählte Karten starten ({count})...",
                )
            )
        )
        icon = load_clinsym_icon()
        if icon is not None:
            act_create.setIcon(icon)
        act_create.triggered.connect(lambda _chk=False, ref=b_ref: _trigger_from_browser(ref(), auto_generate_first=False))

        act_quick = menu.addAction(
            qt_text(
                tr(
                    ui_lang,
                    it="ClinSym: Genera subito un quesito",
                    en="ClinSym: Generate a question now",
                    es="ClinSym: Generar una pregunta ahora",
                    fr="ClinSym : Générer une question maintenant",
                    de="ClinSym: Jetzt eine Frage erstellen",
                )
            )
        )
        act_quick.triggered.connect(lambda _chk=False, ref=b_ref: _trigger_from_browser(ref(), auto_generate_first=True))
    except Exception as exc:
        log_exception("browser_integration.on_browser_will_show_context_menu", exc)


def _resolve_sidebar_search(item: Any) -> tuple[str, str]:
    """
    Strictly resolve sidebar items to valid Anki search terms.
    Matches ONLY actual Decks, Current Deck, or Tags — never root/placeholder nodes
    like DECK_ROOT ('Decks'), TAG_ROOT ('Tags'), or TAG_NONE ('Untagged').
    """
    item_type = getattr(item, "item_type", None)
    if item_type is None:
        return "", ""

    full_name = str(getattr(item, "full_name", None) or "").strip()

    # Prefer official Anki SidebarItemType enum when available
    try:
        from aqt.browser import SidebarItemType  # type: ignore

        ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
        cur_deck_lbl = tr(ui_lang, it="Mazzo corrente", en="Current deck", es="Mazo actual", fr="Paquet actuel", de="Aktueller Stapel")
        if item_type == SidebarItemType.DECK_CURRENT:
            return "deck:current", cur_deck_lbl
        if item_type == SidebarItemType.DECK:
            if not full_name:
                return "", ""
            esc_name = full_name.replace("\\", "\\\\").replace('"', '\\"')
            return f'deck:"{esc_name}"', full_name.split("::")[-1]
        if item_type == SidebarItemType.TAG:
            if not full_name:
                return "", ""
            esc_name = full_name.replace("\\", "\\\\").replace('"', '\\"')
            return f'tag:"{esc_name}"', full_name.split("::")[-1]
        return "", ""
    except Exception:
        pass

    # Safe fallback for mocked environments or older Anki versions
    ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
    type_name = str(getattr(item_type, "name", item_type) or "").upper()
    if type_name in ("DECK_CURRENT", "SIDEBARITEMTYPE.DECK_CURRENT"):
        return "deck:current", tr(ui_lang, it="Mazzo corrente", en="Current deck", es="Mazo actual", fr="Paquet actuel", de="Aktueller Stapel")
    if type_name in ("DECK", "SIDEBARITEMTYPE.DECK") and full_name:
        esc_name = full_name.replace("\\", "\\\\").replace('"', '\\"')
        return f'deck:"{esc_name}"', full_name.split("::")[-1]
    if type_name in ("TAG", "SIDEBARITEMTYPE.TAG") and full_name:
        esc_name = full_name.replace("\\", "\\\\").replace('"', '\\"')
        return f'tag:"{esc_name}"', full_name.split("::")[-1]
    return "", ""


def _collect_sidebar_cards(
    col: Any,
    search_term: str,
    settings: dict[str, Any],
    max_cards: int = MAX_SIDEBAR_CARDS,
) -> tuple[list[Any], int, int]:
    """
    Collect cards for a Browser sidebar deck/tag query:
    - Applies `-is:suspended` BEFORE capping when `exclude_suspended` is enabled (falling back to
      the full query only if 0 active cards exist so the user can still inspect suspended cards).
    - Uses evenly spaced stratified sampling when results exceed `max_cards`.
    Returns `(extracted_cards, total_matching_cids, sampled_cids_count)`.
    """
    excl_susp = bool((settings or {}).get("exclude_suspended", True))
    cids: list[int] = []
    if excl_susp:
        cids = list(col.find_cards(f"({search_term}) -is:suspended"))
        if not cids:
            cids = list(col.find_cards(search_term))
    else:
        cids = list(col.find_cards(search_term))

    total_matching = len(cids)
    cap = max(1, int(max_cards))
    if total_matching > cap:
        sampled_cids = [cids[int(i * total_matching / cap)] for i in range(cap)]
    else:
        sampled_cids = cids
    cards = extract_cards_from_anki_collection(col, card_ids=sampled_cids, deduplicate_notes=True)
    return cards, total_matching, len(sampled_cids)


def on_browser_sidebar_context_menu(sidebar: Any, menu: QMenu, item: Any, _index: Any) -> None:
    """Right-click a Deck or Tag in the Browser sidebar to launch ClinSym on that topic."""
    try:
        if mw is None or mw.col is None:
            return
        search_term, title_hint = _resolve_sidebar_search(item)
        if not search_term:
            return

        ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
        browser_obj = getattr(sidebar, "browser", mw)
        b_ref = weakref.ref(browser_obj) if browser_obj is not None else (lambda: mw)

        def _launch_from_sidebar() -> None:
            parent_w = b_ref() or mw
            try:
                cfg = load_settings()
                cur_lang = normalize_lang(cfg.get("ui_language", ui_lang))
                cards, total_matching, sampled_count = _collect_sidebar_cards(mw.col, search_term, cfg)
                if total_matching > sampled_count:
                    showWarning(
                        tr(
                            cur_lang,
                            it=f"«{title_hint}» contiene {total_matching} carte idonee: ClinSym ne ha campionate {sampled_count} in modo distribuito.",
                            en=f"«{title_hint}» contains {total_matching} eligible cards: ClinSym sampled {sampled_count} evenly across the set.",
                            es=f"«{title_hint}» contiene {total_matching} tarjetas elegibles: ClinSym muestreó {sampled_count} de forma distribuida.",
                            fr=f"« {title_hint} » contient {total_matching} cartes éligibles : ClinSym en a échantillonné {sampled_count} de manière répartie.",
                            de=f"«{title_hint}» enthält {total_matching} passende Karten: ClinSym hat {sampled_count} gleichmäßig verteilt ausgewählt.",
                        ),
                        title="ClinSym",
                        parent=parent_w,
                    )
                launch_session_from_cards(cards, default_title=title_hint, parent=parent_w)
            except Exception as exc:
                log_exception("browser_integration._launch_from_sidebar", exc)
                showWarning(
                    tr(
                        ui_lang,
                        it=f"Impossibile leggere le flashcard selezionate:\n{exc}",
                        en=f"Unable to read selected flashcards:\n{exc}",
                        es=f"No se pudieron leer las tarjetas seleccionadas:\n{exc}",
                        fr=f"Impossible de lire les cartes sélectionnées :\n{exc}",
                        de=f"Ausgewählte Karteikarten konnten nicht gelesen werden:\n{exc}",
                    ),
                    title="ClinSym",
                    parent=parent_w,
                )

        menu.addSeparator()
        act = menu.addAction(
            qt_text(
                tr(
                    ui_lang,
                    it=f"ClinSym: Avvia da «{title_hint}»...",
                    en=f"ClinSym: Launch from «{title_hint}»...",
                    es=f"ClinSym: Iniciar desde «{title_hint}»...",
                    fr=f"ClinSym : Lancer depuis « {title_hint} »...",
                    de=f"ClinSym: Aus «{title_hint}» starten...",
                )
            )
        )
        icon = load_clinsym_icon()
        if icon is not None:
            act.setIcon(icon)
        act.triggered.connect(lambda _chk=False: _launch_from_sidebar())
    except Exception as exc:
        log_exception("browser_integration.on_browser_sidebar_context_menu", exc)


def refresh_browser_buttons() -> None:
    """Live-update stylesheet, localized tooltip, and visibility of open Browser ClinSym pills."""
    settings = load_settings()
    dark = is_dark_mode(settings)
    ui_lang = normalize_lang(settings.get("ui_language", "it"))
    show_btn = bool(settings.get("browser_toolbar_button", True))
    shortcut_str = str(settings.get("browser_shortcut") or "Ctrl+Shift+K").strip()
    shortcut_disp = _format_native_shortcut(shortcut_str or "Ctrl+Shift+K")
    tip = tr(
        ui_lang,
        it=f"Avvia ClinSym sulle flashcard selezionate per generare quesiti clinici interattivi ({shortcut_disp})",
        en=f"Launch ClinSym on selected flashcards to generate interactive clinical MCQs ({shortcut_disp})",
        es=f"Inicia ClinSym con las tarjetas seleccionadas para generar casos clínicos interactivos ({shortcut_disp})",
        fr=f"Lancer ClinSym sur les cartes sélectionnées pour générer des cas cliniques interactifs ({shortcut_disp})",
        de=f"ClinSym mit den ausgewählten Karten starten, um interaktive klinische Fälle zu erstellen ({shortcut_disp})",
    )
    pill_qss = get_browser_pill_stylesheet(dark)
    alive: list[Any] = []
    for ref in _BROWSER_BTNS:
        btn = ref()
        if btn is not None:
            try:
                btn.setStyleSheet(pill_qss)
                btn.setToolTip(tip)
                btn.setVisible(show_btn)
                alive.append(ref)
            except Exception as exc:
                log_exception("browser_integration.refresh_browser_buttons.btn", exc)
    _BROWSER_BTNS[:] = alive

    alive_menus: list[tuple[Any, ...]] = []
    for refs in _BROWSER_MENU_ACTIONS:
        acts = [r() for r in refs]
        if all(a is not None for a in acts):
            try:
                a_sess, a_quick, a_hist, a_src, a_cfg = acts
                a_sess.setText(qt_text(tr(ui_lang, it="Avvia ClinSym sulle carte selezionate...", en="Launch ClinSym on selected cards...", es="Iniciar ClinSym con las tarjetas seleccionadas...", fr="Lancer ClinSym sur les cartes sélectionnées...", de="ClinSym für ausgewählte Karten starten...")))
                a_sess.setShortcut(QKeySequence(shortcut_str) if shortcut_str else QKeySequence())
                a_quick.setText(qt_text(tr(ui_lang, it="Genera subito un quesito ClinSym", en="Generate a ClinSym question now", es="Generar una pregunta ClinSym ahora", fr="Générer une question ClinSym maintenant", de="Jetzt eine ClinSym-Frage erstellen")))
                a_hist.setText(qt_text(tr(ui_lang, it="Sessioni e storico ClinSym...", en="ClinSym Sessions & History...", es="Sesiones e historial de ClinSym...", fr="Sessions et historique ClinSym...", de="ClinSym-Sitzungen & Verlauf...")))
                a_src.setText(qt_text(tr(ui_lang, it="Fonti Cliniche Locali (RAG)...", en="Local Clinical Documents (RAG)...", es="Documentos clínicos locales (RAG)...", fr="Documents cliniques locaux (RAG)...", de="Lokale klinische Dokumente (RAG)...")))
                a_cfg.setText(qt_text(tr(ui_lang, it="Impostazioni ClinSym...", en="ClinSym Settings...", es="Ajustes de ClinSym...", fr="Paramètres ClinSym...", de="ClinSym-Einstellungen...")))
                alive_menus.append(refs)
            except Exception as exc:
                log_exception("browser_integration.refresh_browser_buttons.menu", exc)
    _BROWSER_MENU_ACTIONS[:] = alive_menus


def on_theme_did_change() -> None:
    """Live-update injected Browser buttons and open ClinSym windows when Anki switches theme."""
    refresh_browser_buttons()
    SERVICES.notify_theme_changed()


def on_profile_will_close() -> None:
    """Cleanly save and close open ClinSym windows before Anki switches profiles or exits."""
    SERVICES.close_all_windows()


def on_profile_did_open() -> None:
    """Refresh localized menu and browser button labels once the user profile is loaded."""
    refresh_tools_menu_language()
    refresh_browser_buttons()


def _open_browser_hint() -> None:
    try:
        browser = dialogs.open("Browser", mw)
        browser.activateWindow()
        browser.raise_()
    except Exception:
        pass


def setup_tools_menu() -> None:
    """
    Add a clean 'ClinSym' submenu under Tools (Strumenti).
    Guaranteed to remain accessible across Anki screens.
    """
    if mw is None or getattr(mw, "_clinsym_tools_menu_added", False):
        return
    try:
        ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
        cs_sub = QMenu("ClinSym", mw)
        icon = load_clinsym_icon()
        if icon is not None:
            cs_sub.setIcon(icon)

        act_browse = QAction(qt_text(tr(ui_lang, it="Apri Sfoglia (Browse) per avviare ClinSym", en="Open Browse to launch ClinSym", es="Abrir Explorar (Browse) para iniciar ClinSym", fr="Ouvrir Parcourir pour lancer ClinSym", de="Kartenverwaltung (Browse) für ClinSym öffnen")), mw)
        act_browse.triggered.connect(lambda _c=False: _open_browser_hint())
        cs_sub.addAction(act_browse)

        act_hist = QAction(qt_text(tr(ui_lang, it="Sessioni e storico ClinSym...", en="ClinSym Sessions & History...", es="Sesiones e historial de ClinSym...", fr="Sessions et historique ClinSym...", de="ClinSym-Sitzungen & Verlauf...")), mw)
        act_hist.triggered.connect(lambda _c=False: open_history_dialog(parent=mw))
        cs_sub.addAction(act_hist)

        act_src = QAction(qt_text(tr(ui_lang, it="Fonti Cliniche Locali (RAG)...", en="Local Clinical Documents (RAG)...", es="Documentos clínicos locales (RAG)...", fr="Documents cliniques locaux (RAG)...", de="Lokale klinische Dokumente (RAG)...")), mw)
        act_src.triggered.connect(lambda _c=False: open_sources_dialog(parent=mw))
        cs_sub.addAction(act_src)

        cs_sub.addSeparator()

        act_cfg = QAction(qt_text(tr(ui_lang, it="Impostazioni ClinSym...", en="ClinSym Settings...", es="Ajustes de ClinSym...", fr="Paramètres ClinSym...", de="ClinSym-Einstellungen...")), mw)
        act_cfg.triggered.connect(lambda _c=False: open_settings_dialog(parent=mw))
        cs_sub.addAction(act_cfg)

        cs_sub.addSeparator()

        act_sup = QAction(
            qt_text(
                tr(
                    ui_lang,
                    it="Sostieni ClinSym (Buy Me a Coffee)...",
                    en="Support ClinSym (Buy Me a Coffee)...",
                    es="Apoya ClinSym (Buy Me a Coffee)...",
                    fr="Soutenir ClinSym (Buy Me a Coffee)...",
                    de="ClinSym unterstützen (Buy Me a Coffee)...",
                )
            ),
            mw,
        )
        act_sup.triggered.connect(lambda _c=False: openLink("https://buymeacoffee.com/filippocristallo"))
        cs_sub.addAction(act_sup)

        mw.form.menuTools.addMenu(cs_sub)
        mw._clinsym_tools_menu_added = True
        mw._clinsym_tools_menu = cs_sub
        mw._clinsym_tools_actions = (act_browse, act_hist, act_src, act_cfg, act_sup)
    except Exception as exc:
        log_exception("browser_integration.setup_tools_menu", exc)


def refresh_tools_menu_language() -> None:
    """Update Tools -> ClinSym action labels live when `ui_language` changes in Settings."""
    try:
        if mw is None:
            return
        acts = getattr(mw, "_clinsym_tools_actions", None)
        if not acts or len(acts) != 5:
            return
        ui_lang = normalize_lang(load_settings().get("ui_language", "it"))
        act_browse, act_hist, act_src, act_cfg, act_sup = acts
        act_browse.setText(qt_text(tr(ui_lang, it="Apri Sfoglia (Browse) per avviare ClinSym", en="Open Browse to launch ClinSym", es="Abrir Explorar (Browse) para iniciar ClinSym", fr="Ouvrir Parcourir pour lancer ClinSym", de="Kartenverwaltung (Browse) für ClinSym öffnen")))
        act_hist.setText(qt_text(tr(ui_lang, it="Sessioni e storico ClinSym...", en="ClinSym Sessions & History...", es="Sesiones e historial de ClinSym...", fr="Sessions et historique ClinSym...", de="ClinSym-Sitzungen & Verlauf...")))
        act_src.setText(qt_text(tr(ui_lang, it="Fonti Cliniche Locali (RAG)...", en="Local Clinical Documents (RAG)...", es="Documentos clínicos locales (RAG)...", fr="Documents cliniques locaux (RAG)...", de="Lokale klinische Dokumente (RAG)...")))
        act_cfg.setText(qt_text(tr(ui_lang, it="Impostazioni ClinSym...", en="ClinSym Settings...", es="Ajustes de ClinSym...", fr="Paramètres ClinSym...", de="ClinSym-Einstellungen...")))
        act_sup.setText(
            qt_text(
                tr(
                    ui_lang,
                    it="Sostieni ClinSym (Buy Me a Coffee)...",
                    en="Support ClinSym (Buy Me a Coffee)...",
                    es="Apoya ClinSym (Buy Me a Coffee)...",
                    fr="Soutenir ClinSym (Buy Me a Coffee)...",
                    de="ClinSym unterstützen (Buy Me a Coffee)...",
                )
            )
        )
    except Exception as exc:
        log_exception("browser_integration.refresh_tools_menu_language", exc)


def register_hooks() -> None:
    global _HOOKS_REGISTERED
    if _HOOKS_REGISTERED:
        return
    _HOOKS_REGISTERED = True

    setup_tools_menu()
    gui_hooks.browser_menus_did_init.append(on_browser_menus_did_init)
    gui_hooks.browser_will_show_context_menu.append(on_browser_will_show_context_menu)
    if hasattr(gui_hooks, "browser_sidebar_will_show_context_menu"):
        gui_hooks.browser_sidebar_will_show_context_menu.append(on_browser_sidebar_context_menu)
    if hasattr(gui_hooks, "theme_did_change"):
        gui_hooks.theme_did_change.append(on_theme_did_change)
    if hasattr(gui_hooks, "profile_will_close"):
        gui_hooks.profile_will_close.append(on_profile_will_close)
    if hasattr(gui_hooks, "profile_did_open"):
        gui_hooks.profile_did_open.append(on_profile_did_open)
