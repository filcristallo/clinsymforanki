"""
Theme palette (`theme.txt`), WCAG AA+ contrast, UI scale presets,
Qt5/Qt6 compatibility helpers, and strictly scoped stylesheets.
CRITICAL ISOLATION RULE:
Never call `QApplication.setStyleSheet(...)` or mutate Anki widgets globally.
Styles are scoped exclusively to ClinSym's own dialogs, windows, and the single Browser action pill.

Palette Tokens:
- Light: bg #f7f7f6, surface #ffffff, surface-alt #f7f7f6, border #e3e4e7, fg #202124, subtle #63666c
- Dark:  bg #171717, surface #202020, surface-alt #1d1d1d, border #45464b, fg #f1f2f4, subtle #b0b3ba
- Accent: #33AEBF (WCAG AA+ text accent #1B6F7B on light / #4ec0d0 on dark)
- Primary CTA gradient: #00C49A -> #008E72 with high-contrast dark ink #0B1120 (>= 4.58:1 across full gradient)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.i18n import tr


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

UI_SCALE_FACTORS: dict[str, float] = {
    "compact": 0.90,
    "normal": 1.00,
    "large": 1.15,
    "xlarge": 1.30,
}


def get_ui_scale_labels(lang: str = "it") -> tuple[tuple[str, str], ...]:
    return (
        ("compact", tr(lang, it="Compatta (90%) — massima densità", en="Compact (90%) — high density", es="Compacta (90%) — máxima densidad", fr="Compacte (90 %) — densité maximale", de="Kompakt (90 %) — hohe Dichte")),
        ("normal", tr(lang, it="Standard (100% — predefinita)", en="Standard (100% — default)", es="Estándar (100% — predeterminada)", fr="Standard (100 % — par défaut)", de="Standard (100 % — Standard)")),
        ("large", tr(lang, it="Grande (115% — testi più grandi e comodi)", en="Large (115% — larger, comfortable text)", es="Grande (115% — texto más amplio)", fr="Grande (115 % — texte plus grand)", de="Groß (115 % — größere Schrift)")),
        ("xlarge", tr(lang, it="Molto grande (130% — massima leggibilità)", en="Extra Large (130% — maximum readability)", es="Muy grande (130% — máxima legibilidad)", fr="Très grande (130 % — lisibilité maximale)", de="Sehr groß (130 % — maximale Lesbarkeit)")),
    )


def qt_text(text: str) -> str:
    """Escape literal `&` as `&&` so Qt mnemonic widgets (tabs, group boxes, checkboxes, buttons, actions) render `&` instead of swallowing it."""
    return str(text or "").replace("&", "&&")


def configure_tab_widget(tabs: Any) -> None:
    """Prevent macOS/Qt6 from eliding (`...`) or shrinking tab labels in QTabWidget."""
    try:
        from aqt.qt import Qt  # type: ignore

        if hasattr(tabs, "setUsesScrollButtons"):
            tabs.setUsesScrollButtons(True)
        em = getattr(Qt, "TextElideMode", Qt)
        elide_none = getattr(em, "ElideNone", None)
        if elide_none is not None and hasattr(tabs, "setElideMode"):
            tabs.setElideMode(elide_none)
        tb = tabs.tabBar() if hasattr(tabs, "tabBar") else None
        if tb is not None:
            if hasattr(tb, "setUsesScrollButtons"):
                tb.setUsesScrollButtons(True)
            if hasattr(tb, "setExpanding"):
                tb.setExpanding(False)
            if elide_none is not None and hasattr(tb, "setElideMode"):
                tb.setElideMode(elide_none)
    except Exception:
        pass


def normalize_ui_scale(scale: Any) -> str:
    s = str(scale or "normal").strip().lower()
    return s if s in UI_SCALE_FACTORS else "normal"


def get_ui_scale_factor(settings: dict[str, Any] | None = None) -> float:
    key = normalize_ui_scale((settings or {}).get("ui_scale", "normal"))
    return UI_SCALE_FACTORS[key]


def is_dark_mode(settings: dict[str, Any] | None = None) -> bool:
    mode = str((settings or {}).get("theme_mode") or "auto").strip().lower()
    if mode == "dark":
        return True
    if mode == "light":
        return False

    try:
        from aqt.theme import theme_manager  # type: ignore

        if hasattr(theme_manager, "night_mode"):
            return bool(theme_manager.night_mode)
    except Exception:
        pass

    try:
        from aqt.qt import QApplication, QPalette  # type: ignore

        app = QApplication.instance()
        if app is not None:
            pal = app.palette()
            role = getattr(QPalette, "ColorRole", QPalette)
            win_col = pal.color(role.Window)
            if win_col.isValid():
                return win_col.lightness() < 128
    except Exception:
        pass

    return False


def get_muted_hex(is_dark: bool) -> str:
    return "#b0b3ba" if is_dark else "#63666c"


def get_status_hex(is_dark: bool, kind: str) -> str:
    if kind == "ok":
        return "#68d98a" if is_dark else "#1b7a38"
    if kind == "error":
        return "#ff8080" if is_dark else "#a61e1e"
    if kind == "warn":
        return "#ffd699" if is_dark else "#8a5300"
    return get_muted_hex(is_dark)


def exec_dialog(dialog: Any) -> int:
    """Qt6 (`exec()`) + Qt5 (`exec_()`) safe dialog execution."""
    res = dialog.exec() if hasattr(dialog, "exec") else dialog.exec_()
    return int(getattr(res, "value", res))


def qt_dialog_accepted() -> int:
    try:
        from aqt.qt import QDialog  # type: ignore

        dc = getattr(QDialog, "DialogCode", QDialog)
        acc = getattr(dc, "Accepted", 1)
        return int(getattr(acc, "value", acc))
    except Exception:
        return 1


def load_clinsym_icon() -> Any:
    try:
        from aqt.qt import QIcon  # type: ignore

        svg_path = ASSETS_DIR / "icon.svg"
        if svg_path.is_file():
            return QIcon(str(svg_path))
    except Exception:
        pass
    return None


def load_clinsym_mono_icon() -> Any:
    """High-contrast dark ECG icon for the bright `#00C49A -> #008E72` CTA pill button."""
    try:
        from aqt.qt import QIcon  # type: ignore

        svg_path = ASSETS_DIR / "icon_mono_dark.svg"
        if svg_path.is_file():
            return QIcon(str(svg_path))
    except Exception:
        pass
    return load_clinsym_icon()


def configure_combo_box(combo: Any, min_chars: int = 24, min_height: int = 34) -> None:
    """Ensure QComboBox expands cleanly horizontally and reserves true vertical height on macOS Qt6."""
    try:
        from aqt.qt import QComboBox, QSizePolicy  # type: ignore

        sap = getattr(QComboBox, "SizeAdjustPolicy", QComboBox)
        if hasattr(sap, "AdjustToMinimumContentsLengthWithIcon"):
            combo.setSizeAdjustPolicy(sap.AdjustToMinimumContentsLengthWithIcon)
        if hasattr(combo, "setMinimumContentsLength"):
            combo.setMinimumContentsLength(int(min_chars))
        if hasattr(combo, "setMinimumHeight"):
            combo.setMinimumHeight(int(min_height))
        pol = getattr(QSizePolicy, "Policy", QSizePolicy)
        if hasattr(pol, "Expanding") and hasattr(pol, "Fixed"):
            combo.setSizePolicy(pol.Expanding, pol.Fixed)
    except Exception:
        pass


def set_expanding_label(lbl: Any) -> None:
    """Allow a wrapping QLabel to occupy full horizontal width without right-edge clipping."""
    try:
        from aqt.qt import QSizePolicy  # type: ignore

        if hasattr(lbl, "setMinimumWidth"):
            lbl.setMinimumWidth(0)
        pol = getattr(QSizePolicy, "Policy", QSizePolicy)
        if hasattr(pol, "Expanding") and hasattr(pol, "Minimum"):
            lbl.setSizePolicy(pol.Expanding, pol.Minimum)
        lbl.setWordWrap(True)
    except Exception:
        pass


def set_plain_text_format(lbl: Any) -> None:
    """Ensure untrusted dynamic text (API errors, filenames) is NEVER parsed as HTML by Qt AutoText."""
    try:
        from aqt.qt import Qt  # type: ignore

        tf = getattr(Qt, "TextFormat", Qt)
        if hasattr(tf, "PlainText") and hasattr(lbl, "setTextFormat"):
            lbl.setTextFormat(tf.PlainText)
    except Exception:
        pass


def configure_list_widget(list_w: Any, *, selectable: bool = False) -> None:
    """Enable word-wrap, variable row heights, and suppress horizontal scrollbar clipping on custom-row QListWidgets."""
    try:
        from aqt.qt import QAbstractItemView, Qt  # type: ignore

        if hasattr(list_w, "setWordWrap"):
            list_w.setWordWrap(True)
        if hasattr(list_w, "setUniformItemSizes"):
            list_w.setUniformItemSizes(False)
        sbp = getattr(Qt, "ScrollBarPolicy", Qt)
        if hasattr(sbp, "ScrollBarAlwaysOff") and hasattr(list_w, "setHorizontalScrollBarPolicy"):
            list_w.setHorizontalScrollBarPolicy(sbp.ScrollBarAlwaysOff)
        if not selectable and hasattr(list_w, "setSelectionMode"):
            sm = getattr(QAbstractItemView, "SelectionMode", QAbstractItemView)
            if hasattr(sm, "NoSelection"):
                list_w.setSelectionMode(sm.NoSelection)
    except Exception:
        pass


def compute_list_row_height(row_w: Any, target_w: int, min_floor: int) -> int:
    """Compute wrapped custom QListWidget row height at `target_w` without resizing `row_w` to height 0."""
    if hasattr(row_w, "ensurePolished"):
        row_w.ensurePolished()
    lay = row_w.layout() if hasattr(row_w, "layout") else None
    if lay is not None:
        lay.activate()
    hint_h = 0
    if hasattr(row_w, "hasHeightForWidth") and row_w.hasHeightForWidth():
        hint_h = int(row_w.heightForWidth(int(target_w)))
    if hint_h <= 0 and lay is not None and hasattr(lay, "hasHeightForWidth") and lay.hasHeightForWidth():
        hint_h = int(lay.totalHeightForWidth(int(target_w)))
    if hint_h <= 0 and hasattr(row_w, "sizeHint"):
        hint_h = int(row_w.sizeHint().height())
    return max(hint_h + 8, int(min_floor))


def update_list_row_size_hints(dialog: Any, list_widget: Any, scale_factor: float, ctrl_h: int) -> None:
    """Recompute wrapped custom row heights inside a QListWidget after show/resize."""
    from aqt.qt import QSize  # type: ignore

    dlg_lay = dialog.layout() if hasattr(dialog, "layout") else None
    if dlg_lay is not None:
        dlg_lay.activate()
    vp = list_widget.viewport() if hasattr(list_widget, "viewport") else list_widget
    vp_w = vp.width() if hasattr(vp, "width") else 0
    target_w = max(320, vp_w - 8) if vp_w > 120 else 440
    min_floor = max(int(round(72 * scale_factor)), ctrl_h + int(round(34 * scale_factor)))
    changed = False
    for i in range(list_widget.count()):
        item = list_widget.item(i)
        if item is None:
            continue
        row_w = list_widget.itemWidget(item)
        if row_w is None:
            continue
        new_sz = QSize(0, compute_list_row_height(row_w, target_w, min_floor))
        if item.sizeHint() != new_sz:
            item.setSizeHint(new_sz)
            changed = True
    if changed and hasattr(list_widget, "doItemsLayout"):
        list_widget.doItemsLayout()


def clamp_dialog_to_screen(dialog: Any, target_w: int, target_h: int) -> None:
    """Resize dialog cleanly while clamping height/width to available screen geometry (e.g. 13\"/14\" MacBooks)."""
    w, h = int(target_w), int(target_h)
    try:
        from aqt.qt import QApplication  # type: ignore

        app = QApplication.instance()
        scr = dialog.screen() if hasattr(dialog, "screen") and dialog.screen() is not None else (app.primaryScreen() if app is not None and hasattr(app, "primaryScreen") else None)
        if scr is not None and hasattr(scr, "availableGeometry"):
            geom = scr.availableGeometry()
            w = min(w, max(640, int(geom.width() * 0.90)))
            h = min(h, max(500, int(geom.height() * 0.88)))
    except Exception:
        pass
    dialog.resize(w, h)


def wrap_in_scroll_area(content_widget: Any) -> Any:
    """Wrap any tab/panel in a frameless resizable QScrollArea so rows can NEVER overlap vertically."""
    try:
        from aqt.qt import QFrame, QScrollArea  # type: ignore

        sc = QScrollArea()
        sc.setWidgetResizable(True)
        shape = getattr(QFrame, "Shape", QFrame)
        if hasattr(shape, "NoFrame"):
            sc.setFrameShape(shape.NoFrame)
        sc.setWidget(content_widget)
        return sc
    except Exception:
        return content_widget


def get_browser_pill_stylesheet(is_dark: bool) -> str:
    """Strictly scoped WCAG AA+ stylesheet for the single ClinSym button in the Anki Browser."""
    border_col = "#33AEBF" if is_dark else "#007A62"
    focus_col = "#4ec0d0" if is_dark else "#1B6F7B"
    return f"""
    QPushButton#clinsymBrowserBtn {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00C49A, stop:1 #008E72);
        color: #0B1120;
        border: 1px solid {border_col};
        border-radius: 7px;
        padding: 4px 12px;
        font-weight: 800;
        font-size: 12px;
    }}
    QPushButton#clinsymBrowserBtn:hover {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00D4A7, stop:1 #009B7D);
        border: 1px solid #33AEBF;
    }}
    QPushButton#clinsymBrowserBtn:pressed {{
        background: #008E72;
    }}
    QPushButton#clinsymBrowserBtn:focus {{
        border: 2px solid {focus_col};
    }}
    """


def get_scoped_dialog_stylesheet(is_dark: bool, ui_scale: str = "normal") -> str:
    """
    Light/Dark stylesheet with verified WCAG AA+ contrast applied ONLY
    to ClinSym's own Qt dialogs. Scales typography and control dimensions cleanly with `ui_scale`.
    """
    sf = UI_SCALE_FACTORS.get(normalize_ui_scale(ui_scale), 1.0)
    font_px = max(11, int(round(13 * sf)))
    tab_px = max(11, int(round(13 * sf)))
    chk_sz = max(14, int(round(16 * sf)))
    gb_margin_top = max(14, int(round(16 * sf)))
    gb_pad_top = max(20, int(round(24 * sf)))

    if is_dark:
        bg = "#171717"
        surface = "#202020"
        surface_alt = "#1d1d1d"
        border = "#45464b"
        border_soft = "#35363a"
        text = "#f1f2f4"
        muted = "#b0b3ba"
        accent = "#33AEBF"
        accent_text = "#4ec0d0"
        btn_bg = "#202020"
        btn_hover = "#2c2c2c"
        disabled_bg = "#1a1a1a"
        disabled_txt = "#8d9099"
        danger_txt = "#ff8080"
        danger_bg = "rgba(217, 104, 104, 0.16)"
        danger_border = "rgba(217, 104, 104, 0.45)"
        danger_hover_bg = "rgba(217, 104, 104, 0.26)"
        chevron_file = ASSETS_DIR / "chevron_dark.svg"
    else:
        bg = "#f7f7f6"
        surface = "#ffffff"
        surface_alt = "#f7f7f6"
        border = "#e3e4e7"
        border_soft = "#ededec"
        text = "#202124"
        muted = "#63666c"
        accent = "#33AEBF"
        accent_text = "#1B6F7B"
        btn_bg = "#ffffff"
        btn_hover = "#ededec"
        disabled_bg = "#ededec"
        disabled_txt = "#63666c"
        danger_txt = "#a61e1e"
        danger_bg = "rgba(232, 163, 163, 0.28)"
        danger_border = "rgba(166, 30, 30, 0.40)"
        danger_hover_bg = "rgba(232, 163, 163, 0.44)"
        chevron_file = ASSETS_DIR / "chevron_light.svg"

    # Dark ink on #33AEBF guarantees 6.78–7.13:1 WCAG AA+ in BOTH Light & Dark modes
    sel_text = "#0B1120"
    focus_col = "#4ec0d0" if is_dark else "#1B6F7B"
    check_icon_file = ASSETS_DIR / "check_dark.svg"
    check_img_rule = f'image: url("{check_icon_file.as_posix()}");' if check_icon_file.is_file() else ""
    chevron_rule = f'image: url("{chevron_file.as_posix()}"); width: 12px; height: 12px;' if chevron_file.is_file() else ""

    return f"""
    QDialog, QMainWindow {{
        background-color: {bg};
        color: {text};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        font-size: {font_px}px;
    }}
    QScrollArea, QScrollArea > QWidget > QWidget {{
        background-color: {bg};
        border: none;
    }}
    QLabel {{
        color: {text};
        background-color: transparent;
        font-size: {font_px}px;
    }}
    QLabel[muted="true"] {{
        color: {muted};
    }}
    QGroupBox {{
        background-color: {surface};
        border: 1px solid {border};
        border-radius: 12px;
        margin-top: {gb_margin_top}px;
        padding: {gb_pad_top}px 14px 14px 14px;
        font-weight: 700;
        font-size: {font_px}px;
        color: {text};
    }}
    QGroupBox .QWidget {{
        background-color: transparent;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        top: 0px;
        padding: 0 6px;
        border-radius: 4px;
        background-color: {surface};
        color: {accent_text};
    }}
    QLineEdit, QSpinBox, QTextEdit, QListWidget, QTableWidget {{
        background-color: {surface_alt};
        color: {text};
        border: 1px solid {border};
        border-radius: 7px;
        padding: 3px 10px;
        font-size: {font_px}px;
        selection-background-color: {accent};
        selection-color: {sel_text};
    }}
    QComboBox {{
        background-color: {surface_alt};
        color: {text};
        border: 1px solid {border};
        border-radius: 7px;
        padding: 2px 28px 2px 10px;
        font-size: {font_px}px;
        selection-background-color: {accent};
        selection-color: {sel_text};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
    }}
    QComboBox::down-arrow {{
        {chevron_rule}
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QListWidget:focus {{
        border: 1.5px solid {focus_col};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{
        background-color: {disabled_bg};
        color: {disabled_txt};
        border-color: {border_soft};
    }}
    QComboBox QAbstractItemView {{
        background-color: {surface};
        color: {text};
        border: 1px solid {border};
        selection-background-color: {accent};
        selection-color: {sel_text};
        outline: 0;
        padding: 4px;
        font-size: {font_px}px;
    }}
    QListWidget .QWidget {{
        background-color: transparent;
    }}
    QListWidget::item {{
        border-bottom: 1px solid {border_soft};
        padding: 3px;
    }}
    QListWidget::item:selected {{
        background-color: {surface_alt};
        color: {text};
    }}
    QPushButton {{
        background-color: {btn_bg};
        color: {text};
        border: 1px solid {border};
        border-radius: 8px;
        padding: 5px 14px;
        font-size: {font_px}px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {btn_hover};
        border-color: {accent};
    }}
    QPushButton:pressed {{
        background-color: {surface_alt};
    }}
    QPushButton:disabled {{
        background-color: {disabled_bg};
        color: {disabled_txt};
        border-color: {border_soft};
    }}
    QPushButton[primary="true"] {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00C49A, stop:1 #008E72);
        color: #0B1120;
        border: 1px solid transparent;
        font-weight: 700;
    }}
    QPushButton[primary="true"]:hover {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00D4A7, stop:1 #009B7D);
    }}
    QPushButton[primary="true"]:pressed {{
        background: #008E72;
    }}
    QPushButton[primary="true"]:disabled {{
        background: {disabled_bg};
        color: {disabled_txt};
        border: 1px solid {border_soft};
    }}
    QPushButton[danger="true"] {{
        background-color: {danger_bg};
        color: {danger_txt};
        border: 1px solid {danger_border};
    }}
    QPushButton[danger="true"]:hover {{
        background-color: {danger_hover_bg};
        border-color: {danger_txt};
    }}
    QPushButton[danger="true"]:disabled {{
        background-color: {disabled_bg};
        color: {disabled_txt};
        border-color: {border_soft};
    }}
    QPushButton[support="true"] {{
        background-color: {"#2E2816" if is_dark else "#FFF5D6"};
        color: {"#FFE566" if is_dark else "#6B4500"};
        border: 1px solid {"#806B22" if is_dark else "#D9A404"};
        font-weight: 700;
    }}
    QPushButton[support="true"]:hover {{
        background-color: {"#3B331B" if is_dark else "#FFECAD"};
        border-color: {"#FFE566" if is_dark else "#B58500"};
    }}
    QPushButton:focus,
    QPushButton[primary="true"]:focus,
    QPushButton[danger="true"]:focus,
    QPushButton[support="true"]:focus {{
        border: 2px solid {focus_col};
    }}
    QTabWidget::pane {{
        border: 1px solid {border};
        border-radius: 10px;
        background-color: {bg};
        padding: 6px;
    }}
    QTabBar::tab {{
        background-color: {surface_alt};
        color: {muted};
        border: 1px solid {border};
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 7px 14px;
        margin-right: 3px;
        font-size: {tab_px}px;
        font-weight: 600;
    }}
    QTabBar::tab:selected {{
        background-color: {surface};
        color: {accent_text};
        border-bottom: 2px solid {focus_col};
    }}
    QTabBar::tab:focus {{
        border: 2px solid {focus_col};
    }}
    QCheckBox, QRadioButton {{
        color: {text};
        spacing: 8px;
        font-size: {font_px}px;
        background-color: transparent;
    }}
    QCheckBox:disabled, QRadioButton:disabled {{
        color: {disabled_txt};
    }}
    QCheckBox::indicator {{
        width: {chk_sz}px;
        height: {chk_sz}px;
        border-radius: 4px;
        border: 1.5px solid {border};
        background-color: {surface_alt};
    }}
    QCheckBox:focus::indicator {{
        border-color: {focus_col};
    }}
    QCheckBox::indicator:checked {{
        background-color: {accent};
        border-color: {focus_col};
        {check_img_rule}
    }}
    QCheckBox::indicator:disabled {{
        background-color: {disabled_bg};
        border-color: {border_soft};
    }}
    QProgressBar {{
        border: 1px solid {border};
        border-radius: 6px;
        text-align: center;
        background-color: {surface_alt};
        color: {text};
        font-weight: 700;
        font-size: {font_px}px;
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00C49A, stop:1 #008E72);
        border-radius: 5px;
    }}
    QToolTip {{
        background-color: {surface};
        color: {text};
        border: 1px solid {border};
        padding: 4px 8px;
        border-radius: 6px;
        font-size: {font_px}px;
    }}
    """
