#!/usr/bin/env python3
"""
Generate a minimal, editorial 6-slide 16:9 (1920x1080) promotional carousel
for ClinSym for Anki (English).

Run headless with:
    QT_QPA_PLATFORM=offscreen python3 scripts/generate_promo_carousel.py

Outputs PNG slides into docs/promo/:
    01_hero.png
    02_patients_svg.png
    03_workup_abg.png
    04_qbank_discussion.png
    05_rag_tutor.png
    06_cta_install.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from PyQt6.QtCore import QByteArray, QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QApplication

from clinsym_for_anki.core.patient_svg import render_patient_svg


WIDTH = 1920
HEIGHT = 1080

OUT_DIR = REPO_ROOT / "docs" / "promo"
SCREENSHOTS_DIR = REPO_ROOT / "docs" / "screenshots"
ASSETS_DIR = REPO_ROOT / "clinsym_for_anki" / "assets"

# Restrained dark editorial palette aligned with clinsym_for_anki/ui/theme.py
BG_TOP = QColor("#101216")
BG_BOT = QColor("#14171C")
SURFACE = QColor("#181B21")
BORDER = QColor("#272C36")
DIVIDER = QColor("#252A34")

FG_PRIMARY = QColor("#F3F5F8")
FG_SECONDARY = QColor("#A6AEBC")
FG_MUTED = QColor("#767E8E")

EMERALD = QColor("#00C49A")
EMERALD_DARK = QColor("#008E72")
DARK_INK = QColor("#091318")

FONT_DISPLAY = "SF Pro Display"
FONT_TEXT = "SF Pro Text"
FONT_MONO = "SF Mono"


def make_font(
    family: str,
    px: int,
    weight: QFont.Weight = QFont.Weight.Normal,
    letter_spacing_px: float = 0.0,
) -> QFont:
    f = QFont(family)
    f.setPixelSize(px)
    f.setWeight(weight)
    if letter_spacing_px != 0.0:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing_px)
    return f


def load_dark_logo_renderer() -> QSvgRenderer:
    raw = (ASSETS_DIR / "logo_universal.svg").read_text(encoding="utf-8")
    raw = raw.replace(".brand-main { fill: #202124; }", ".brand-main { fill: #F3F5F8; }")
    raw = raw.replace(".brand-accent { fill: #1B6F7B; }", ".brand-accent { fill: #4EC0D0; }")
    return QSvgRenderer(QByteArray(raw.encode("utf-8")))


def load_cropped_screenshot(filename: str) -> QImage:
    """Load macOS screenshot from docs/screenshots and crop tightly to the window frame."""
    img = QImage(str(SCREENSHOTS_DIR / filename))
    if img.isNull():
        raise FileNotFoundError(f"Could not load screenshot: {filename}")
    return img.copy(88, 58, 1824, 1340)


def new_canvas() -> tuple[QImage, QPainter]:
    img = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    return img, p


def draw_background(p: QPainter) -> None:
    grad = QLinearGradient(0, 0, 0, HEIGHT)
    grad.setColorAt(0.0, BG_TOP)
    grad.setColorAt(1.0, BG_BOT)
    p.fillRect(0, 0, WIDTH, HEIGHT, QBrush(grad))


def draw_soft_shadow(
    p: QPainter,
    rect: QRectF,
    radius: float,
    *,
    layers: int = 10,
    spread: float = 34.0,
    offset_y: float = 18.0,
    max_alpha: int = 44,
) -> None:
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(layers, 0, -1):
        t = i / layers
        pad = spread * t
        r = rect.adjusted(-pad, -pad * 0.55 + offset_y * t, pad, pad + offset_y * t)
        alpha = int(max_alpha * ((1.0 - t) ** 1.8 + 0.12))
        p.setBrush(QColor(0, 0, 0, min(255, alpha)))
        p.drawRoundedRect(r, radius + pad * 0.35, radius + pad * 0.35)
    p.restore()


def draw_wrapped_text(
    p: QPainter,
    rect: QRectF,
    text: str,
    *,
    font: QFont,
    color: QColor,
    align: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft,
) -> QRectF:
    p.save()
    p.setFont(font)
    p.setPen(color)
    flags = int(align | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
    br = p.boundingRect(rect, flags, text)
    p.drawText(rect, flags, text)
    p.restore()
    return br


def draw_cta_button(
    p: QPainter,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    font: QFont,
) -> None:
    rect = QRectF(x, y, w, h)
    p.save()
    grad = QLinearGradient(x, y, x + w, y + h)
    grad.setColorAt(0.0, EMERALD)
    grad.setColorAt(1.0, EMERALD_DARK)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(grad))
    p.drawRoundedRect(rect, h / 2.0, h / 2.0)

    p.setFont(font)
    p.setPen(DARK_INK)
    p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
    p.restore()


def draw_framed_screenshot(
    p: QPainter,
    img: QImage,
    target_rect: QRectF,
    *,
    radius: float = 16.0,
    shadow_alpha: int = 48,
) -> QRectF:
    iw, ih = img.width(), img.height()
    scale = min(target_rect.width() / iw, target_rect.height() / ih)
    dw, dh = iw * scale, ih * scale
    dx = target_rect.x() + (target_rect.width() - dw) / 2.0
    dy = target_rect.y() + (target_rect.height() - dh) / 2.0
    draw_rect = QRectF(dx, dy, dw, dh)

    draw_soft_shadow(p, draw_rect, radius, layers=10, spread=32, offset_y=18, max_alpha=shadow_alpha)

    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(draw_rect, radius, radius)
    p.setClipPath(clip)
    p.drawImage(draw_rect, img)
    p.restore()

    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(255, 255, 255, 32), 1.2))
    p.drawRoundedRect(draw_rect, radius, radius)
    p.restore()
    return draw_rect


def draw_editorial_list(
    p: QPainter,
    x: float,
    start_y: float,
    w: float,
    items: list[tuple[str, str]],
) -> None:
    """Draw minimal editorial rows separated by crisp 1px hairline rules."""
    f_title = make_font(FONT_DISPLAY, 24, QFont.Weight.DemiBold, -0.3)
    f_body = make_font(FONT_TEXT, 19, QFont.Weight.Normal)

    y = start_y
    for idx, (title, body) in enumerate(items):
        if idx > 0:
            p.save()
            p.setPen(QPen(DIVIDER, 1.0))
            p.drawLine(QPointF(x, y), QPointF(x + w, y))
            p.restore()
            y += 28.0

        t_br = draw_wrapped_text(p, QRectF(x, y, w, 40), title, font=f_title, color=FG_PRIMARY)
        b_br = draw_wrapped_text(p, QRectF(x, y + t_br.height() + 8.0, w, 100), body, font=f_body, color=FG_SECONDARY)
        y = y + t_br.height() + 8.0 + b_br.height() + 28.0


# =============================================================================
# SLIDE 1 — HERO
# =============================================================================
def build_slide_01_hero(logo: QSvgRenderer) -> QImage:
    img, p = new_canvas()
    draw_background(p)

    lx = 88.0
    lw = 736.0

    # Integrated brand mark above hero headline (optically centered against right window)
    logo_w = 210.0
    logo_h = logo_w * (44.0 / 180.0)
    logo.render(p, QRectF(lx - 2.0, 268.0, logo_w, logo_h))

    f_h1 = make_font(FONT_DISPLAY, 64, QFont.Weight.Bold, -1.5)
    h1_br = draw_wrapped_text(
        p,
        QRectF(lx, 348, lw, 220),
        "Turn your Anki flashcards into a clinical Qbank.",
        font=f_h1,
        color=FG_PRIMARY,
    )

    f_sub = make_font(FONT_TEXT, 23, QFont.Weight.Normal)
    sub_y = 348.0 + h1_br.height() + 26.0
    sub_br = draw_wrapped_text(
        p,
        QRectF(lx, sub_y, lw - 10, 120),
        "Generate realistic patient vignettes from your own decks — "
        "with vitals, procedural patients, labs, and an AI Tutor.",
        font=f_sub,
        color=FG_SECONDARY,
    )

    cta_y = sub_y + sub_br.height() + 42.0
    f_cta = make_font(FONT_DISPLAY, 21, QFont.Weight.Bold, -0.2)
    draw_cta_button(p, lx, cta_y, 336, 58, "AnkiWeb  ·  665532096", font=f_cta)

    f_meta = make_font(FONT_TEXT, 16, QFont.Weight.Normal)
    draw_wrapped_text(
        p,
        QRectF(lx + 2, cta_y + 78.0, lw, 32),
        "Free & open source  ·  Zero dependencies  ·  macOS, Windows, Linux",
        font=f_meta,
        color=FG_MUTED,
    )

    shot = load_cropped_screenshot("clinical_vignette.png")
    draw_framed_screenshot(p, shot, QRectF(864, 94, 976, 892), radius=18, shadow_alpha=52)

    p.end()
    return img


# =============================================================================
# SLIDE 2 — PROCEDURAL SVG PATIENTS SHOWCASE (6 REAL PATIENTS)
# =============================================================================
def build_slide_02_patients_svg() -> QImage:
    img, p = new_canvas()
    draw_background(p)

    # Clean top-left editorial heading drawn below with centered gallery metrics

    patients_spec: list[dict[str, Any]] = [
        {
            "title": "EMS Stretcher",
            "caption": "58M · Reservoir O₂, ECG, NIBP",
            "paziente": {
                "iniziali": "R.M.",
                "eta": 58,
                "sesso": "M",
                "peso_kg": 82,
                "altezza_cm": 176,
                "postura_decubito": "stretcher",
                "reparto": "EMS / Trauma Bay",
                "codice_triage": "Red",
                "colorito_cute": "pale and diaphoretic",
                "aspetto_generale": "acute distress",
            },
            "parametri_vitali": {
                "pa_sistolica": 86,
                "fc": 126,
                "fr": 26,
                "spo2": 90,
                "tc": 36.4,
                "gcs": 14,
                "ossigenoterapia_ingresso": "non-rebreather reservoir mask 15 L/min",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Pale, clammy skin with diaphoresis and sinus tachycardia."
            },
        },
        {
            "title": "ICU Semi-Fowler",
            "caption": "67F · CPAP/NIV, cyanosis",
            "paziente": {
                "iniziali": "A.S.",
                "eta": 67,
                "sesso": "F",
                "peso_kg": 74,
                "altezza_cm": 162,
                "postura_decubito": "semi-fowler orthopneic",
                "reparto": "ICU",
                "codice_triage": "Red",
                "colorito_cute": "middle eastern, lip cyanosis",
                "aspetto_generale": "severe dyspnea",
            },
            "parametri_vitali": {
                "pa_sistolica": 148,
                "fc": 114,
                "fr": 32,
                "spo2": 86,
                "tc": 37.1,
                "gcs": 15,
                "ossigenoterapia_ingresso": "CPAP NIV",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Orthopneic patient with central cyanosis and accessory muscle use."
            },
        },
        {
            "title": "Ward Bed · DVT",
            "caption": "49M · Left calf DVT, nasal O₂",
            "paziente": {
                "iniziali": "K.O.",
                "eta": 49,
                "sesso": "M",
                "peso_kg": 86,
                "altezza_cm": 180,
                "postura_decubito": "supine in bed",
                "reparto": "Internal Medicine",
                "colorito_cute": "dark-skinned black man",
                "aspetto_generale": "alert and oriented",
            },
            "parametri_vitali": {
                "pa_sistolica": 126,
                "fc": 96,
                "fr": 18,
                "spo2": 95,
                "tc": 37.2,
                "gcs": 15,
                "ossigenoterapia_ingresso": "nasal cannula 2 L/min",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Unilateral left calf swelling with warmth and erythema."
            },
        },
        {
            "title": "Outpatient Chair",
            "caption": "27F · Malar rash, room air",
            "paziente": {
                "iniziali": "C.L.",
                "eta": 27,
                "sesso": "F",
                "peso_kg": 58,
                "altezza_cm": 167,
                "postura_decubito": "seated on chair",
                "reparto": "Rheumatology Clinic",
                "colorito_cute": "fair-skinned",
                "aspetto_generale": "comfortable",
            },
            "parametri_vitali": {
                "pa_sistolica": 118,
                "fc": 76,
                "fr": 15,
                "spo2": 99,
                "tc": 36.8,
                "gcs": 15,
                "ossigenoterapia_ingresso": "room air",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Prominent butterfly malar rash across cheeks and nasal bridge, no peripheral edema."
            },
        },
        {
            "title": "Pediatric · Standing",
            "caption": "7F · Febrile, petechiae",
            "paziente": {
                "iniziali": "M.L.",
                "eta": 7,
                "sesso": "F",
                "peso_kg": 24,
                "altezza_cm": 122,
                "postura_decubito": "standing",
                "reparto": "Pediatric Clinic",
                "colorito_cute": "east asian, flushed febrile cheeks",
                "aspetto_generale": "alert and cooperative",
            },
            "parametri_vitali": {
                "pa_sistolica": 102,
                "fc": 116,
                "fr": 22,
                "spo2": 98,
                "tc": 38.9,
                "gcs": 15,
                "ossigenoterapia_ingresso": "room air",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Non-blanching petechiae on both lower limbs, no meningeal signs."
            },
        },
        {
            "title": "Wheelchair · Jaundice",
            "caption": "78M · Scleral & skin jaundice",
            "paziente": {
                "iniziali": "G.B.",
                "eta": 78,
                "sesso": "M",
                "peso_kg": 69,
                "altezza_cm": 172,
                "postura_decubito": "wheelchair",
                "reparto": "Hepatology Clinic",
                "colorito_cute": "diffuse yellow skin and scleral jaundice",
                "aspetto_generale": "fatigued",
            },
            "parametri_vitali": {
                "pa_sistolica": 124,
                "fc": 74,
                "fr": 16,
                "spo2": 97,
                "tc": 36.6,
                "gcs": 15,
                "ossigenoterapia_ingresso": "room air",
            },
            "vignetta_clinica": {
                "esame_obiettivo": "Marked jaundice of skin and sclera, soft abdomen."
            },
        },
    ]

    # 6 equal cards spanning x = 64 .. 1856 (width = 1792), optically centered vertically
    margin_x = 64.0
    gap = 20.0
    card_w = (WIDTH - 2 * margin_x - 5 * gap) / 6.0  # 282.0 px
    svg_pad = 10.0
    svg_w = card_w - 2 * svg_pad  # 262.0 px
    svg_h = svg_w * (436.0 / 280.0)  # 408.0 px
    card_h = svg_pad + svg_h + 114.0  # 532.0 px

    header_y = 186.0
    f_h1 = make_font(FONT_DISPLAY, 54, QFont.Weight.Bold, -1.2)
    draw_wrapped_text(
        p,
        QRectF(margin_x, header_y, 1400, 72),
        "Procedural clinical patients",
        font=f_h1,
        color=FG_PRIMARY,
    )

    f_sub = make_font(FONT_TEXT, 22, QFont.Weight.Normal)
    draw_wrapped_text(
        p,
        QRectF(margin_x, header_y + 72.0, 1600, 38),
        "Posture, care setting, demographics, oxygen therapy, monitoring, and clinical signs — generated from each case.",
        font=f_sub,
        color=FG_SECONDARY,
    )

    card_y = 346.0
    f_ctitle = make_font(FONT_DISPLAY, 20, QFont.Weight.DemiBold, -0.3)
    f_ccap = make_font(FONT_TEXT, 14, QFont.Weight.Normal)

    for idx, spec in enumerate(patients_spec):
        cx = margin_x + idx * (card_w + gap)
        rect = QRectF(cx, card_y, card_w, card_h)

        # Clean flat editorial card (1px border, subtle shadow, zero colored top stripes)
        draw_soft_shadow(p, rect, 16.0, layers=6, spread=16, offset_y=10, max_alpha=24)
        p.save()
        p.setBrush(SURFACE)
        p.setPen(QPen(BORDER, 1.0))
        p.drawRoundedRect(rect, 16.0, 16.0)
        p.restore()

        svg_str = render_patient_svg(
            spec["paziente"],
            spec["parametri_vitali"],
            spec["vignetta_clinica"],
            is_dark=True,
            lang="en",
        )
        renderer = QSvgRenderer(QByteArray(svg_str.encode("utf-8")))
        if not renderer.isValid():
            raise RuntimeError(f"Invalid SVG rendered for patient {spec['title']}")

        svg_rect = QRectF(cx + svg_pad, card_y + svg_pad, svg_w, svg_h)
        p.save()
        clip = QPainterPath()
        clip.addRoundedRect(svg_rect, 10.0, 10.0)
        p.setClipPath(clip)
        renderer.render(p, svg_rect)
        p.restore()

        # Minimal 2-line caption (zero badges or pills)
        info_y = svg_rect.bottom() + 20.0
        draw_wrapped_text(
            p,
            QRectF(cx + 18.0, info_y, card_w - 36.0, 30.0),
            spec["title"],
            font=f_ctitle,
            color=FG_PRIMARY,
        )
        draw_wrapped_text(
            p,
            QRectF(cx + 18.0, info_y + 32.0, card_w - 36.0, 42.0),
            spec["caption"],
            font=f_ccap,
            color=FG_MUTED,
        )

    p.end()
    return img


# =============================================================================
# SLIDE 3 — ABG / WORKUP / OPEN-ACCESS IMAGING
# =============================================================================
def build_slide_03_workup_abg() -> QImage:
    img, p = new_canvas()
    draw_background(p)

    shot = load_cropped_screenshot("abg_workup.png")
    draw_framed_screenshot(p, shot, QRectF(76, 94, 1044, 892), radius=18, shadow_alpha=52)

    rx = 1176.0
    rw = WIDTH - rx - 80.0  # 664 px

    f_h1 = make_font(FONT_DISPLAY, 48, QFont.Weight.Bold, -1.1)
    h1_br = draw_wrapped_text(
        p,
        QRectF(rx, 236, rw, 160),
        "Visual ABG, lab panels,\nand clinical imaging",
        font=f_h1,
        color=FG_PRIMARY,
    )

    items = [
        (
            "Visual ABG chart",
            "Acid-base profile with reference ranges, directional flags, and structured summary at a glance.",
        ),
        (
            "Case-targeted lab panels",
            "Clinically relevant blood work with exact units, normal intervals, and abnormal highlights.",
        ),
        (
            "Open-Access clinical imaging",
            "Anti-spoiler X-rays, ECGs, and photos from Wikimedia Commons & NIH Open-i with dual-view pairing.",
        ),
    ]
    draw_editorial_list(p, rx, 236.0 + h1_br.height() + 46.0, rw, items)

    p.end()
    return img


# =============================================================================
# SLIDE 4 — INTERACTIVE QBANK & DIFFERENTIAL DISCUSSION
# =============================================================================
def build_slide_04_qbank_discussion() -> QImage:
    img, p = new_canvas()
    draw_background(p)

    lx = 80.0
    lw = 640.0

    f_h1 = make_font(FONT_DISPLAY, 48, QFont.Weight.Bold, -1.1)
    h1_br = draw_wrapped_text(
        p,
        QRectF(lx, 236, lw, 160),
        "Active clinical reasoning, one case at a time",
        font=f_h1,
        color=FG_PRIMARY,
    )

    items = [
        (
            "Full study control",
            "Filter by card state, exclude suspended cards, and switch difficulty, question type, or language live.",
        ),
        (
            "Exam-grade workflow",
            "Right-click strike-out, text highlighting, clinical hints, and keyboard shortcuts (A–E, V, H, K).",
        ),
        (
            "Differential synthesis",
            "Complete A–E explanations with direct links back to your source flashcards in Anki Browse.",
        ),
    ]
    draw_editorial_list(p, lx, 236.0 + h1_br.height() + 46.0, lw, items)

    shot_q = load_cropped_screenshot("clinical_question.png")
    shot_d = load_cropped_screenshot("clinical_discussion.png")

    draw_framed_screenshot(p, shot_q, QRectF(768, 92, 816, 600), radius=16, shadow_alpha=46)
    draw_framed_screenshot(p, shot_d, QRectF(1024, 390, 820, 602), radius=16, shadow_alpha=64)

    p.end()
    return img


# =============================================================================
# SLIDE 5 — VERIFIED GUIDELINES, LOCAL RAG & AI TUTOR
# =============================================================================
def build_slide_05_rag_tutor() -> QImage:
    img, p = new_canvas()
    draw_background(p)

    lx = 80.0
    lw = 640.0

    f_h1 = make_font(FONT_DISPLAY, 48, QFont.Weight.Bold, -1.1)
    h1_br = draw_wrapped_text(
        p,
        QRectF(lx, 236, lw, 160),
        "Verified guidelines, local RAG, and an AI Tutor",
        font=f_h1,
        color=FG_PRIMARY,
    )

    items = [
        (
            "Google Search Grounding",
            "Real clickable guideline references (NICE, ESC, AHA, CDC, WHO) verified natively — no web scraping.",
        ),
        (
            "Zero-dependency local RAG",
            "Index your own PDFs, DOCX, Markdown, and lecture notes locally with SQLite FTS5 + Gemini embeddings.",
        ),
        (
            "In-case Clinical AI Tutor",
            "Contextual chat on differentials, cutoffs, and management with structured Markdown and offline LaTeX.",
        ),
    ]
    draw_editorial_list(p, lx, 236.0 + h1_br.height() + 46.0, lw, items)

    shot_ref = load_cropped_screenshot("clinical_references.png")
    shot_tut = load_cropped_screenshot("clinical_tutor.png")

    draw_framed_screenshot(p, shot_ref, QRectF(768, 92, 816, 600), radius=16, shadow_alpha=46)
    draw_framed_screenshot(p, shot_tut, QRectF(1024, 390, 820, 602), radius=16, shadow_alpha=64)

    p.end()
    return img


# =============================================================================
# SLIDE 6 — MINIMAL CLOSING CTA
# =============================================================================
def build_slide_06_cta_install(logo: QSvgRenderer) -> QImage:
    img, p = new_canvas()
    draw_background(p)

    # Optically centered ClinSym logo lockup (artwork occupies x=2..140 of 180 viewBox -> +31px offset)
    center_logo_w = 290.0
    center_logo_h = center_logo_w * (44.0 / 180.0)
    logo.render(p, QRectF((WIDTH - center_logo_w) / 2.0 + 31.0, 168.0, center_logo_w, center_logo_h))

    f_h1 = make_font(FONT_DISPLAY, 62, QFont.Weight.Bold, -1.4)
    draw_wrapped_text(
        p,
        QRectF(200, 278, WIDTH - 400, 170),
        "Study medicine like on the wards,\nright inside Anki.",
        font=f_h1,
        color=FG_PRIMARY,
        align=Qt.AlignmentFlag.AlignHCenter,
    )

    f_sub = make_font(FONT_TEXT, 23, QFont.Weight.Normal)
    draw_wrapped_text(
        p,
        QRectF(320, 450, WIDTH - 640, 56),
        "Free, open source, and yours forever.",
        font=f_sub,
        color=FG_SECONDARY,
        align=Qt.AlignmentFlag.AlignHCenter,
    )

    # 4 quiet minimal cards (no colored stripes, no icons)
    specs = [
        ("Open Source", "AGPL v3 · No paywalls"),
        ("Privacy-First", "No servers · No telemetry"),
        ("Zero Dependencies", "macOS · Windows · Linux"),
        ("5 Languages", "EN · IT · ES · FR · DE"),
    ]

    margin_x = 160.0
    gap = 24.0
    cw = (WIDTH - 2 * margin_x - 3 * gap) / 4.0  # 382 px
    cy = 556.0
    ch = 136.0

    f_ct = make_font(FONT_DISPLAY, 22, QFont.Weight.DemiBold, -0.3)
    f_cb = make_font(FONT_TEXT, 17, QFont.Weight.Normal)

    for i, (title, sub) in enumerate(specs):
        x = margin_x + i * (cw + gap)
        rect = QRectF(x, cy, cw, ch)
        p.save()
        p.setBrush(SURFACE)
        p.setPen(QPen(BORDER, 1.0))
        p.drawRoundedRect(rect, 16.0, 16.0)
        p.restore()

        draw_wrapped_text(
            p,
            QRectF(x + 24, cy + 34, cw - 48, 34),
            title,
            font=f_ct,
            color=FG_PRIMARY,
            align=Qt.AlignmentFlag.AlignHCenter,
        )
        draw_wrapped_text(
            p,
            QRectF(x + 24, cy + 74, cw - 48, 34),
            sub,
            font=f_cb,
            color=FG_MUTED,
            align=Qt.AlignmentFlag.AlignHCenter,
        )

    # Primary CTA button
    cta_w = 456.0
    cta_h = 68.0
    f_cta = make_font(FONT_DISPLAY, 23, QFont.Weight.Bold, -0.3)
    draw_cta_button(
        p,
        (WIDTH - cta_w) / 2.0,
        764.0,
        cta_w,
        cta_h,
        "Install on AnkiWeb  ·  665532096",
        font=f_cta,
    )

    # Clean plain monospace GitHub URL (no border box, no Tools -> Add-ons line)
    f_gh = make_font(FONT_MONO, 18, QFont.Weight.Normal, 0.2)
    draw_wrapped_text(
        p,
        QRectF(300, 868.0, WIDTH - 600, 36),
        "github.com/filcristallo/clinsymforanki",
        font=f_gh,
        color=FG_MUTED,
        align=Qt.AlignmentFlag.AlignHCenter,
    )

    p.end()
    return img


def main() -> int:
    _app = QApplication(sys.argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logo = load_dark_logo_renderer()

    builders = [
        ("01_hero.png", lambda: build_slide_01_hero(logo)),
        ("02_patients_svg.png", build_slide_02_patients_svg),
        ("03_workup_abg.png", build_slide_03_workup_abg),
        ("04_qbank_discussion.png", build_slide_04_qbank_discussion),
        ("05_rag_tutor.png", build_slide_05_rag_tutor),
        ("06_cta_install.png", lambda: build_slide_06_cta_install(logo)),
    ]

    for filename, fn in builders:
        out_path = OUT_DIR / filename
        img = fn()
        ok = img.save(str(out_path), "PNG")
        if not ok:
            raise RuntimeError(f"Failed to save {out_path}")
        print(f"Generated {out_path.relative_to(REPO_ROOT)} ({img.width()}x{img.height()})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
