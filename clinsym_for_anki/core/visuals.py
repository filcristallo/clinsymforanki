"""
Clinical Visualizers for ClinSym for Anki:
- Clean, high-contrast, fully localized Arterial Blood Gas (EGA / ABG) range-bar SVG chart
  harmonized with the theme.txt Light/Dark palette, Unicode minus handling, kPa conversion,
  clinically accurate critical thresholds, directional flags, and defensive XML escaping.
- Hemodynamic stability badge helper (localized in IT / EN / ES / FR / DE).
"""

from __future__ import annotations

import math
import re
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from .i18n import normalize_lang, tr


# Single source of truth for clinical vital sign severity thresholds (shared by visuals.py, patient_svg.py, qbank_template.py)
VITAL_THRESHOLDS: dict[str, dict[str, float]] = {
    "pa_sistolica": {"crit_low": 90.0, "warn_low": 100.0, "warn_high": 150.0, "crit_high": 180.0},
    "pa_diastolica": {"crit_low": 50.0, "warn_low": 55.0, "warn_high": 100.0, "crit_high": 115.0},
    "fc": {"crit_low": 45.0, "warn_low": 55.0, "warn_high": 105.0, "crit_high": 130.0},
    "spo2": {"crit_low": 89.0, "warn_low": 94.0},
    "fr": {"crit_low": 10.0, "warn_low": 12.0, "warn_high": 21.0, "crit_high": 26.0},
    "tc": {"crit_low": 35.0, "warn_low": 36.0, "warn_high": 38.0, "crit_high": 40.5},
    "gcs": {"crit_low": 12.0, "warn_low": 15.0},
}

# Physiological clamping bounds for LLM-generated vital signs
VITAL_PHYSIOLOGICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "pa_sistolica": (30.0, 300.0),
    "pa_diastolica": (15.0, 200.0),
    "fc": (20.0, 260.0),
    "fr": (4.0, 70.0),
    "spo2": (40.0, 100.0),
    "tc": (24.0, 44.0),
    "gcs": (3.0, 15.0),
}


def _safe_num(val: Any, default: float) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, (int, float)):
            f = float(val)
            return f if math.isfinite(f) else default
        s = str(val).replace("\u2212", "-").replace("\u2013", "-").replace(",", ".")
        m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
        if m:
            f = float(m.group(0))
            return f if math.isfinite(f) else default
    except Exception:
        pass
    return default


def _parse_optional_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s:
        return None
    s_norm = s.replace("\u2212", "-").replace("\u2013", "-").replace(",", ".")
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s_norm)
    if not m:
        return None
    try:
        f = float(m.group(0))
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def compute_stability_label(vital_signs: dict[str, Any], lang: str = "it") -> tuple[str, str]:
    """Return `(localized_label, tone)` where tone in {'green', 'amber', 'red'}."""
    l = normalize_lang(lang)
    pas = _safe_num(vital_signs.get("pa_sistolica"), 120.0)
    pad = _safe_num(vital_signs.get("pa_diastolica"), 78.0)
    fc = _safe_num(vital_signs.get("fc"), 78.0)
    spo2 = _safe_num(vital_signs.get("spo2"), 97.0)
    fr = _safe_num(vital_signs.get("fr"), 16.0)
    gcs = _safe_num(vital_signs.get("gcs"), 15.0)
    tc = _safe_num(vital_signs.get("tc"), 36.7)

    vt_pas = VITAL_THRESHOLDS["pa_sistolica"]
    vt_pad = VITAL_THRESHOLDS["pa_diastolica"]
    vt_fc = VITAL_THRESHOLDS["fc"]
    vt_spo2 = VITAL_THRESHOLDS["spo2"]
    vt_fr = VITAL_THRESHOLDS["fr"]
    vt_tc = VITAL_THRESHOLDS["tc"]
    vt_gcs = VITAL_THRESHOLDS["gcs"]

    if (
        pas < vt_pas["crit_low"]
        or pas >= vt_pas["crit_high"]
        or pad < vt_pad["crit_low"]
        or pad >= vt_pad["crit_high"]
        or fc > vt_fc["crit_high"]
        or fc < vt_fc["crit_low"]
        or spo2 <= vt_spo2["crit_low"]
        or fr > vt_fr["crit_high"]
        or fr < vt_fr["crit_low"]
        or tc < vt_tc["crit_low"]
        or tc >= vt_tc["crit_high"]
        or gcs <= vt_gcs["crit_low"]
    ):
        return tr(
            l,
            it="INSTABILE • CRITICO",
            en="UNSTABLE • CRITICAL",
            es="INESTABLE • CRÍTICO",
            fr="INSTABLE • CRITIQUE",
            de="INSTABIL • KRITISCH",
        ), "red"
    if (
        pas < vt_pas["warn_low"]
        or pas >= vt_pas["warn_high"]
        or pad < vt_pad["warn_low"]
        or pad >= vt_pad["warn_high"]
        or fc > vt_fc["warn_high"]
        or fc < vt_fc["warn_low"]
        or spo2 <= vt_spo2["warn_low"]
        or fr > vt_fr["warn_high"]
        or fr < vt_fr["warn_low"]
        or tc < vt_tc["warn_low"]
        or tc >= vt_tc["warn_high"]
        or gcs < vt_gcs["warn_low"]
    ):
        return tr(
            l,
            it="ATTENZIONE • VALORI ALTERATI",
            en="CAUTION • ABNORMAL VITALS",
            es="ATENCIÓN • PARÁMETROS ALTERADOS",
            fr="VIGILANCE • CONSTANTES ALTÉRÉES",
            de="ACHTUNG • AUFFÄLLIGE VITALWERTE",
        ), "amber"
    return tr(
        l,
        it="STABILE",
        en="STABLE",
        es="ESTABLE",
        fr="STABLE",
        de="STABIL",
    ), "green"


def _extract_float_from_table(
    valori_tabella: list[dict[str, Any]],
    patterns: tuple[str, ...],
    *,
    exclude_patterns: tuple[str, ...] = (),
    convert_kpa_to_mmhg: bool = False,
) -> float | None:
    for row in valori_tabella or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("parametro") or "").lower()
        if exclude_patterns and any(re.search(ep, name, re.IGNORECASE) for ep in exclude_patterns):
            continue
        if any(re.search(pat, name, re.IGNORECASE) for pat in patterns):
            val = _parse_optional_num(row.get("valore"))
            if val is not None:
                unit_l = f"{row.get('unita') or ''} {row.get('valore') or ''} {name}".lower()
                if convert_kpa_to_mmhg and "kpa" in unit_l:
                    val = round(val * 7.50062, 1)
                return val
    return None


def _parse_optional_gas_mmhg(val: Any, unit_hint: str = "") -> float | None:
    parsed = _parse_optional_num(val)
    if parsed is None:
        return None
    raw_u = f"{val if isinstance(val, str) else ''} {unit_hint}".lower()
    if "kpa" in raw_u:
        return round(parsed * 7.50062, 1)
    return parsed


def render_ega_svg(
    dati_grafico: dict[str, Any] | None = None,
    valori_tabella: list[dict[str, Any]] | None = None,
    is_dark: bool = False,
    lang: str = "it",
) -> str:
    """
    Generate a crisp, localized SVG range chart for Arterial Blood Gas (EGA / ABG):
    pH, PaCO2, PaO2, HCO3-, Base Excess, Lactate.
    Omits missing (`None`) parameters instead of fabricating normal defaults.
    """
    l = normalize_lang(lang)
    dg = dati_grafico if isinstance(dati_grafico, dict) else {}
    tbl = valori_tabella if isinstance(valori_tabella, list) else []
    dg_unit_hint = f"{dg.get('ega_unit') or ''} {dg.get('unit') or ''}"

    ph = _parse_optional_num(dg.get("ega_ph"))
    if ph is None:
        ph = _extract_float_from_table(tbl, (r"\bph\b",))

    paco2 = _parse_optional_gas_mmhg(dg.get("ega_paco2"), dg_unit_hint)
    if paco2 is None:
        paco2 = _extract_float_from_table(tbl, (r"\b(?:paco2|pco2|paco₂|pco₂)\b",), convert_kpa_to_mmhg=True)

    pao2 = _parse_optional_gas_mmhg(dg.get("ega_pao2"), dg_unit_hint)
    if pao2 is None:
        pao2 = _extract_float_from_table(
            tbl,
            (r"\b(?:pao2|po2|pao₂|po₂)\b(?!\s*/\s*fio)",),
            exclude_patterns=(r"\b(?:rapporto|ratio|p/f|pf)\b", r"pao[2₂]\s*/\s*fio"),
            convert_kpa_to_mmhg=True,
        )

    hco3 = _parse_optional_num(dg.get("ega_hco3"))
    if hco3 is None:
        hco3 = _extract_float_from_table(tbl, (r"\b(?:hco3|hco₃|bicarbonat\w*)\b",))

    be = _parse_optional_num(dg.get("ega_be"))
    if be is None:
        be = _extract_float_from_table(
            tbl,
            (r"\b(?:be|sbe|be\s*\((?:ecf|b)\)|base\s*excess|eccesso\s+(?:di\s+)?basi|exceso\s+de\s+bases|exc[èe]s\s+de\s+base|basen[üu]berschuss)\b",),
        )
    if be is None and ph is not None and hco3 is not None:
        be = round((hco3 - 24.4) + (2.3 * 14.0 + 7.7) * (ph - 7.40), 1)

    lac = _parse_optional_num(dg.get("ega_lattati"))
    if lac is None:
        lac = _extract_float_from_table(
            tbl,
            (r"\b(?:lattat\w*|lactat\w*|laktat\w*|lac)\b",),
            exclude_patterns=(r"\bldh\b", r"deidrogenas\w*|dehydrogenas\w*"),
        )

    lbl_be = tr(l, it="Base Excess (BE)", en="Base Excess (BE)", es="Exceso de bases (BE)", fr="Excès de base (BE)", de="Basenüberschuss (BE)")
    lbl_lac = tr(l, it="Lattati", en="Lactate", es="Lactato", fr="Lactates", de="Laktat")
    hdr_title = tr(l, it="EMOGASANALISI ARTERIOSA — PROFILO ACIDO-BASE", en="ARTERIAL BLOOD GAS (ABG) — ACID-BASE PROFILE", es="GASOMETRÍA ARTERIAL — PERFIL ÁCIDO-BASE", fr="GAZ DU SANG ARTÉRIEL — PROFIL ACIDO-BASIQUE", de="ARTERIELLE BLUTGASANALYSE — SÄURE-BASEN-PROFIL")
    hdr_ref = tr(l, it="Riferimento", en="Reference", es="Referencia", fr="Référence", de="Referenz")

    # (name, val, unit, vmin, vmax, n_low, n_high, c_low, c_high, fmt, ref_lbl)
    # Note: Lactate has no critical low threshold (c_low=-1.0); PaO2 hyperoxia on O2 is amber warning, not red critical (c_high=999.0).
    all_specs = [
        ("pH", ph, "", 7.05, 7.65, 7.35, 7.45, 7.25, 7.55, "{:.2f}", "[7.35–7.45]"),
        ("PaCO₂", paco2, "mmHg", 15.0, 85.0, 35.0, 45.0, 22.0, 60.0, "{:.1f}", "[35–45]"),
        ("PaO₂", pao2, "mmHg", 35.0, 150.0, 80.0, 100.0, 60.0, 999.0, "{:.1f}", "[80–100]"),
        ("HCO₃⁻", hco3, "mEq/L", 8.0, 40.0, 22.0, 26.0, 15.0, 34.0, "{:.1f}", "[22–26]"),
        (lbl_be, be, "mEq/L", -18.0, 14.0, -2.0, 2.0, -8.0, 8.0, "{:+.1f}", "[-2–+2]"),
        (lbl_lac, lac, "mmol/L", 0.0, 10.0, 0.0, 2.0, -1.0, 4.0, "{:.1f}", "[≤2.0]"),
    ]
    params = [row for row in all_specs if row[1] is not None]
    if not params:
        return ""

    bg = "#202020" if is_dark else "#FFFFFF"
    border = "#45464B" if is_dark else "#E3E4E7"
    txt = "#F1F2F4" if is_dark else "#202124"
    muted = "#B0B3BA" if is_dark else "#63666C"
    track_bg = "#2E3035" if is_dark else "#EAECEF"
    norm_bg = "rgba(51, 174, 191, 0.28)" if is_dark else "rgba(51, 174, 191, 0.24)"
    norm_border = "#33AEBF"
    ok_col = "#68D98A" if is_dark else "#1B7A38"
    warn_col = "#FFD699" if is_dark else "#9A5B00"
    crit_col = "#FF8080" if is_dark else "#B91C1C"

    row_h = 34
    top_pad = 32
    height = top_pad + len(params) * row_h + 10
    bar_x = 176
    bar_w = 326

    rows_svg: list[str] = []
    for idx, (name, val, unit, vmin, vmax, n_low, n_high, c_low, c_high, fmt, ref_lbl) in enumerate(params):
        cy = top_pad + idx * row_h + 17
        span = max(vmax - vmin, 1e-6)
        nx1 = bar_x + max(0.0, min(1.0, (n_low - vmin) / span)) * bar_w
        nx2 = bar_x + max(0.0, min(1.0, (n_high - vmin) / span)) * bar_w
        pct = max(0.0, min(1.0, (val - vmin) / span))
        vx = bar_x + pct * bar_w

        if val < c_low:
            col = crit_col
            flag = "↓‼"
        elif val > c_high:
            col = crit_col
            flag = "↑‼"
        elif val < n_low or val > n_high:
            col = warn_col
            flag = "↓" if val < n_low else "↑"
        else:
            col = ok_col
            flag = ""

        val_fmt = fmt.format(val)
        off_mark = ""
        if val < vmin:
            off_mark = f'<text x="{bar_x-15}" y="{cy+4}" fill="{col}" font-size="11" font-weight="800">◂</text>'
        elif val > vmax:
            off_mark = f'<text x="{bar_x+bar_w+9}" y="{cy+4}" fill="{col}" font-size="11" font-weight="800">▸</text>'

        val_label = xml_escape(f"{val_fmt} {unit} {flag}".strip())
        rows_svg.append(
            f'<text x="14" y="{cy+4}" fill="{txt}" font-size="12" font-weight="700">{xml_escape(name)}</text>'
            f'<rect x="{bar_x}" y="{cy-5}" width="{bar_w}" height="10" rx="5" fill="{track_bg}"/>'
            f'<rect x="{nx1:.1f}" y="{cy-6}" width="{max(4.0, nx2-nx1):.1f}" height="12" rx="4" fill="{norm_bg}" stroke="{norm_border}" stroke-width="1"/>'
            f'{off_mark}'
            f'<circle cx="{vx:.1f}" cy="{cy}" r="6.0" fill="{col}" stroke="{bg}" stroke-width="1.8"/>'
            f'<text x="{bar_x+bar_w+22}" y="{cy+4}" fill="{col}" font-size="12" font-weight="800">{val_label}</text>'
            f'<text x="748" y="{cy+4}" text-anchor="end" fill="{muted}" font-size="11">{xml_escape(ref_lbl)}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" '
        f'preserveAspectRatio="xMidYMid meet" '
        f'style="width:100%;height:auto;display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">'
        f'<rect x="1" y="1" width="758" height="{height-2}" rx="10" fill="{bg}" stroke="{border}" stroke-width="1.2"/>'
        f'<text x="14" y="21" fill="{muted}" font-size="11" font-weight="800" letter-spacing="0.4">{xml_escape(hdr_title)}</text>'
        f'<text x="748" y="21" text-anchor="end" fill="{muted}" font-size="10.5">{xml_escape(hdr_ref)}</text>'
        f'<line x1="12" y1="28" x2="748" y2="28" stroke="{border}" stroke-width="0.8"/>'
        + "".join(rows_svg)
        + "</svg>"
    )


def _has_any_ega_data(dg: dict[str, Any], tbl: list[dict[str, Any]]) -> bool:
    for k in ("ega_ph", "ega_paco2", "ega_pao2", "ega_hco3", "ega_be", "ega_lattati"):
        if _parse_optional_num(dg.get(k)) is not None:
            return True
    if _extract_float_from_table(
        tbl,
        (
            r"\bph\b",
            r"\b(?:paco2|pco2|paco₂|pco₂)\b",
            r"\b(?:hco3|hco₃|bicarbonat\w*)\b",
            r"\b(?:be|sbe|base\s*excess|eccesso\s+(?:di\s+)?basi|exceso\s+de\s+bases|exc[èe]s\s+de\s+base|basen[üu]berschuss)\b",
        ),
    ) is not None:
        return True
    if _extract_float_from_table(tbl, (r"\b(?:pao2|po2|pao₂|po₂)\b(?!\s*/\s*fio)",), exclude_patterns=(r"\b(?:rapporto|ratio|p/f|pf)\b",)) is not None:
        return True
    if _extract_float_from_table(tbl, (r"\b(?:lattat\w*|lactat\w*|laktat\w*|lac)\b",), exclude_patterns=(r"\bldh\b", r"deidrogenas\w*|dehydrogenas\w*")) is not None:
        return True
    return False


def get_report_ega_svg(report: dict[str, Any], is_dark: bool = False, lang: str = "it") -> str | None:
    if not isinstance(report, dict):
        return None
    tit = str(report.get("titolo_esame") or "").lower()
    cat = str(report.get("categoria") or "").lower()
    tg = str(report.get("tipo_grafico") or "").lower()
    # Never mislabel a purely venous blood gas (VBG) as Arterial Blood Gas
    if re.search(r"\b(?:venos\w*|venous|veineu\w*|venös\w*|vbg)\b", f"{tit} {cat}") and not re.search(r"\barteri\w*\b", f"{tit} {cat}"):
        return None
    is_ega = (
        tg == "ega"
        or "emogas" in tit
        or "emogas" in cat
        or bool(re.search(r"\b(?:ega|abg|bga|blood\s+gas|gasometr[íi]a|gaz\s+du\s+sang|blutgas\w*)\b", f"{tit} {cat}"))
    )
    if not is_ega:
        return None
    dg = report.get("dati_grafico") if isinstance(report.get("dati_grafico"), dict) else {}
    tbl = report.get("valori_tabella") if isinstance(report.get("valori_tabella"), list) else []
    if not _has_any_ega_data(dg, tbl):
        return None
    return render_ega_svg(dg, tbl, is_dark=is_dark, lang=lang)
