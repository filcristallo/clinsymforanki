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


def parse_age_years(val: Any, default: float = 54.0) -> float:
    """Parse patient age into years (handling months/weeks/days in IT/EN/ES/FR/DE)."""
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return max(0.01, min(105.0, f)) if math.isfinite(f) else default
    s = str(val).strip()
    if not s:
        return default
    m = re.search(r"\d+(?:[.,]\d+)?", s)
    if not m:
        return default
    try:
        num = float(m.group(0).replace(",", "."))
    except ValueError:
        return default
    if not math.isfinite(num):
        return default
    sl = s.lower()
    if re.search(r"\b(?:mes[ei]|months?|mois|monat\w*|mo)\b", sl):
        num = num / 12.0
    elif re.search(r"\b(?:settiman\w*|weeks?|semanas?|semaines?|wochen?)\b", sl):
        num = num / 52.0
    elif re.search(r"\b(?:giorn\w*|days?|d[ií]as?|jours?|tagen?)\b", sl):
        num = num / 365.0
    return max(0.01, min(105.0, num))


# PALS/PEWS age-banded pediatric vital sign thresholds (<12 years)
PEDIATRIC_VITAL_THRESHOLDS: tuple[tuple[float, dict[str, dict[str, float]]], ...] = (
    (
        1.0,
        {
            "pa_sistolica": {"crit_low": 70.0, "warn_low": 75.0, "warn_high": 110.0, "crit_high": 125.0},
            "pa_diastolica": {"crit_low": 35.0, "warn_low": 40.0, "warn_high": 70.0, "crit_high": 85.0},
            "fc": {"crit_low": 90.0, "warn_low": 100.0, "warn_high": 165.0, "crit_high": 190.0},
            "fr": {"crit_low": 20.0, "warn_low": 25.0, "warn_high": 55.0, "crit_high": 65.0},
        },
    ),
    (
        3.0,
        {
            "pa_sistolica": {"crit_low": 72.0, "warn_low": 80.0, "warn_high": 115.0, "crit_high": 130.0},
            "pa_diastolica": {"crit_low": 38.0, "warn_low": 45.0, "warn_high": 75.0, "crit_high": 90.0},
            "fc": {"crit_low": 75.0, "warn_low": 85.0, "warn_high": 145.0, "crit_high": 165.0},
            "fr": {"crit_low": 16.0, "warn_low": 20.0, "warn_high": 38.0, "crit_high": 46.0},
        },
    ),
    (
        6.0,
        {
            "pa_sistolica": {"crit_low": 76.0, "warn_low": 84.0, "warn_high": 120.0, "crit_high": 135.0},
            "pa_diastolica": {"crit_low": 40.0, "warn_low": 48.0, "warn_high": 78.0, "crit_high": 95.0},
            "fc": {"crit_low": 65.0, "warn_low": 75.0, "warn_high": 130.0, "crit_high": 150.0},
            "fr": {"crit_low": 14.0, "warn_low": 18.0, "warn_high": 32.0, "crit_high": 38.0},
        },
    ),
    (
        12.0,
        {
            "pa_sistolica": {"crit_low": 82.0, "warn_low": 90.0, "warn_high": 130.0, "crit_high": 145.0},
            "pa_diastolica": {"crit_low": 45.0, "warn_low": 52.0, "warn_high": 85.0, "crit_high": 100.0},
            "fc": {"crit_low": 55.0, "warn_low": 65.0, "warn_high": 118.0, "crit_high": 138.0},
            "fr": {"crit_low": 12.0, "warn_low": 15.0, "warn_high": 26.0, "crit_high": 32.0},
        },
    ),
)


def get_vital_thresholds(age_years: float | None = None) -> dict[str, dict[str, float]]:
    """Return age-appropriate vital sign thresholds (PALS/PEWS for <12y, adult `VITAL_THRESHOLDS` otherwise)."""
    if age_years is None or not math.isfinite(age_years) or age_years >= 12.0:
        return VITAL_THRESHOLDS
    for max_age, band in PEDIATRIC_VITAL_THRESHOLDS:
        if age_years < max_age:
            return {
                **VITAL_THRESHOLDS,
                **band,
            }
    return VITAL_THRESHOLDS


def compute_stability_label(
    vital_signs: dict[str, Any],
    lang: str = "it",
    age_years: float | None = None,
) -> tuple[str, str]:
    """Return `(localized_label, tone)` where tone in {'green', 'amber', 'red'}."""
    l = normalize_lang(lang)
    vt = get_vital_thresholds(age_years)
    vt_pas = vt["pa_sistolica"]
    vt_pad = vt["pa_diastolica"]
    vt_fc = vt["fc"]
    vt_spo2 = vt["spo2"]
    vt_fr = vt["fr"]
    vt_tc = vt["tc"]
    vt_gcs = vt["gcs"]

    is_ped = age_years is not None and math.isfinite(age_years) and age_years < 12.0
    def_pas = round((vt_pas["warn_low"] + vt_pas["warn_high"]) * 0.5, 1) if is_ped else 120.0
    def_pad = round((vt_pad["warn_low"] + vt_pad["warn_high"]) * 0.5, 1) if is_ped else 78.0
    def_fc = round((vt_fc["warn_low"] + vt_fc["warn_high"]) * 0.5, 1) if is_ped else 78.0
    def_fr = round((vt_fr["warn_low"] + vt_fr["warn_high"]) * 0.5, 1) if is_ped else 16.0

    pas = _safe_num(vital_signs.get("pa_sistolica"), def_pas)
    pad = _safe_num(vital_signs.get("pa_diastolica"), def_pad)
    fc = _safe_num(vital_signs.get("fc"), def_fc)
    spo2 = _safe_num(vital_signs.get("spo2"), 97.0)
    fr = _safe_num(vital_signs.get("fr"), def_fr)
    gcs = _safe_num(vital_signs.get("gcs"), 15.0)
    tc = _safe_num(vital_signs.get("tc"), 36.7)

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


_EGA_BOUNDS: dict[str, tuple[float, float]] = {
    "ph": (6.5, 7.9),
    "paco2": (5.0, 200.0),
    "pao2": (10.0, 700.0),
    "hco3": (2.0, 80.0),
    "be": (-40.0, 40.0),
    "lac": (0.0, 35.0),
}

_PH_EXCLUDE: tuple[str, ...] = (
    r"\b(?:urin\w*|harn\w*|gastric\w*|g[aá]stric\w*|fecal\w*|stool|pleur\w*|ascit\w*|liquor|csf|synovial\w*|vaginal\w*)\b",
)

_LAC_EXCLUDE: tuple[str, ...] = (
    r"\bldh\b",
    r"deidrogenas\w*|dehydrogenas\w*",
    r"\b(?:lupus|anticoag\w*|antifosfolipid\w*|antiphospholipid\w*)\b",
)


def _ega_in_bounds(val: float | None, key: str) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    lo, hi = _EGA_BOUNDS[key]
    return val if lo <= val <= hi else None


def _find_table_row_info(
    valori_tabella: list[dict[str, Any]],
    patterns: tuple[str, ...],
    *,
    exclude_patterns: tuple[str, ...] = (),
) -> tuple[float | None, str]:
    """Return `(raw_numeric_value, lowercased_unit_hint)` for the first matching table row."""
    for row in valori_tabella or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("parametro") or "").lower()
        if exclude_patterns and any(re.search(ep, name, re.IGNORECASE) for ep in exclude_patterns):
            continue
        if any(re.search(pat, name, re.IGNORECASE) for pat in patterns):
            raw_val = _parse_optional_num(row.get("valore"))
            unit_l = f"{row.get('unita') or ''} {row.get('valore') or ''} {name}".lower()
            return raw_val, unit_l
    return None, ""


def _extract_ega_values(
    dg: dict[str, Any],
    tbl: list[dict[str, Any]],
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    dg_unit_hint = f"{dg.get('ega_unit') or ''} {dg.get('unit') or ''}"

    ph = _ega_in_bounds(_parse_optional_num(dg.get("ega_ph")), "ph")
    if ph is None:
        ph = _ega_in_bounds(
            _extract_float_from_table(tbl, (r"\bph\b",), exclude_patterns=_PH_EXCLUDE),
            "ph",
        )

    paco2_pats = (r"\b(?:paco2|pco2|paco₂|pco₂)\b",)
    paco2_tbl_raw, paco2_tbl_unit = _find_table_row_info(tbl, paco2_pats)
    paco2_dg_raw = _parse_optional_num(dg.get("ega_paco2"))
    paco2_dg_hint = dg_unit_hint
    if (
        paco2_dg_raw is not None
        and "kpa" not in paco2_dg_hint.lower()
        and "kpa" not in str(dg.get("ega_paco2") or "").lower()
        and "kpa" in paco2_tbl_unit
        and paco2_tbl_raw is not None
        and abs(paco2_dg_raw - paco2_tbl_raw) < 0.5
    ):
        # Numeric dg value still holds the unconverted kPa reading from the table row
        paco2_dg_hint = f"{paco2_dg_hint} kpa"
    paco2 = _ega_in_bounds(_parse_optional_gas_mmhg(dg.get("ega_paco2"), paco2_dg_hint), "paco2")
    if paco2 is None:
        paco2 = _ega_in_bounds(
            _extract_float_from_table(tbl, paco2_pats, convert_kpa_to_mmhg=True),
            "paco2",
        )

    pao2_pats = (r"\b(?:pao2|po2|pao₂|po₂)\b(?!\s*/\s*fio)",)
    pao2_excl = (r"\b(?:rapporto|ratio|p/f|pf)\b", r"pao[2₂]\s*/\s*fio")
    pao2_tbl_raw, pao2_tbl_unit = _find_table_row_info(tbl, pao2_pats, exclude_patterns=pao2_excl)
    pao2_dg_raw = _parse_optional_num(dg.get("ega_pao2"))
    pao2_dg_hint = dg_unit_hint
    if (
        pao2_dg_raw is not None
        and "kpa" not in pao2_dg_hint.lower()
        and "kpa" not in str(dg.get("ega_pao2") or "").lower()
        and "kpa" in pao2_tbl_unit
        and pao2_tbl_raw is not None
        and abs(pao2_dg_raw - pao2_tbl_raw) < 0.5
    ):
        pao2_dg_hint = f"{pao2_dg_hint} kpa"
    pao2 = _ega_in_bounds(_parse_optional_gas_mmhg(dg.get("ega_pao2"), pao2_dg_hint), "pao2")
    if pao2 is None:
        pao2 = _ega_in_bounds(
            _extract_float_from_table(
                tbl,
                pao2_pats,
                exclude_patterns=pao2_excl,
                convert_kpa_to_mmhg=True,
            ),
            "pao2",
        )

    hco3 = _ega_in_bounds(_parse_optional_num(dg.get("ega_hco3")), "hco3")
    if hco3 is None:
        hco3 = _ega_in_bounds(
            _extract_float_from_table(tbl, (r"\b(?:hco3|hco₃|bicarbonat\w*)\b",)),
            "hco3",
        )

    be = _ega_in_bounds(_parse_optional_num(dg.get("ega_be")), "be")
    if be is None:
        be = _ega_in_bounds(
            _extract_float_from_table(
                tbl,
                (r"\b(?:be|sbe|be\s*\((?:ecf|b)\)|base\s*excess|eccesso\s+(?:di\s+)?basi|exceso\s+de\s+bases|exc[èe]s\s+de\s+base|basen[üu]berschuss)\b",),
            ),
            "be",
        )
    if be is None and ph is not None and hco3 is not None:
        # Standard Base Excess (Siggaard-Andersen Van Slyke equation for ECF, Hb=5 g/dL)
        be = _ega_in_bounds(round(0.9287 * ((hco3 - 24.4) + 14.83 * (ph - 7.40)), 1), "be")

    lac_pats = (r"\b(?:lattat\w*|lactat\w*|laktat\w*|lac)\b",)
    lac_tbl_raw, lac_tbl_unit = _find_table_row_info(tbl, lac_pats, exclude_patterns=_LAC_EXCLUDE)
    lac_dg_raw = _parse_optional_num(dg.get("ega_lattati"))
    if lac_dg_raw is not None:
        lac_dg_str = f"{dg.get('ega_lattati') if isinstance(dg.get('ega_lattati'), str) else ''} {dg_unit_hint}".lower()
        needs_mg_conv = ("mg/dl" in lac_dg_str or "mg/100" in lac_dg_str) or (
            ("mg/dl" in lac_tbl_unit or "mg/100" in lac_tbl_unit)
            and lac_tbl_raw is not None
            and abs(lac_dg_raw - lac_tbl_raw) < 0.5
        )
        if needs_mg_conv:
            lac_dg_raw = round(lac_dg_raw / 9.008, 1)
    lac = _ega_in_bounds(lac_dg_raw, "lac")
    if lac is None:
        lac_from_tbl = _extract_float_from_table(tbl, lac_pats, exclude_patterns=_LAC_EXCLUDE)
        if lac_from_tbl is not None and ("mg/dl" in lac_tbl_unit or "mg/100" in lac_tbl_unit):
            lac_from_tbl = round(lac_from_tbl / 9.008, 1)
        lac = _ega_in_bounds(lac_from_tbl, "lac")

    return ph, paco2, pao2, hco3, be, lac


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
    ph, paco2, pao2, hco3, be, lac = _extract_ega_values(dg, tbl)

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
    norm_fill = "#33AEBF"
    norm_opacity = "0.28" if is_dark else "0.24"
    norm_border = "#33AEBF"
    ok_col = "#68D98A" if is_dark else "#1B7A38"
    warn_col = "#FFD699" if is_dark else "#9A5B00"
    low_col = "#82B4E8" if is_dark else "#1B5E9E"
    crit_col = "#FF8080" if is_dark else "#B91C1C"

    row_h = 34
    top_pad = 32
    height = top_pad + len(params) * row_h + 10
    bar_x = 184
    bar_w = 318

    rows_svg: list[str] = []
    for idx, (name, val, unit, vmin, vmax, n_low, n_high, c_low, c_high, fmt, ref_lbl) in enumerate(params):
        cy = top_pad + idx * row_h + 17
        span = max(vmax - vmin, 1e-6)
        nx1 = bar_x + max(0.0, min(1.0, (n_low - vmin) / span)) * bar_w
        nx2 = bar_x + max(0.0, min(1.0, (n_high - vmin) / span)) * bar_w
        pct = max(0.0, min(1.0, (val - vmin) / span))
        vx = bar_x + pct * bar_w

        if val <= c_low:
            col = crit_col
            flag = "↓‼"
        elif val >= c_high:
            col = crit_col
            flag = "↑‼"
        elif val < n_low:
            col = low_col
            flag = "↓"
        elif val > n_high:
            col = warn_col
            flag = "↑"
        else:
            col = ok_col
            flag = ""

        val_fmt = fmt.format(val)
        off_mark = ""
        if val < vmin:
            off_mark = f'<text x="{bar_x-15}" y="{cy+4}" fill="{col}" font-size="11" font-weight="800">◂</text>'
        elif val > vmax:
            off_mark = f'<text x="{bar_x+bar_w+9}" y="{cy+4}" fill="{col}" font-size="11" font-weight="800">▸</text>'

        val_label = xml_escape(" ".join(p for p in (val_fmt, unit, flag) if p))
        rows_svg.append(
            f'<text x="14" y="{cy+4}" fill="{txt}" font-size="12" font-weight="700">{xml_escape(name)}</text>'
            f'<rect x="{bar_x}" y="{cy-5}" width="{bar_w}" height="10" rx="5" fill="{track_bg}"/>'
            f'<rect x="{nx1:.1f}" y="{cy-6}" width="{max(4.0, nx2-nx1):.1f}" height="12" rx="4" fill="{norm_fill}" fill-opacity="{norm_opacity}" stroke="{norm_border}" stroke-width="1"/>'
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
    return any(v is not None for v in _extract_ega_values(dg, tbl))


def _is_arterial_ega_report(report: dict[str, Any]) -> bool:
    if not isinstance(report, dict):
        return False
    tit = str(report.get("titolo_esame") or "").lower()
    cat = str(report.get("categoria") or "").lower()
    tg = str(report.get("tipo_grafico") or "").lower()
    # Never mislabel a venous (VBG/EGV/GSV/VBGA) or capillary (CBG) blood gas as Arterial Blood Gas
    if re.search(
        r"\b(?:venos\w*|venous|veineu\w*|ven[öo]s\w*|vbg|egv|gsv|vbga|capillar\w*|capilar\w*|kapill[aä]r\w*|cbg|cbga)\b",
        f"{tit} {cat}",
    ) and not re.search(r"\barteri\w*\b", f"{tit} {cat}"):
        return False
    has_explicit_ega_name = (
        "emogas" in tit
        or "emogas" in cat
        or bool(re.search(r"\b(?:ega|abg|bga|blood\s+gas|gasometr[íi]a|gaz\s+du\s+sang|blutgas\w*)\b", f"{tit} {cat}"))
    )
    # Never render an EGA chart on non-EGA categories (e.g. Imaging/ECG/Microscopy/Functional) even if tipo_grafico == "ega"
    if (
        re.search(r"\b(?:imaging|radiolog\w*|ecg|ekg|microscop\w*|istolog\w*|patolog\w*|funzional\w*|functional)\b", cat)
        and not has_explicit_ega_name
    ):
        return False
    return tg == "ega" or has_explicit_ega_name


def get_report_ega_plotted_keys(report: dict[str, Any]) -> list[str]:
    """Return canonical EGA parameter keys actually plotted in the SVG chart (in-bounds non-None values)."""
    if not _is_arterial_ega_report(report):
        return []
    dg = report.get("dati_grafico") if isinstance(report.get("dati_grafico"), dict) else {}
    tbl = report.get("valori_tabella") if isinstance(report.get("valori_tabella"), list) else []
    vals = _extract_ega_values(dg, tbl)
    return [k for k, v in zip(("ph", "paco2", "pao2", "hco3", "be", "lac"), vals) if v is not None]


def get_report_ega_svg(report: dict[str, Any], is_dark: bool = False, lang: str = "it") -> str | None:
    if not _is_arterial_ega_report(report):
        return None
    dg = report.get("dati_grafico") if isinstance(report.get("dati_grafico"), dict) else {}
    tbl = report.get("valori_tabella") if isinstance(report.get("valori_tabella"), list) else []
    if not _has_any_ega_data(dg, tbl):
        return None
    return render_ega_svg(dg, tbl, is_dark=is_dark, lang=lang)
