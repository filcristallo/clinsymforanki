"""
Editorial-Grade Parametric Clinical Patient SVG Engine for ClinSym for Anki.
- Clean 280x436 full-body framing (`width="560" height="872"`) with ZERO caption/footer text
  and ZERO confusing red pain auras (`painGlow`).
- Context-aware ergonomic scene backdrops:
  1. `bed_supine`  — hospital bed with headboard, footboard, split side-rails, plump pillow,
                     mid-thigh hospital gown, and 100% opaque 3D-draped bed sheet (neatly folded
                     to the foot of the bed when DVT/edema/lower-limb petechiae need exposure)
  2. `bed_fowler`  — raised inclined backrest with wedge bolster & hinge shadow
  3. `stretcher`   — sleek EMS stretcher with corner bumpers & chrome folding rails
  4. `chair`       — ergonomically proportioned outpatient examination chair (adapts to shoulders/hips,
                     two-plane foreshortened seated thighs/knees, shoes planted flush on floor)
  5. `wheelchair`  — proportioned clinical wheelchair with floor-touching rear wheels, push-rims,
                     front casters, and dynamic footplates positioned directly under the patient's shoes
  6. `standing`    — clean minimalist clinical studio backdrop with subtle floor shadow
- Zero-gap parametric sleeve-to-arm coupling derived directly from shoulder-to-elbow joint geometry.
- Voluminous multi-layered hairstyles across age & sex (young/mid/elderly M & F, pediatric boy/girl).
- Clinically accurate monitoring (`monitored` ONLY for high-acuity units, red triage, physiological
  instability, explicit telemetry, or ECG in `esami_effettuati`) with bundled 3-lead ECG trunk cable,
  angle-coupled NIBP cuff, and 4-tier O2 devices (`cpap_niv`, `reservoir_mask`, `venturi_or_simple_mask`,
  `nasal_cannula`) — EVERY cable and oxygen supply tube routes continuously off the canvas edge.
- Site-aware cutaneous semiology (petechiae/purpura/rash strictly mapped to mentioned anatomical sites),
  laterality-aware Horner ptosis & DVT calf, plus prefix & postfix clinical negation guards.
"""

from __future__ import annotations

import math
import re
from typing import Any
import zlib

from .visuals import VITAL_THRESHOLDS, _parse_optional_num, get_vital_thresholds, parse_age_years


_NEGATION_RE = re.compile(
    r"\b(?:assent\w*|negativ\w*|nega\w*|senza|privo\s+di|priva\s+di|privi\s+di|"
    r"non(?![\s\-]*(?:rebreather|invasiv\w*|blanch\w*|pitting|tender|prurit\w*|itchy|painful|"
    r"pulsatil\w*|palpabl\w*|sbiancant\w*|dolent\w*|pruriginos\w*|improntabil\w*))|"
    r"n[éè]\b|no\b|none|absent|without|denies|denied|negative\s+for|free\s+of|no\s+evidence\s+of|"
    r"not(?!\s+(?:only|just))\b|esclus\w*|assenza\s+di|nessun\w*|incapac\w*\s+di|unable\s+to|"
    r"kein\w*|nicht|ohne|aucun\w*|pas\b|sans|sin|ni\b|niega|ausencia\s+de|absence\s+de)\b",
    re.IGNORECASE,
)

# Negations that scope across comma-separated negative lists (e.g. "Nessun segno di pallore, cianosi, ittero")
# without letting single-adjective negations (e.g. "Non deambulante, allettato") bleed past a comma.
_LIST_NEGATION_RE = re.compile(
    r"\b(?:assent\w*|negativ\w*|nega\w*|senza|privo\s+di|priva\s+di|privi\s+di|"
    r"assenza\s+di|nessun\w*|esclus\w*|n[éè]\b|"
    r"non\s+(?:present\w*|riferisc\w*|mostr\w*|evidenzi\w*|si\s+rilev\w*|si\s+apprezz\w*|segni\s+di|ha\b)|"
    r"no\b|none|absent|without|denies|denied|negative\s+for|free\s+of|no\s+evidence\s+of|"
    r"kein\w*|ohne|aucun\w*|sans|sin|ni\b|niega|ausencia\s+de|absence\s+de)\b",
    re.IGNORECASE,
)

_POST_NEG_RE = re.compile(
    r"^(?:\s*[:\-–—]?\s*(?:(?:\([^)]{0,36}\)|[a-zà-ú0-9°%/.'-]+)\s+){0,6})(?:assent\w*|negativ\w*|"
    r"non\s+(?:present\w*|rilevat\w*|apprezzabil\w*|evidenziabil\w*|visibil\w*|evident\w*|osservat\w*|indicat\w*|necessari\w*|in\s+atto)|"
    r"absent\w*|negative|none|no\b|excluded|ruled\s+out|not\s+(?:present|seen|noted|observed)|in\s+asse|simmetric\w*|"
    r"ausent\w*|descartad\w*|n[eé]gati[fv]\w*|unauff[aä]llig\w*|ausgeschlossen)\b",
    re.IGNORECASE,
)

_ADVERSATIVE_RESET_RE = re.compile(
    r"\b(?:ma|per[òo]|tuttavia|mentre|bens[ìi]|but|however|while|yet|aber|mais|pero)\b",
    re.IGNORECASE,
)

_LAT_LEFT_RE = re.compile(r"\b(?:sinistr\w*|left|izquierd\w*|gauche|links\w*)\b", re.IGNORECASE)
_LAT_RIGHT_RE = re.compile(r"\b(?:destr\w*|right|derech\w*|droit\w*|rechts\w*)\b", re.IGNORECASE)
_LAT_BILAT_RE = re.compile(r"\b(?:bilateral\w*|beidseit\w*|amb[ie]\w*|both)\b", re.IGNORECASE)
_NORMAL_GUARD_RE = re.compile(
    r"\b(?:normal\w*|indenn\w*|assent\w*|negativ\w*|preservat\w*|conservat\w*|in\s+asse|simmetric\w*|unauff[aä]llig\w*|intact\w*|spared)\b",
    re.IGNORECASE,
)


def _num(val: Any, default: float) -> float:
    try:
        if isinstance(val, bool) or val is None:
            return default
        if isinstance(val, (int, float)):
            f = float(val)
            return f if math.isfinite(f) else default
        m = re.search(r"[-+]?\d+(?:[.,]\d+)?", str(val).replace("\u2212", "-"))
        if m:
            f = float(m.group(0).replace(",", "."))
            return f if math.isfinite(f) else default
    except Exception:
        pass
    return default


def _has_raw(blob: str, pattern: str) -> bool:
    return bool(re.search(pattern, blob, re.IGNORECASE))


def _affirmative_clauses(blob: str, pattern: str) -> list[str]:
    """Return every clinical clause containing an affirmative (non-negated) match for `pattern`."""
    if not blob:
        return []
    rx = re.compile(pattern, re.IGNORECASE)
    matched: list[str] = []
    for clause in re.split(r"(?:(?<!\d)\.(?!\d)|[;!?\n])+", blob):
        c = clause.strip()
        if not c:
            continue
        for m in rx.finditer(c):
            prefix = c[: m.start()]
            tail = c[m.end() : min(len(c), m.end() + 72)]
            if _POST_NEG_RE.match(tail):
                continue
            last_comma = prefix.rfind(",")
            prefix_local = prefix[last_comma + 1 :] if last_comma != -1 else prefix
            adv_matches = list(_ADVERSATIVE_RESET_RE.finditer(prefix_local))
            has_adv_reset = bool(adv_matches)
            prefix_after_adv = prefix_local[adv_matches[-1].end() :] if has_adv_reset else prefix_local
            if _NEGATION_RE.search(prefix_after_adv):
                continue
            if last_comma != -1 and not has_adv_reset:
                pre_comma = prefix[:last_comma]
                pre_adv = list(_ADVERSATIVE_RESET_RE.finditer(pre_comma))
                pre_comma_eff = pre_comma[pre_adv[-1].end() :] if pre_adv else pre_comma
                if _LIST_NEGATION_RE.search(pre_comma_eff) and not re.search(
                    r"\b(?:presenta|riferisce|mostra|si\s+rileva|si\s+apprezza|"
                    r"evidenzia|con|shows|presents|with|presente|presenti|positiv\w*)\b",
                    prefix_local,
                    re.IGNORECASE,
                ):
                    continue
            matched.append(c)
            break
    return matched


def _has_affirmative(blob: str, pattern: str) -> bool:
    return bool(_affirmative_clauses(blob, pattern))


def _detect_laterality(clauses: list[str], anchor_pattern: str) -> tuple[bool, bool, bool]:
    """Return `(has_left, has_right, is_bilateral)` using only the local segment around affirmative matches."""
    if not clauses:
        return False, False, False
    rx = re.compile(anchor_pattern, re.IGNORECASE)
    has_l = False
    has_r = False
    is_bi = False
    for clause in clauses:
        for seg in re.split(r"[,;]+", clause):
            s = seg.strip()
            if not s:
                continue
            for m in rx.finditer(s):
                if _NEGATION_RE.search(s[: m.start()]) or _POST_NEG_RE.match(s[m.end() :]):
                    continue
                win_start = max(0, m.start() - 36)
                local = s[win_start : min(len(s), m.end() + 44)]
                rel_end = m.end() - win_start
                nm = _NORMAL_GUARD_RE.search(local, rel_end)
                if nm:
                    local = local[: nm.start()]
                if _LAT_BILAT_RE.search(local):
                    is_bi = True
                if _LAT_LEFT_RE.search(local):
                    has_l = True
                if _LAT_RIGHT_RE.search(local):
                    has_r = True
    return has_l or is_bi, has_r or is_bi, is_bi


def _detect_skin_phototype(text_blob: str, seed: int) -> str:
    """Detect explicit ethnicity / complexion cues or derive a natural deterministic tone."""
    t = (text_blob or "").lower()
    # Check specific compound/regional cues BEFORE broad continental labels
    if re.search(
        r"\b(?:nord[\s\-]?african\w*|north[\s\-]?african\w*|sud[\s\-]?asiatic\w*|south[\s\-]?asian\w*|"
        r"indian\w*|pakistan\w*|arab\w*|maghreb\w*|medioriental\w*|middle[\s\-]?eastern|"
        r"ispanic\w*|hispanic|latin[oa]\b|olivastr\w*|abbronzat\w*)\b",
        t,
    ):
        return "olive_tan"
    if re.search(
        r"(?<!tripanosomiasi\s)(?<!trypanosomiasis\s)(?<!febbre\s)(?<!fever\s)(?<!peste\s)(?<!nord[\s\-])(?<!north[\s\-])\bafrican\w*|"
        r"\b(?:afroamerican\w*|sub[\s\-]?saharian\w*|pelle\s+scura|dark[\s\-]?skinn\w*|"
        r"black\s+(?:man|woman|male|female|patient|boy|girl)|nigerian\w*|senegales\w*|etiop\w*)\b",
        t,
    ):
        return "deep_brown"
    if re.search(
        r"(?<!sud[\s\-])(?<!south[\s\-])\basiatic\w*|"
        r"\b(?:estremo[\s\-]?orient\w*|east[\s\-]?asian|cines\w*|giappones\w*|corean\w*|chinese|japanese|korean|vietnames\w*)\b",
        t,
    ):
        return "east_asian"
    if re.search(r"\b(?:nordic\w*|scandinav\w*|celtic\w*|carnagione\s+chiara|fair[\s\-]?skinn\w*)\b", t):
        return "fair"
    return ("light_warm", "fair", "medium_olive")[seed % 3]


def _skin_palette(
    *,
    is_jaundiced: bool,
    is_central_cyanosis: bool,
    is_acrocyanosis: bool = False,
    is_pale: bool,
    is_flushed: bool,
    phototype: str = "light_warm",
) -> dict[str, str]:
    base_map: dict[str, dict[str, str]] = {
        "fair": {
            "hi": "#FDECE0", "mid": "#F2CDB8", "sh": "#CC9E86", "deep": "#9A705B",
            "blush": "#E59D8E", "lip": "#C47A75", "lip_hi": "#E3A39E", "sclera": "#F8FAFC", "nail": "#E3B4A2",
        },
        "light_warm": {
            "hi": "#FCE5D4", "mid": "#EDC4AB", "sh": "#C5977E", "deep": "#956B56",
            "blush": "#E3A08E", "lip": "#C07974", "lip_hi": "#DF9F9A", "sclera": "#F8FAFC", "nail": "#DFAF9B",
        },
        "medium_olive": {
            "hi": "#F3D4B8", "mid": "#DDB28E", "sh": "#B38564", "deep": "#855D42",
            "blush": "#D38F7A", "lip": "#B26F68", "lip_hi": "#D1938C", "sclera": "#F8FAFC", "nail": "#D2A086",
        },
        "east_asian": {
            "hi": "#F9E2C6", "mid": "#E8C69F", "sh": "#BE9872", "deep": "#8E6B4B",
            "blush": "#DC9A84", "lip": "#BA756E", "lip_hi": "#D99A93", "sclera": "#F8FAFC", "nail": "#D9B093",
        },
        "olive_tan": {
            "hi": "#DEBA96", "mid": "#C2956D", "sh": "#976D4A", "deep": "#6C4A30",
            "blush": "#BC7A63", "lip": "#9D615B", "lip_hi": "#BC837C", "sclera": "#F8FAFC", "nail": "#BA8C6F",
        },
        "deep_brown": {
            "hi": "#A87958", "mid": "#85593D", "sh": "#5E3B26", "deep": "#3E2416",
            "blush": "#9B5F48", "lip": "#7B4A44", "lip_hi": "#9C6B63", "sclera": "#F8FAFC", "nail": "#9A7057",
        },
    }
    pal = dict(base_map.get(phototype, base_map["light_warm"]))

    # Composable clinical skin-tone layers so coexisting signs (e.g. jaundice + cyanosis, pallor + febrile flush) remain visible
    if is_jaundiced:
        if phototype == "deep_brown":
            pal.update({"hi": "#B28B56", "mid": "#8F6A3B", "sh": "#664823", "sclera": "#F2E285"})
        else:
            pal.update(
                {
                    "hi": "#F3E5B0", "mid": "#E1CC88", "sh": "#BA9F5A", "deep": "#8B7338",
                    "blush": "#CFAF68", "lip": "#B58565", "lip_hi": "#D4A88B", "sclera": "#F2E285", "nail": "#C9B26B",
                }
            )
    elif is_pale:
        if phototype in ("deep_brown", "olive_tan"):
            pal.update(
                {
                    "hi": "#C9B09E" if phototype == "deep_brown" else "#E6D2BE",
                    "mid": "#A48874" if phototype == "deep_brown" else "#CEB59C",
                    "lip": "#997B78", "lip_hi": "#B59A96",
                }
            )
        else:
            pal.update(
                {
                    "hi": "#FAF2EC", "mid": "#EEDDD3", "sh": "#C9B3A5", "deep": "#9B8375",
                    "blush": "#E1C7BC", "lip": "#BD938D", "lip_hi": "#D8B4AE", "nail": "#DAC3B8",
                }
            )

    if is_central_cyanosis:
        if not is_jaundiced and phototype != "deep_brown":
            pal.update(
                {
                    "hi": "#E4D3CE", "mid": "#CEB7B5", "sh": "#9E848C", "deep": "#705966",
                    "blush": "#A68A9F", "sclera": "#F5F7FA",
                }
            )
        if phototype == "deep_brown":
            pal.update({"lip": "#5D527C", "lip_hi": "#7A6F9B", "nail": "#5A5386"})
        else:
            pal.update({"lip": "#786A9C", "lip_hi": "#9386B5", "nail": "#6A639A"})
    elif is_acrocyanosis:
        # Acrocyanosis affects distal extremities/nails ONLY, never turns the face cyanotic
        pal["nail"] = "#5A5386" if phototype == "deep_brown" else "#6A639A"

    if is_flushed:
        pal["blush"] = "#B45C4A" if phototype == "deep_brown" else "#DE7A6C"
        if not is_central_cyanosis:
            pal["lip"] = "#8B4D46" if phototype == "deep_brown" else "#C06B6B"

    return pal


def _detect_scene_mode(posture_txt: str, dept_txt: str, obs_blob: str, gcs: float) -> str:
    """
    Determine clinically authentic scene background:
      - `wheelchair`  (carrozzina / sedia a rotelle / wheelchair / Rollstuhl / fauteuil roulant)
      - `stretcher`   (barella / stretcher / 118 / brancard / camilla / Trage)
      - `chair`       (seduto / sedia / poltrona / ambulatorio / tripode / Sitzend / Assis / Sentado)
      - `standing`    (in piedi / ortostatismo / eretto / standing / Stehend / Debout / de pie)
      - `bed_fowler`  (semiseduto / ortopnoico / fowler / semi-fowler / Halbsitzend / demi-assis)
      - `bed_supine`  (supino / allettato / decubito dorsale/laterale/prono / letto / Rückenlage)
    Explicit `postura_decubito` ALWAYS wins over narrative history mentions (while honoring negations and GCS <= 12).
    """
    p = (posture_txt or "").lower()
    d = (dept_txt or "").lower()
    obs = (obs_blob or "").lower()

    def _gcs_guard(mode: str) -> str:
        if gcs <= 12 and mode in ("standing", "chair", "wheelchair"):
            return "bed_supine"
        return mode

    # 1. Explicit posture field wins (negation-safe)
    if _has_affirmative(p, r"\b(?:barell\w*|stretcher|trolley|gurney|brancard|camilla|trage)\b"):
        return "stretcher"
    if _has_affirmative(p, r"\b(?:semisedut\w*|semi[\s\-]?sedut\w*|fowler|ortopn\w*|orthopn\w*|semi[\s\-]?recumbent|semi[\s\-]?sitting|semi[\s\-]?sentad\w*|demi[\s\-]?assis\w*|halb[\s\-]?sitzend|elevat\w*\s+testat\w*)\b"):
        return "bed_fowler"
    if _has_affirmative(p, r"\b(?:carrozzin\w*|sedia\s+a\s+rotelle|wheelchair|rollstuhl|fauteuil\s+roulant|silla\s+de\s+ruedas)\b"):
        return _gcs_guard("wheelchair")
    if _has_affirmative(p, r"\b(?:in\s+piedi|erett\w*|ortostat\w*|stazione\s+eretta|deambulant\w*|standing|upright|ambulatory|stehend|debout|de\s+pie)\b"):
        return _gcs_guard("standing")
    if _has_affirmative(p, r"\b(?:tripod\w*|kutschersitz|tr[eé]pied|sedut\w*|sedia|poltron\w*|seated|sitting|chair|sitzend|assis\w*|sentad\w*)\b"):
        return _gcs_guard("chair")
    if _has_affirmative(p, r"\b(?:supin\w*|allettat\w*|sdraiat\w*|distes\w*|pron[oa]\b|prone\b(?!\s+to\b)|d[eé]cubit(?:o|us)\s+(?:dorsal\w*|lat[eé]ral\w*|supin\w*|pron\w*|obbligat\w*)|bedridden|lying|recumbent|bed\b|r[üu]ckenlage|liegend|allong[ée]\w*|acostad\w*)\b"):
        return "bed_supine"

    # 2. Clinical observation cues when posture field is vague/empty (negation-safe)
    if _has_affirmative(obs, r"\b(?:su\s+barell\w*|in\s+barell\w*|on\s+a?\s*stretcher|brancard)\b"):
        return "stretcher"
    if gcs <= 12:
        if _has_affirmative(obs, r"\b(?:ortopne\w*|orthopne\w*|semisedut\w*|fowler)\b"):
            return "bed_fowler"
        return "bed_supine"
    if _has_affirmative(obs, r"\b(?:carrozzin\w*|sedia\s+a\s+rotelle|wheelchair|rollstuhl|fauteuil\s+roulant|silla\s+de\s+ruedas)\b"):
        return "wheelchair"
    if _has_affirmative(obs, r"\b(?:ortopne\w*|orthopne\w*|semisedut\w*|fowler|con\s+due\s+cuscini|con\s+tre\s+cuscini)\b"):
        return "bed_fowler"
    if _has_affirmative(obs, r"\b(?:tripod\w*|kutschersitz|tr[eé]pied)\b"):
        return "chair"
    if _has_affirmative(obs, r"\b(?:in\s+piedi|stazione\s+eretta|ortostatismo|standing)\b"):
        return "standing"
    if _has_affirmative(obs, r"\b(?:sedut\w*\s+(?:su|sulla|in)\s+(?:sedia|poltrona|ambulatorio)|seated\s+on\s+(?:a\s+)?chair)\b"):
        return "chair"

    # 3. Department / setting cues
    if _has_raw(d, r"\b(?:118|ambulanz\w*|ambulance|ems|shock\s+room|sala\s+rossa|trauma\s+bay|rettungsdienst|samu)\b"):
        return "stretcher"
    if _has_raw(d, r"\b(?:ambulatori\w*|ambulan(?:z\b|t\w*)|\w*praxis|outpatient|cl[ií]nic\w*|cabinet|studio\s+medic\w*|consult\w*|office|day\s+hospital)\b"):
        return "chair"
    if _has_raw(d, r"\b(?:pronto\s+soccorso|ps|ed|er|dea|notfallambulanz|notfallstation|terapia\s+intensiva|utic|utip|tin|rianimazion\w*|degenz\w*|reparto|ward|icu|ccu|emergency|notaufnahme|urgences|urgencias|uci|medicina\s+interna|m[ée]decine\s+interne|internal\s+medicine|innere\s+medizin|cardiologia|pneumologia|chirurgia|neurologia|geriatria)\b"):
        return "bed_supine"
    if _has_affirmative(obs, r"\b(?:supin\w*|allettat\w*|letto\b(?!\s+ungueal\w*))\b"):
        return "bed_supine"
    return "chair"


def _has_ecg_in_exams(esami_effettuati: list[dict[str, Any]] | None) -> bool:
    if not isinstance(esami_effettuati, list):
        return False
    for rep in esami_effettuati:
        if not isinstance(rep, dict):
            continue
        tg = str(rep.get("tipo_grafico") or "").strip().lower()
        mm = str(rep.get("media_modality") or "").strip().lower()
        if tg == "ecg" or mm == "ecg":
            return True
        tit = str(rep.get("titolo_esame") or "")
        cat = str(rep.get("categoria") or "")
        if re.search(
            r"\b(?:ecg|ekg|elettrocardiogramm\w*|[eé]lectrocardiogram\w*|elektrokardiogramm\w*|t[eé]l[eé]m[eé]tr\w*|telemetr[ií]\w*)\b",
            f"{tit} {cat}",
            re.IGNORECASE,
        ):
            return True
    return False


def _teardrop_svg(x: float, y: float, r: float = 1.15) -> str:
    """Delicate glistening sweat teardrop (replaces large plain circles)."""
    return (
        f'<path d="M {x:.1f} {y-r*1.8:.1f} '
        f'C {x+r*1.15:.1f} {y-r*0.2:.1f}, {x+r*1.1:.1f} {y+r*1.0:.1f}, {x:.1f} {y+r*1.1:.1f} '
        f'C {x-r*1.1:.1f} {y+r*1.0:.1f}, {x-r*1.15:.1f} {y-r*0.2:.1f}, {x:.1f} {y-r*1.8:.1f} Z" '
        f'fill="#DFF4FF" fill-opacity="0.72" stroke="#7CB4CE" stroke-width="0.38"/>'
        f'<circle cx="{x-r*0.28:.1f}" cy="{y+r*0.15:.1f}" r="0.36" fill="#FFFFFF" opacity="0.88"/>'
    )


def render_patient_svg(
    paziente: dict[str, Any] | None,
    parametri_vitali: dict[str, Any] | None = None,
    vignetta_clinica: dict[str, Any] | None = None,
    *,
    is_dark: bool = False,
    lang: str = "it",
    esami_effettuati: list[dict[str, Any]] | None = None,
) -> str:
    """
    Generate an editorial-grade, full-body clinical SVG illustration of the patient
    with explicit `width="560" height="872" viewBox="0 0 280 436"` and zero footer text.
    """
    _ = lang  # Preserved for API compatibility; zero text is rendered inside the SVG
    paz = paziente if isinstance(paziente, dict) else {}
    vit = parametri_vitali if isinstance(parametri_vitali, dict) else {}
    vign = vignetta_clinica if isinstance(vignetta_clinica, dict) else {}

    age = parse_age_years(paz.get("eta"), 54.0)
    sex_raw = str(paz.get("sesso") or "M").strip().upper()
    is_female = sex_raw.startswith(("F", "W")) or bool(
        re.match(r"^(?:DONNA|FEMMIN\w*|MUJER|FEMME|FRAU|GIRL|BAMBINA|RAGAZZA)\b", sex_raw)
    )
    raw_weight = _parse_optional_num(paz.get("peso_kg"))
    raw_height = _parse_optional_num(paz.get("altezza_cm"))
    if age < 12.0:
        default_w = max(4.0, age * 2.5 + 8.0)
        default_h = max(55.0, age * 6.5 + 75.0)
        weight = max(2.0, min(140.0, raw_weight)) if raw_weight is not None else default_w
        height = max(45.0, min(175.0, raw_height)) if raw_height is not None else default_h
    else:
        weight = max(25.0, min(250.0, raw_weight)) if raw_weight is not None else (62.0 if is_female else 76.0)
        height = max(110.0, min(230.0, raw_height)) if raw_height is not None else (164.0 if is_female else 175.0)
    bmi = weight / ((max(height, 45.0) / 100.0) ** 2)

    vt = get_vital_thresholds(age)
    is_ped_age = age < 12.0
    def_pas = round((vt["pa_sistolica"]["warn_low"] + vt["pa_sistolica"]["warn_high"]) * 0.5, 1) if is_ped_age else 122.0
    def_pad = round((vt["pa_diastolica"]["warn_low"] + vt["pa_diastolica"]["warn_high"]) * 0.5, 1) if is_ped_age else 76.0
    def_fc = round((vt["fc"]["warn_low"] + vt["fc"]["warn_high"]) * 0.5, 1) if is_ped_age else 78.0
    def_fr = round((vt["fr"]["warn_low"] + vt["fr"]["warn_high"]) * 0.5, 1) if is_ped_age else 16.0

    pas = _num(vit.get("pa_sistolica"), def_pas)
    pad = _num(vit.get("pa_diastolica"), def_pad)
    fc = _num(vit.get("fc"), def_fc)
    fr = _num(vit.get("fr"), def_fr)
    spo2 = _num(vit.get("spo2"), 97.0)
    tc = _num(vit.get("tc"), 36.7)
    gcs = _num(vit.get("gcs"), 15.0)
    o2_str = str(vit.get("ossigenoterapia_ingresso") or "")

    skin_txt = str(paz.get("colorito_cute") or "")
    posture_txt = str(paz.get("postura_decubito") or "")
    consc_txt = str(paz.get("stato_coscienza") or "")
    insp_txt = str(paz.get("aspetto_generale") or "")
    chief_txt = str(paz.get("motivo_ingresso") or "")
    dept_txt = str(paz.get("reparto") or "")
    triage_txt = str(paz.get("codice_triage") or "")
    eo_txt = str(vign.get("esame_obiettivo") or "")
    pres_txt = str(vign.get("presentazione_e_anamnesi") or "")

    obs_blob = ". ".join(x for x in (skin_txt, insp_txt, consc_txt, eo_txt) if x)
    skin_insp_blob = ". ".join(x for x in (skin_txt, insp_txt) if x)
    symptom_blob = ". ".join(x for x in (insp_txt, chief_txt, eo_txt) if x)

    scene_mode = _detect_scene_mode(posture_txt, dept_txt, obs_blob, gcs)
    is_bed_scene = scene_mode in ("bed_supine", "bed_fowler", "stretcher")
    is_seated = scene_mode in ("chair", "wheelchair")

    # ---- Clinical Semiology Detection (prefix & postfix negation safe; IT/EN/ES/FR/DE) ----
    has_jaundice = _has_affirmative(
        obs_blob,
        r"\b(?:itter\w*|subitter\w*|ict[eéè]r\w*|subict[eéè]r\w*|(?:sub)?ikter\w*|sklerenikter\w*|"
        r"jaundic\w*|jaunisse|gelbsucht|cute\s+giall\w*|yellow(?:ish)?\s+(?:skin|sclera\w*)|"
        r"piel\s+amarill\w*|peau\s+jaun\w*|scl[eè]res?\s+jaun\w*|gelb(?:lich\w*)?\s+(?:haut|skler\w*))\b",
    )
    has_acrocyanosis = _has_affirmative(
        obs_blob,
        r"\b(?:acrocian[oó]\w*|acrocianos\w*|acrocyanos\w*|akrozyanos\w*|"
        r"blu(?:e|ish)\s+(?:nails|fingers|toes|extremities)|bl[aä]ulich\w*\s+(?:n[aä]gel|akren|finger\w*))\b",
    )
    has_central_cyanosis = spo2 <= vt["spo2"]["crit_low"] or _has_affirmative(
        obs_blob,
        r"\b(?:cianos\w*|cian[oó]tic\w*|cyanos[eé]?\w*|cyanotic|cyanotique\w*|"
        r"zyanos\w*|zyanotisch\w*|lippenzyanos\w*|"
        r"blu(?:e|ish)\s+lips|labios?\s+azul\w*|l[eè]vres?\s+bleut[eé]\w*|bl[aä]ulich\w*\s+lippen)\b",
    )
    has_cyanosis = has_central_cyanosis or has_acrocyanosis
    has_pallor = pas < vt["pa_sistolica"]["crit_low"] or _has_affirmative(
        obs_blob,
        r"\b(?:pallid\w*|pallor\w*|pale|p[aá]lid\w*|palidez|p[aâ]le\w*|p[aâ]leur|blass\w*|bl[aä]sse|fahl\w*|"
        r"esangue|ashen|(?:cute|mucose|congiuntive|aspetto)\s+anemic\w*)\b",
    )
    has_flushed = (
        tc >= vt["tc"]["warn_high"]
        or _has_affirmative(
            skin_insp_blob,
            r"\b(?:iperemic\w*|arrossat\w*|rubicond\w*|pletoric\w*|flushed|plethoric|febbril\w*|"
            r"enrojecid\w*|rubor\w*|febril\w*|plet[oó]ric\w*|rougeur\w*|f[eé]brile\w*|pl[eé]thorique\w*|"
            r"ger[oö]tet\w*|gesichtsr[oö]tung|fiebrig\w*|plethorisch\w*)\b",
        )
        or _has_affirmative(
            obs_blob,
            r"\b(?:(?:volto|viso|faccia|cute)\s+(?:iperemic\w*|arrossat\w*)|facial\s+flushing|flushed|"
            r"rubicond\w*|pletoric\w*|plethoric|gesichtsr[oö]tung|plet[oó]ric\w*|pl[eé]thorique\w*)\b",
        )
    )
    has_diaphoresis = _has_affirmative(
        obs_blob,
        r"\b(?:diafores\w*|diafor[eé]\w*|diaforetic\w*|sudat\w*|sudorazion\w*(?!\s+notturn\w*)|"
        r"sudoraci[oó]n(?!\s+nocturn\w*)|sudoros\w*|diaphores\w*|diaphor[eèé]\w*|diaphorese|"
        r"sueur\w*(?!\s+nocturn\w*)|hypersudation\w*|moite\w*|"
        r"kaltschwei[ßs]ig\w*|schwei[ßs]gebadet\w*|schwitzen\w*(?!\s+nachts)|"
        r"clammy|(?<!night\s)sweat\w*(?!\s+at\s+night))\b",
    )

    eyes_closed = gcs <= 10 or _has_affirmative(
        consc_txt + ". " + insp_txt,
        r"(?<!glasgow\s)\bcoma\b(?!\s+scale\b)|"
        r"\b(?:comatos\w*|comateu\w*|komat[oö]s\w*|soporos\w*|stuporos\w*|estuporos\w*|"
        r"unresponsive|incoscient\w*|inconscient\w*|bewusstlos\w*|nicht\s+erweckbar\w*|avpu\s*[:=]?\s*u\b)\b",
    )
    consc_is_alert = _has_affirmative(
        consc_txt,
        r"\b(?:vigil\w*|alert\w*|awake|conscient\w*|despiert\w*|[eé]veill[eé]\w*|wach|orientiert\w*)\b",
    )
    eyes_drowsy = (not eyes_closed) and (
        gcs < vt["gcs"]["warn_low"]
        or _has_affirmative(
            consc_txt + ". " + insp_txt,
            r"\b(?:sonnolent\w*|somnolient\w*|somnolent\w*|torpid\w*|obnubilat\w*|obnubilad\w*|obnubil[eé]\w*|"
            r"obtund\w*|drowsy|letharg\w*|let[aá]rgic\w*|l[eé]thargique\w*|lethargisch\w*|"
            r"benommen\w*|schl[aä]frig\w*)\b",
        )
        or (not consc_is_alert and _has_affirmative(consc_txt, r"\b(?:confus\w*|verwirrt\w*)\b"))
    )
    resp_distress = (
        fr >= (vt["fr"]["crit_high"] - 2.0)
        or spo2 <= 91
        or _has_affirmative(
            obs_blob,
            r"\b(?:dispne\w*(?!\s+(?:da|sotto)\s+sforzo)|disne\w*(?!\s+de\s+esfuerzo)|"
            r"(?<!exertional\s)dyspne\w*(?!\s+on\s+exertion)|dyspn[eé]\w*(?!\s+d'effort)|"
            r"dyspnoe(?!\s+bei\s+belastung)|ruhedyspnoe|atemnot(?!\s+bei\s+belastung)|luftnot|"
            r"tachipne\w*|taquipne\w*|tachypn[eé]\w*|tachypnoe|polypn[eé]\w*|ortopne\w*|orthopn[eé]\w*|orthopnoe|"
            r"fame\s+d'aria|respiro\s+affannos\w*|distress\s+respiratorio|dificultad\s+respiratoria|tiraje|"
            r"d[eé]tresse\s+respiratoire|shortness\s+of\s+breath\s+at\s+rest)\b",
        )
    )
    in_pain = _has_affirmative(
        symptom_blob,
        r"\b(?:dolor\w*(?!\s+(?:alla\s+palpazione|a\s+la\s+palpaci[oó]n))|"
        r"sofferent\w*|[aá]lgic\w*|algique\w*|"
        r"douleur\w*(?!\s+[àa]\s+la\s+palpation)|douloureux\w*|schmerz\w*(?!\s+bei\s+palpation)|"
        r"pain(?!\s+on\s+palpation)|distress|anginos\w*)\b",
    )

    _MIOSIS_PAT = r"\b(?:miosi|miotic\w*|pupill\w*\s+puntiform\w*|pinpoint\s+pupils?)\b"
    _MYDRIASIS_PAT = r"\b(?:midriasi|midriatic\w*|mydrias\w*|mydriat\w*|dilated\s+pupils?)\b"
    miosis_clauses = _affirmative_clauses(obs_blob, _MIOSIS_PAT)
    mydriasis_clauses = _affirmative_clauses(obs_blob, _MYDRIASIS_PAT)
    miosis = bool(miosis_clauses)
    mydriasis = bool(mydriasis_clauses)
    miosis_l, miosis_r, miosis_bi = _detect_laterality(miosis_clauses, _MIOSIS_PAT)
    myd_l, myd_r, myd_bi = _detect_laterality(mydriasis_clauses, _MYDRIASIS_PAT)
    anisocoria = _has_affirmative(obs_blob, r"\b(?:anisocori\w*|asimmetri\w*\s+pupillar\w*|unequal\s+pupils?)\b")
    exophthalmos = _has_affirmative(obs_blob, r"\b(?:esoftalm\w*|exophthalm\w*|proptos\w*)\b")
    has_horner = _has_affirmative(obs_blob, r"\bhorner\b")

    _PTOSIS_PAT = (
        r"(?<!renal\s)(?<!breast\s)(?<!gastric\s)\b(?:"
        r"(?:ptosi|pt[oô]se|ptosis)(?!\s+(?:renal\w*|r[eé]nal\w*|mammari\w*|mammaire|gastric\w*|gastrique|visceral\w*|del\s+seno|del\s+rene))"
        r"(?:\s+palpebral\w*|\s+palp[eé]bral\w*)?"
        r"|palpebr\w*\s+calat\w*|horner)\b"
    )
    ptosis_clauses = _affirmative_clauses(obs_blob, _PTOSIS_PAT)
    pt_l, pt_r, pt_bi = _detect_laterality(ptosis_clauses, _PTOSIS_PAT)
    ptosis_left = bool(ptosis_clauses and (pt_bi or pt_l))
    ptosis_right = bool(ptosis_clauses and (pt_bi or pt_r or not pt_l))

    _FACIAL_DROOP_PAT = (
        r"\b(?:deviazion\w*\s+(?:della\s+)?rima(?:\s+buccale)?|rima\s+buccale\s+(?:deviat\w*|cadent\w*|asimmetric\w*|stirat\w*)|"
        r"spianamento\s+(?:del\s+)?solco\s+naso[\s\-]?labiale|(?:emi)?paresi\s+faccial\w*|paralisi\s+faccial\w*|"
        r"par[aá]lisis\s+facial|desviaci[oó]n\s+(?:de\s+la\s+)?comisura|paralysie\s+faciale|d[eé]viation\s+labiale|"
        r"fazialisparese|h[aä]ngend\w*\s+mundwinkel|facial\s+(?:droop|palsy)|bell(?:'s)?\s+palsy)\b"
    )
    facial_droop_clauses = _affirmative_clauses(obs_blob, _FACIAL_DROOP_PAT)
    facial_droop = bool(facial_droop_clauses)
    fd_l, fd_r, _fd_bi = _detect_laterality(facial_droop_clauses, _FACIAL_DROOP_PAT)
    facial_droop_right = bool(facial_droop and fd_r and not fd_l)

    has_jvd = _has_affirmative(
        obs_blob,
        r"\b(?:turgor\w*\s+(?:delle\s+vene\s+)?giugular\w*|turgescenz\w*\s+(?:delle\s+)?giugular\w*|giugular\w*\s+turgid\w*|"
        r"distension\w*\s+giugular\w*|jugular\s+venous\s+disten\w*|elevated\s+jvp|\bjvd\b|"
        r"ingurgitaci[oó]n\s+yugular|distensi[oó]n\s+(?:venosa\s+)?yugular|yugular\w*\s+ingurgitad\w*|\biyj\b|"
        r"turgescence\s+(?:des\s+veines\s+)?jugulaire\w*|distension\s+jugulaire\w*|\btvj\b|"
        r"halsvenenstauung\w*|gestaut\w*\s+halsvenen|jugularvenenstauung\w*)\b",
    )
    has_goiter = _has_affirmative(obs_blob, r"\b(?:gozz\w*|goit(?:er|re)|bocio|struma)\b")
    has_periorbital_edema = _has_affirmative(
        obs_blob,
        r"\b(?:edema\s+periorbit\w*|periorbital\s+edema|edema\s+palpebral\w*|lid[oö]dem\w*|"
        r"[oœ]d[eè]me\s+(?:palp[eé]bral|p[eé]riorbitaire))\b",
    )
    has_angioedema = _has_affirmative(
        obs_blob,
        r"\b(?:angioedem\w*|edema\s+(?:del\s+volto|faccial\w*|delle\s+labbra)|facial\s+swelling|"
        r"[oœ]d[eè]me\s+(?:de\s+la\s+face|des\s+l[eè]vres|de\s+quincke))\b",
    )
    has_cervical_collar = _has_affirmative(
        obs_blob + ". " + pres_txt + ". " + posture_txt,
        r"\b(?:collare\s+cervical\w*|cervical\s+collar|philadelphia\s+collar|collar[ií]n\s+cervical|"
        r"collier\s+cervical|halskrause|stiffneck)\b",
    )
    has_iv_access = _has_affirmative(
        obs_blob + ". " + pres_txt,
        r"\b(?:accesso\s+venos\w*|flebo\w*|infusion\w*\s+(?:ev|iv|endovenos\w*)|"
        r"iv\s+(?:line|access|cannula|fluids?)|catetere\s+venos\w*|\bcvc\b|"
        r"voie\s+veineuse|v[ií]a\s+venosa|peripher\w*\s+zugang)\b",
    )
    has_malar_rash = _has_affirmative(
        obs_blob,
        r"\b(?:eritema\s+a\s+farfalla|rash\s+malar\w*|eritema\s+malar\w*|malar\s+rash|butterfly\s+rash|"
        r"eritema\s+(?:malar|en\s+alas\s+de\s+mariposa)|[eé]ryth[eè]me\s+(?:malaire|en\s+ailes\s+de\s+papillon)|schmetterlingserythem)\b",
    )

    # Site-aware rash / petechiae / purpura detection (multilingual IT/EN/ES/FR/DE + coexists with malar rash + negation-safe sites)
    rash_clauses = _affirmative_clauses(
        obs_blob,
        r"\b(?:rash(?!\s+malar\w*)|esantema|exanthem\w*|hautausschlag|ausschlag|erupci[oó]n|[eé]ruption|"
        r"petecchi\w*|petechi\w*|petequi\w*|p[eé]t[eé]chi\w*|porpor\w*|p[uú]rpur\w*|purpur\w*|orticari\w*|"
        r"eritema\s+(?:diffus\w*|generalizzat\w*|maculopapular\w*|agli\s+arti|al\s+tronco|al\s+volto)|"
        r"maculopapular\w*|urticari\w*)\b",
    )
    rash_txt = ". ".join(rash_clauses)
    has_rash = bool(rash_clauses)
    is_petechial = bool(
        has_rash
        and _has_affirmative(
            rash_txt,
            r"\b(?:petecchi\w*|petechi\w*|petequi\w*|p[eé]t[eé]chi\w*|porpor\w*|p[uú]rpur\w*|purpur\w*|puntiform\w*)\b",
        )
    )
    rash_lower_limbs = bool(
        has_rash
        and _has_affirmative(
            rash_txt,
            r"\b(?:arti\s+inferiori|gamb[ae]|polpacc\w*|tibial\w*|pretibial\w*|cavigli\w*|pied[ei]|cosc[ei]\w*|glute\w*|"
            r"lower\s+(?:limb|extremit)\w*|legs?|shins?|ankles?|calves|buttocks?|"
            r"miembros?\s+inferior\w*|piern\w*|tobillos?|membres?\s+inf[eé]rieur\w*|jamb\w*|chevilles?|"
            r"untere\w*\s+extremit[aä]t\w*|bein\w*|kn[oö]chel\w*|waden?)\b",
        )
    )
    rash_upper_limbs = bool(
        has_rash
        and _has_affirmative(
            rash_txt,
            r"\b(?:arti\s+superiori|bracci\w*|avambracci\w*|man[oi]|pols[oi]|palm[oi]|"
            r"upper\s+(?:limb|extremit)\w*|arms?|forearms?|hands?|wrists?|"
            r"miembros?\s+superior\w*|braz\w*|membres?\s+sup[eé]rieur\w*|bras\b|obere\w*\s+extremit[aä]t\w*|arm\w*)\b",
        )
    )
    rash_trunk = bool(
        has_rash
        and _has_affirmative(
            rash_txt,
            r"\b(?:tronco|torac\w*|addom\w*|dors\w*|schien\w*|collo|trunk|chest|abdomen|back|neck|torso|rumpf|tronc|"
            r"pecho|espalda|poitrine|dos|brust|r[üu]cken)\b",
        )
    )
    face_spared = bool(
        has_rash
        and re.search(
            r"(?:\b(?:volt\w*|vis\w*|facci\w*|face|facial|gesicht|visage|rostro)\b[\w\s,:'-]{0,24}\b(?:risparmiat\w*|spared|indenn\w*|[eé]pargn[eé]\w*|ausgespart\w*)\b|"
            r"\b(?:risparmio|sparing|senza\s+interessamento)\b[\w\s,:'-]{0,20}\b(?:volt\w*|vis\w*|facci\w*|face|facial|gesicht|visage|rostro)\b)",
            rash_txt,
            re.IGNORECASE,
        )
    )
    rash_face = (not face_spared) and bool(
        has_rash and _has_affirmative(rash_txt, r"\b(?:volt\w*|vis\w*|facci\w*|guanc\w*|front\w*|face|facial|cheeks?|forehead|gesicht|visage|rostro)\b")
    )
    rash_diffuse = bool(
        has_rash
        and _has_affirmative(
            rash_txt,
            r"\b(?:diffus\w*|generalizzat\w*|ubiquitari\w*|tutto\s+il\s+corpo|widespread|generalized|diffuse|whole\s+body)\b",
        )
    )
    rash_has_named_site = rash_lower_limbs or rash_upper_limbs or rash_trunk or rash_face
    if has_rash and (rash_diffuse or not rash_has_named_site):
        rash_upper_limbs = True
        rash_trunk = True
        if rash_diffuse:
            rash_lower_limbs = True

    has_edema = _has_affirmative(
        obs_blob,
        r"\b(?:edem\w*(?:\s+[a-zà-ú]+){0,2}\s+(?:decliv\w*|periferic\w*|pretibial\w*|malleolar\w*|improntabil\w*|agli\s+arti\s+inferiori|alle\s+caviglie)|"
        r"segno\s+della\s+fovea|(?:bilateral\s+)?(?:lower\s+extremit\w*|pretibial|dependent|leg|ankle|pedal|peripheral|pitting)\s+edema|"
        r"edemas?(?:\s+[a-zà-ú]+){0,2}\s+(?:con\s+f[oó]vea|maleolar\w*|perif[eé]ric\w*|pretibial\w*|en\s+miembros?\s+inferior\w*|en\s+tobillos?)|"
        r"signo\s+de\s+la\s+f[oó]vea|"
        r"[oœ]d[eè]mes?(?:\s+[a-zà-ú]+){0,2}\s+(?:des\s+membres?\s+inf[eé]rieurs?|p[eé]riph[eé]rique\w*|pr[eé]tibia\w*|mall[eé]olaire\w*|prenant\s+le\s+godet|aux\s+chevilles?)|"
        r"signe\s+du\s+godet|"
        r"bein[oö]dem\w*|kn[oö]chel[oö]dem\w*|unterschenkel[oö]dem\w*|pr[aä]tibial\w*\s+[oö]dem\w*|"
        r"peripher\w*\s+[oö]dem\w*|eindr[uü]ckbar\w*\s+[oö]dem\w*)\b",
    )
    _DVT_PAT = (
        r"\b(?:(?:polpaccio|gamba|arto\s+inferiore)(?:\s+(?:sinistr\w*|destr\w*))?\s+(?:tumefatt\w*|edematos\w*|teso|arrossat\w*|gonfi\w*)|"
        r"(?:tumefazion\w*|gonfiore)\s+(?:(?:del|della|al|alla)\s+)?(?:polpaccio|gamba|arto\s+inferiore)|"
        r"edem\w*\s+monolateral\w*|segno\s+di\s+homans|"
        r"(?:unilateral|left|right)\s+(?:calf|leg|lower\s+limb)\s+swelling|calf\s+swelling|"
        r"swollen\s+(?:(?:left|right)\s+)?(?:calf|leg)|"
        r"edema\s+unilateral|tumefacci[oó]n\s+(?:de\s+la\s+)?pantorrilla|"
        r"[oœ]d[eè]me\s+unilat[eé]ral|mollet\s+(?:tendu|gonfl[eé])|"
        r"einseitig\w*\s+beinschwellung|wadenschwellung)\b"
    )
    dvt_clauses = _affirmative_clauses(obs_blob, _DVT_PAT)
    has_dvt_calf = bool(dvt_clauses)
    dvt_l, dvt_r, _dvt_bi = _detect_laterality(dvt_clauses, _DVT_PAT)
    dvt_is_left = bool(has_dvt_calf and dvt_l and not dvt_r)
    has_ascites = _has_affirmative(
        obs_blob,
        r"\b(?:ascit\w*|ascitis|ascite|aszites|addome\s+(?:globos\w*|batracian\w*|disteso)|"
        r"abdominal\s+disten\w*|distensi[oó]n\s+abdominal|distension\s+abdominale|bauchumfangsvermehrung)\b",
    )

    # ---- 5-Tier Oxygen Delivery Classification (strict room-air veto + IOT + eo_txt fallback) ----
    o2_clean = o2_str.strip()
    o2_no_spo2 = re.sub(r"\bs(?:p|at)o?[2₂]\s*[:=]?\s*\d+(?:[.,]\d+)?\s*%?", " ", o2_clean, flags=re.IGNORECASE)
    has_pos_o2_num = bool(
        re.search(
            r"(?:(?:[1-9]\d*(?:[.,]\d+)?|0[.,][1-9]\d*)\s*(?:l/min|l/m|lpm|l\b)|"
            r"(?:fio[2₂]\s*[:=]?\s*)?(?:2[4-9]|[3-9]\d|100)\s*%|"
            r"fio[2₂]\s*[:=]?\s*(?:0[.,](?:2[4-9]|[3-9]\d?)|1(?:[.,]0+)?)\b)",
            o2_no_spo2,
            re.IGNORECASE,
        )
    )
    _IOT_PAT = (
        r"\b(?:iot|ett|intubat\w*|tubo\s+(?:endotracheal\w*|orotracheal\w*)|endotracheal\s+tube|"
        r"(?<!non[\s\-])(?<!non\s)ventilazion\w*\s+meccanic\w*(?:\s+invasiv\w*)?|"
        r"(?<!non[\s\-])(?<!non\s)(?:invasive\s+)?mechanical\s+ventilation|"
        r"(?<!nicht[\s\-])maschinell\w*\s+beatmung|(?<!non[\s\-])ventilation\s+m[eé]canique|"
        r"(?<!no[\s\-])ventilaci[oó]n\s+mec[aá]nica|tracheostom\w*|trach[eé]otom\w*)\b"
    )
    _CPAP_PAT = r"\b(?:cpap|niv|bipap|bilevel|ventilazion\w*\s+non\s+invasiv\w*|non[\s\-]?invasive\s+ventilation|ventilation\s+non\s+invasive|nicht[\s\-]?invasive\s+beatmung|ventilaci[oó]n\s+no\s+invasiva)\b"
    _RESERVOIR_PAT = r"\b(?:reservoir|reservorio|r[eé]servoir|non[\s\-]?rebreather|nrb|maschera\s+con\s+(?:sacca|reservoir)|mascarilla\s+con\s+reservorio|masque\s+[àa]\s+haute\s+concentration|high[\s\-]?concentration\s+mask)\b"
    _MASK_PAT = (
        r"(?<!facies a )(?<!faccia a )(?<!volto a )\b(?:venturi|"
        r"maschera(?!\s+(?:parkinson\w*|gravidic\w*|amimic\w*))|mascarilla|masque(?:\s+[àa]\s+oxyg[èe]ne|\s+simple|\s+venturi)?|sauerstoffmaske|"
        r"(?:simple\s+|face\s+|oxygen\s+)?mask(?!\s*[\- ]?like))\b"
    )
    _CANNULA_PAT = r"\b(?:occhialini|gafas\s+nasales|lunettes\s+nasales|nasenbrille|cannul\w*\s+nasal\w*|c[aá]nula\s+nasal|nasal\s+(?:cannula|prongs?)|hfnc|alti\s+flussi|high[\s\-]?flow\s+nasal)\b"

    has_aff_o2_device = bool(
        o2_clean
        and _has_affirmative(
            o2_clean,
            r"\b(?:iot|ett|intubat\w*|tubo\s+(?:endotracheal\w*|orotracheal\w*)|endotracheal|tracheostom\w*|"
            r"ventilazion\w*\s+meccanic\w*|mechanical\s+ventilation|"
            r"cpap|niv|bipap|bilevel|reservoir|reservorio|non[\s\-]?rebreather|nrb|venturi|"
            r"maschera|mascarilla|masque|sauerstoffmaske|mask|occhialini|gafas\s+nasales|lunettes\s+nasales|nasenbrille|cannul\w*|hfnc)\b",
        )
    )
    o2_explicit_room_air = bool(
        o2_clean
        and not has_pos_o2_num
        and not has_aff_o2_device
        and (
            bool(re.fullmatch(r"(?:[\s\-–—./]+|non|no|none|nessun\w*|nein|aucun\w*|ning[uú]n\w*)", o2_clean, re.IGNORECASE))
            or _has_raw(
                o2_no_spo2,
                r"(?:\b(?:aria\s+ambiente|room\s+air|aire\s+ambiente|air\s+ambiant|raumluft|aa|nessun\w*|none|n/a|n/d|"
                r"assent\w*|spontane\w*|keine?|aucune?|ning[uú]n\w*|zero)\b|"
                r"\bno\s+(?:o2|o₂|ossigen\w*|oxygen\w*|oxyg[èe]ne|ox[ií]geno|sauerstoff|terapia|suplement\w*)\b|"
                r"\b(?:o2|o₂|ossigen\w*|oxygen\w*|oxyg[èe]ne|ox[ií]geno|sauerstoff)\s*[:=]\s*(?:no|none|assent\w*|nein|non|0)\b|"
                r"\bnon\s+(?:in\s+atto|in\s+(?:ossigenoterapia|o2[\s\-]?terapia|ossigeno)|necessari\w*|somministrat\w*|richiest\w*|indicat\w*|present\w*)\b|"
                r"\b(?:senza|sin|sans|ohne)\s+(?:o2|o₂|ossigen\w*|oxygen\w*|oxyg[èe]ne|ox[ií]geno|sauerstoff|support\w*|terapi\w*)\b|"
                r"\b0(?:[.,]0+)?\s*(?:l/min|l/m|lpm|l\b|%)|"
                r"(?:fio[2₂]\s*[:=]?\s*)(?:21(?:[.,]0+)?(?:\s*%|\b)|0[.,]21\b)|"
                r"\b21(?:[.,]0+)?\s*%)",
            )
        )
    )

    def _classify_o2_tier(src: str) -> tuple[str, bool]:
        if not src:
            return "none", False
        if _has_affirmative(src, _IOT_PAT) and not _has_affirmative(src, _CPAP_PAT):
            return "intubated", False
        if _has_affirmative(src, _CPAP_PAT):
            return "cpap_niv", False
        if _has_affirmative(src, _RESERVOIR_PAT):
            return "reservoir_mask", False
        if _has_affirmative(src, _MASK_PAT):
            return "venturi_or_simple_mask", _has_raw(src, r"\bventuri\b")
        if _has_affirmative(src, _CANNULA_PAT):
            return "nasal_cannula", False
        return "none", False

    o2_device = "none"
    is_venturi = False
    if not o2_explicit_room_air:
        o2_from_field = bool(o2_clean and not re.fullmatch(r"[\s\-–—./]+", o2_clean))
        if o2_from_field:
            o2_device, is_venturi = _classify_o2_tier(" ".join(o2_clean.split()))
            if o2_device == "none":
                eo_dev, eo_vent = _classify_o2_tier(" ".join(eo_txt.split()))
                if eo_dev != "none":
                    o2_device, is_venturi = eo_dev, eo_vent
                elif has_pos_o2_num or _has_raw(o2_clean, r"\b(?:o2|ossigen\w*|oxygen|oxyg[èe]ne|ox[ií]geno|sauerstoff|fio[2₂])\b"):
                    o2_device = "nasal_cannula"
        else:
            o2_device, is_venturi = _classify_o2_tier(" ".join(eo_txt.split()))

    # ---- Clinically Accurate Monitoring Trigger (NEVER on stable non-ECG ER cases!) ----
    is_high_acuity_unit = _has_raw(
        dept_txt,
        r"\b(?:terapia\s+intensiva|utic|utip|tin|rianimazion\w*|sub[\s\-]?intensiv\w*|shock\s+room|"
        r"sala\s+rossa|sala\s+emergenz\w*|stroke\s+unit|unit[àa]\s+coronaric\w*|"
        r"icu|ccu|micu|sicu|picu|nicu|resus\w*|trauma\s+bay|critical\s+care|intensivstation|réanimation|uci)\b",
    )
    is_red_triage = _has_raw(triage_txt, r"\b(?:rosso|red|codice\s*1|priorit[àa]\s*1|emergenza|emergency|rouge|rojo|rot)\b")
    is_physio_unstable = (
        pas < vt["pa_sistolica"]["crit_low"]
        or pas >= vt["pa_sistolica"]["crit_high"]
        or pad < vt["pa_diastolica"]["crit_low"]
        or pad >= vt["pa_diastolica"]["crit_high"]
        or fc > vt["fc"]["crit_high"]
        or fc < vt["fc"]["crit_low"]
        or spo2 <= vt["spo2"]["crit_low"]
        or fr > vt["fr"]["crit_high"]
        or fr < vt["fr"]["crit_low"]
        or tc < vt["tc"]["crit_low"]
        or tc >= vt["tc"]["crit_high"]
        or gcs <= vt["gcs"]["crit_low"]
    )
    has_explicit_telemetry = _has_affirmative(
        obs_blob + ". " + pres_txt,
        r"\b(?:monitoraggio\s+(?:continuo|cardiac\w*|ecg|multiparametric\w*|emodinamic\w*)|"
        r"telemetri\w*|cardiac\s+monitor\w*|continuous\s+(?:ecg|telemetry|monitoring)|telemetry)\b",
    )
    has_ecg_exam = _has_ecg_in_exams(esami_effettuati)
    monitored = (
        is_bed_scene and (is_high_acuity_unit or is_red_triage or is_physio_unstable or has_explicit_telemetry or has_ecg_exam)
    ) or (
        is_seated and (is_high_acuity_unit or is_red_triage or has_explicit_telemetry)
    )

    is_child = age < 12.0
    is_elderly = age >= 63.0
    is_midage = 42.0 <= age < 63.0
    if age < 2.0:
        obese_bmi, thin_bmi = 19.5, 14.0
    elif age < 5.0:
        obese_bmi, thin_bmi = 18.2, 13.8
    elif age < 9.0:
        obese_bmi, thin_bmi = 20.0, 13.8
    elif age < 12.0:
        obese_bmi, thin_bmi = 23.0, 14.5
    else:
        obese_bmi, thin_bmi = 29.5, 18.8
    is_obese = bmi >= obese_bmi
    is_thin = bmi <= thin_bmi

    # Deterministic per-case visual identity seed (100% reproducible across reloads & themes)
    seed_key = "|".join(
        [
            str(paz.get("iniziali") or "").strip().lower(),
            str(int(round(age))),
            "F" if is_female else "M",
            str(int(round(weight))),
            str(int(round(height))),
            chief_txt.strip().lower()[:36],
            dept_txt.strip().lower()[:24],
        ]
    )
    case_seed = zlib.crc32(seed_key.encode("utf-8")) & 0xFFFFFFFF
    phototype = _detect_skin_phototype(f"{skin_txt}. {insp_txt}. {pres_txt[:240]}", case_seed)

    # Varied realistic hair palette harmonized with age & phototype
    if is_elderly:
        elderly_hairs = (
            ("#EAEFF5", "#C4CBD5", "#8B95A3"),
            ("#E2E6EC", "#B5BCC7", "#7D8796"),
            ("#D5DBE3", "#9BA3AF", "#646D7A"),
        )
        hair_hi, hair_mid, hair_sh = elderly_hairs[(case_seed >> 3) % len(elderly_hairs)]
    elif phototype in ("deep_brown", "east_asian"):
        dark_hairs = (
            ("#3A3533", "#201C1B", "#100D0C"),
            ("#493D36", "#2C221D", "#16100D"),
        )
        hair_hi, hair_mid, hair_sh = dark_hairs[(case_seed >> 3) % len(dark_hairs)]
    elif is_midage:
        mid_hairs = (
            ("#6A5A50", "#463A34", "#28201C"),
            ("#56463D", "#362B25", "#1C1512"),
            ("#7B5E48", "#533C2C", "#312117"),
        )
        hair_hi, hair_mid, hair_sh = mid_hairs[(case_seed >> 3) % len(mid_hairs)]
    elif is_female:
        fem_hairs = (
            ("#754F38", "#4D3021", "#2B1810"),
            ("#4A3A33", "#2C211D", "#17100E"),
            ("#946B47", "#69482C", "#3F2817"),
            ("#63463A", "#412C24", "#241612"),
        )
        hair_hi, hair_mid, hair_sh = fem_hairs[(case_seed >> 3) % len(fem_hairs)]
    else:
        male_hairs = (
            ("#5B4538", "#3B2B22", "#1F1510"),
            ("#433834", "#271F1D", "#140F0E"),
            ("#7F5F44", "#583E2A", "#332216"),
            ("#685343", "#47372B", "#281D16"),
        )
        hair_hi, hair_mid, hair_sh = male_hairs[(case_seed >> 3) % len(male_hairs)]

    # Varied iris palette harmonized with phototype (high contrast for pupil clinical signs)
    if phototype in ("deep_brown", "east_asian", "olive_tan"):
        iris_palettes = (("#5D4233", "#3B281D", "#1B110C"), ("#72533E", "#4A3426", "#231710"))
    else:
        iris_palettes = (
            ("#765B4B", "#4A362C", "#261B15"),
            ("#6B7752", "#464F33", "#232919"),
            ("#64819B", "#3E566B", "#1F2E3D"),
            ("#5C4334", "#38261C", "#1B110C"),
        )
    iris_hi, iris_mid, iris_rim = iris_palettes[(case_seed >> 6) % len(iris_palettes)]

    # Light / Dark palette
    if is_dark:
        bg_top, bg_bot = "#1E2226", "#16191D"
        frame_stroke = "#363A40"
        floor_col = "#0E1013"
        bed_frame, bed_rail = "#252B32", "#47525E"
        mattress_hi, mattress_lo = "#2E3640", "#242B33"
        pillow_hi, pillow_sh = "#3E4854", "#2B333D"
        sheet_hi, sheet_mid, sheet_sh = "#354854", "#293944", "#1F2B34"
        chair_hi, chair_sh, chair_leg, chair_metal_hi = "#434D59", "#2A323B", "#5B6673", "#8896A6"
        gown_hi, gown_mid, gown_sh = "#258086", "#195D63", "#0E393D"
        outpatient_tops = (
            ("#258086", "#195D63", "#0E393D"),  # clinical slate teal
            ("#3D5878", "#2B415C", "#1A293B"),  # muted navy
            ("#4D6E60", "#385247", "#23362E"),  # sage olive
            ("#744854", "#56333D", "#361E25"),  # muted burgundy
        )
        pants_lit, pants_hi, pants_sh, pants_deep = "#46586B", "#344353", "#222C37", "#121820"
        shoe_hi, shoe_sh = "#303842", "#171C22"
    else:
        bg_top, bg_bot = "#F5F8FA", "#E9F0F4"
        frame_stroke = "#DCE2E7"
        floor_col = "#D4DEE6"
        bed_frame, bed_rail = "#C3CFD9", "#93A4B3"
        mattress_hi, mattress_lo = "#FFFFFF", "#EEF3F7"
        pillow_hi, pillow_sh = "#FFFFFF", "#DCE5ED"
        sheet_hi, sheet_mid, sheet_sh = "#E4F0F4", "#CEE2E8", "#AEC8D1"
        chair_hi, chair_sh, chair_leg, chair_metal_hi = "#D6E0E8", "#B0C0CC", "#7D8F9E", "#B6C6D4"
        gown_hi, gown_mid, gown_sh = "#2A929B", "#1B6E76", "#114A50"
        outpatient_tops = (
            ("#2A929B", "#1B6E76", "#114A50"),  # clinical slate teal
            ("#4A6A8E", "#344F6E", "#21354C"),  # muted navy
            ("#5A7E6E", "#436053", "#2C4238"),  # sage olive
            ("#8A5664", "#683D49", "#46262F"),  # muted burgundy
        )
        pants_lit, pants_hi, pants_sh, pants_deep = "#62788E", "#4E6174", "#374656", "#232F3B"
        shoe_hi, shoe_sh = "#4E5A68", "#28303A"

    pal = _skin_palette(
        is_jaundiced=has_jaundice,
        is_central_cyanosis=has_central_cyanosis,
        is_acrocyanosis=has_acrocyanosis,
        is_pale=has_pallor,
        is_flushed=has_flushed,
        phototype=phototype,
    )

    # ---- Parametric Anthropometric Coordinates (280 x 436) ----
    cx = 140.0
    head_ratio = 1.12 if is_child else 1.0
    if is_child:
        w_sh = 36.0 + (6.5 if is_obese else (-3.5 if is_thin else (-2.0 if is_female else 1.0)))
    elif is_female:
        w_sh = 45.5 if is_obese else (35.5 if is_thin else 37.5)
    else:
        w_sh = 50.5 if is_obese else (38.5 if is_thin else 44.5)
    w_waist = (31.5 if not is_female else 26.5) + (9.0 if is_obese else (-4.0 if is_thin else 0.0))
    if has_ascites:
        w_waist += 7.5
    w_hip = (33.5 if not is_female else 35.5) + (7.0 if is_obese else (-4.0 if is_thin else 0.0))
    arm_w = 13.0 + (3.0 if is_obese else (-2.0 if is_thin else (-1.0 if is_female else 0.5)))
    thigh_w = 17.5 + (4.0 if is_obese else (-3.0 if is_thin else 0.5))
    calf_w = 12.5 + (2.5 if is_obese else (-2.0 if is_thin else 0.0))
    neck_w = 10.2 + (2.0 if is_obese else (-1.4 if is_thin or is_female else 0.4))

    head_cy = 104.0 if is_seated else 58.0
    rx_h = (22.0 + (2.0 if is_obese else (-1.4 if is_thin else (-1.0 if is_female else 0.5)))) * head_ratio
    ry_h = 26.0 * head_ratio
    skull_top_y = head_cy - 1.0 - 0.78 * ry_h  # Exact cubic Bezier apex of cranium
    chin_y = head_cy + ry_h
    neck_top = chin_y - 3.5
    sh_y = chin_y + 13.0
    chest_y = sh_y + 38.0
    waist_y = sh_y + 78.0
    hip_y = sh_y + 114.0

    if is_seated:
        knee_y = hip_y + 46.0
        ankle_y = knee_y + (84.0 if scene_mode == "wheelchair" else 92.0)
        foot_y = ankle_y + (14.0 if scene_mode == "wheelchair" else 15.0)  # chair sole flush at y=412
        leg_sep = max(16.0, w_hip * 0.47)
        knee_sep = leg_sep + 5.5
        ankle_sep = leg_sep + 2.5
    else:
        knee_y = hip_y + 92.0
        ankle_y = knee_y + 92.0
        foot_y = ankle_y + 15.0  # sole flush at y=412
        leg_sep = 14.5 + (2.5 if is_obese else 0.0)
        knee_sep = leg_sep
        ankle_sep = leg_sep - 1.0

    if is_child:
        body_scale = round(0.56 + 0.30 * min(1.0, age / 12.0), 3)
        if scene_mode == "standing":
            y_shift = 412.0 - (foot_y + 2.0) * body_scale
        elif is_bed_scene:
            y_shift = 58.0 - head_cy * body_scale
        else:
            y_shift = 279.0 - (hip_y + 21.0) * body_scale  # Keeps any pediatric age seated squarely on cushion y=274
    elif scene_mode == "standing":
        ref_h = 164.0 if is_female else 175.0
        body_scale = round(max(0.96, min(1.04, 1.0 + (height - ref_h) * 0.002)), 3)
        y_shift = (412.0 - (foot_y + 2.0) * body_scale) if body_scale != 1.0 else 0.0
    else:
        body_scale = 1.0
        y_shift = 0.0

    body_transform = f' transform="translate({cx*(1-body_scale):.1f},{y_shift:.1f}) scale({body_scale:.3f})"' if body_scale != 1.0 else ""
    off_right_x = (286.0 - cx * (1.0 - body_scale)) / body_scale if body_scale != 1.0 else 286.0

    outpatient_attire = (scene_mode in ("chair", "standing", "wheelchair")) and not monitored
    if outpatient_attire:
        gown_hi, gown_mid, gown_sh = outpatient_tops[(case_seed >> 9) % len(outpatient_tops)]
    # Modest mid-to-lower thigh hospital gown (>= 64% hip->knee in bed/standing, over knees when seated inpatient)
    gown_hem = (knee_y + 4.0) if is_seated else (hip_y + 0.64 * (knee_y - hip_y))
    expose_lower_legs = has_dvt_calf or has_edema or rash_lower_limbs

    # =========================================================================
    # 1. SCENE BACKDROPS & FOREGROUND BED SHEET (100% opaque)
    # =========================================================================
    scene_back_svg = ""
    sheet_front_svg = ""
    eff_sh = w_sh * body_scale
    eff_hip = w_hip * body_scale

    if scene_mode in ("bed_supine", "bed_fowler"):
        is_fowler = scene_mode == "bed_fowler"
        head_pillows = (
            # Raised inclined Fowler backrest + sculpted wedge bolster + plump pillow + soft hinge band
            f'<path d="M 34 156 L 42 18 Q 140 12 238 18 L 246 156 Z" fill="{bed_frame}" opacity="0.44" stroke="{bed_rail}" stroke-width="1.0"/>'
            f'<path d="M 40 148 L 46 28 Q 140 22 234 28 L 240 148 Z" fill="url(#pillowGrad)" opacity="0.54"/>'
            f'<rect x="48" y="34" width="184" height="72" rx="18" fill="url(#pillowGrad)" stroke="{bed_rail}" stroke-width="0.9"/>'
            f'<rect x="60" y="24" width="160" height="58" rx="16" fill="url(#pillowGrad)" stroke="{bed_rail}" stroke-width="0.95"/>'
            f'<ellipse cx="{cx:.1f}" cy="58" rx="38" ry="17" fill="{pillow_sh}" opacity="0.44" filter="url(#aoSoft)"/>'
            f'<rect x="30" y="156" width="220" height="6" rx="2" fill="{bed_frame}" opacity="0.32"/>'
            if is_fowler
            else
            f'<rect x="52" y="28" width="176" height="68" rx="18" fill="url(#pillowGrad)" stroke="{bed_rail}" stroke-width="0.95"/>'
            f'<ellipse cx="{cx:.1f}" cy="60" rx="42" ry="19" fill="{pillow_sh}" opacity="0.44" filter="url(#aoSoft)"/>'
        )
        scene_back_svg = (
            f'<rect x="20" y="14" width="240" height="410" rx="16" fill="{bed_frame}" opacity="0.52"/>'
            f'<rect x="28" y="20" width="224" height="396" rx="13" fill="url(#mattressGrad)" stroke="{bed_rail}" stroke-width="1.3"/>'
            # Headboard & Footboard bars
            f'<rect x="34" y="14" width="212" height="9" rx="4.5" fill="{bed_rail}" opacity="0.88"/>'
            f'<rect x="38" y="415" width="204" height="7.5" rx="3.5" fill="{bed_rail}" opacity="0.82"/>'
            + head_pillows
            # Split hospital side rails with subtle stanchions
            + f'<rect x="19" y="138" width="7" height="146" rx="3.5" fill="{bed_rail}"/>'
            f'<rect x="254" y="138" width="7" height="146" rx="3.5" fill="{bed_rail}"/>'
            f'<rect x="25" y="158" width="5" height="6" rx="1" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="25" y="258" width="5" height="6" rx="1" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="250" y="158" width="5" height="6" rx="1" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="250" y="258" width="5" height="6" rx="1" fill="{bed_rail}" opacity="0.7"/>'
        )
        # Canvas-mapped top of foreground bed sheet (clears adult & pediatric fingertips in both Fowler & supine!)
        sheet_top_c = y_shift + (hip_y + (42.0 if is_fowler else 42.5)) * body_scale
        foot_y_c = min(408.0, y_shift + foot_y * body_scale)
        sheet_mid_c = sheet_top_c + (foot_y_c - sheet_top_c) * 0.55
        leg_sep_c = leg_sep * body_scale
        if not expose_lower_legs:
            # 100% opaque hospital sheet with 3D draped leg-crest highlights & central fold valley
            sheet_front_svg = (
                f'<path d="M 29 {sheet_top_c:.1f} Q {cx:.1f} {sheet_top_c-6.5:.1f} 251 {sheet_top_c:.1f} '
                f'L 251 405 Q 251 415 240 415 L 40 415 Q 29 415 29 405 Z" '
                f'fill="url(#sheetGrad)" stroke="{bed_rail}" stroke-width="0.9"/>'
                # Folded upper cotton cuff (100% opaque) + cast shadow beneath cuff
                f'<path d="M 29 {sheet_top_c:.1f} Q {cx:.1f} {sheet_top_c-6.5:.1f} 251 {sheet_top_c:.1f} '
                f'L 251 {sheet_top_c+16.5:.1f} Q {cx:.1f} {sheet_top_c+10.0:.1f} 29 {sheet_top_c+16.5:.1f} Z" '
                f'fill="{sheet_hi}" stroke="{bed_rail}" stroke-width="0.75"/>'
                f'<path d="M 31 {sheet_top_c+18.0:.1f} Q {cx:.1f} {sheet_top_c+12.0:.1f} 249 {sheet_top_c+18.0:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="3.6" opacity="0.62" filter="url(#aoSoft)"/>'
                # Organic 3D cloth draping over lower limbs (NO X-ray transparency!)
                f'<path d="M {cx-leg_sep_c-3:.1f} {sheet_top_c+26:.1f} Q {cx-leg_sep_c-1:.1f} {sheet_mid_c:.1f} {cx-leg_sep_c:.1f} {foot_y_c-6:.1f}" '
                f'fill="none" stroke="{sheet_hi}" stroke-width="4.0" opacity="0.38" stroke-linecap="round" filter="url(#aoSoft)"/>'
                f'<path d="M {cx+leg_sep_c+3:.1f} {sheet_top_c+26:.1f} Q {cx+leg_sep_c+1:.1f} {sheet_mid_c:.1f} {cx+leg_sep_c:.1f} {foot_y_c-6:.1f}" '
                f'fill="none" stroke="{sheet_hi}" stroke-width="4.0" opacity="0.38" stroke-linecap="round" filter="url(#aoSoft)"/>'
                f'<path d="M {cx:.1f} {sheet_top_c+24:.1f} L {cx:.1f} {foot_y_c-12:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="5.2" opacity="0.34" stroke-linecap="round" filter="url(#aoSoft)"/>'
                f'<path d="M 48 {sheet_top_c+34:.1f} Q 54 {sheet_top_c+66:.1f} 44 {foot_y_c-16:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="1.4" opacity="0.28" stroke-linecap="round"/>'
                f'<path d="M 232 {sheet_top_c+34:.1f} Q 226 {sheet_top_c+66:.1f} 236 {foot_y_c-16:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="1.4" opacity="0.28" stroke-linecap="round"/>'
                f'<path d="M 64 {sheet_top_c+74:.1f} Q {cx-24:.1f} {sheet_top_c+82:.1f} {cx-6:.1f} {sheet_top_c+76:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="1.1" opacity="0.22" stroke-linecap="round"/>'
                f'<path d="M 216 {sheet_top_c+92:.1f} Q {cx+24:.1f} {sheet_top_c+98:.1f} {cx+8:.1f} {sheet_top_c+92:.1f}" '
                f'fill="none" stroke="{sheet_sh}" stroke-width="1.1" opacity="0.22" stroke-linecap="round"/>'
            )
        else:
            # Neatly folded blanket roll tucked cleanly behind/below feet at footboard (y=413.5..423) so bare feet are 100% unobstructed!
            scene_back_svg += (
                f'<rect x="30" y="413.5" width="220" height="9.5" rx="4.5" fill="url(#sheetGrad)" stroke="{bed_rail}" stroke-width="0.85"/>'
                f'<path d="M 33 416 Q {cx:.1f} 414 247 416" fill="none" stroke="{sheet_hi}" stroke-width="1.8" opacity="0.72"/>'
            )
    elif scene_mode == "stretcher":
        sheet_top_c = y_shift + (hip_y + 42.5) * body_scale
        foot_y_c = min(404.0, y_shift + foot_y * body_scale)
        sheet_mid_c = sheet_top_c + (foot_y_c - sheet_top_c) * 0.55
        leg_sep_c = leg_sep * body_scale
        scene_back_svg = (
            f'<rect x="40" y="16" width="200" height="404" rx="16" fill="{bed_frame}" opacity="0.58"/>'
            # 4 dark rubber corner bumpers
            f'<rect x="38" y="15" width="12" height="12" rx="4" fill="#2A3138"/>'
            f'<rect x="230" y="15" width="12" height="12" rx="4" fill="#2A3138"/>'
            f'<rect x="38" y="409" width="12" height="12" rx="4" fill="#2A3138"/>'
            f'<rect x="230" y="409" width="12" height="12" rx="4" fill="#2A3138"/>'
            f'<rect x="48" y="22" width="184" height="392" rx="13" fill="url(#mattressGrad)" stroke="{bed_rail}" stroke-width="1.4"/>'
            f'<rect x="54" y="28" width="172" height="380" rx="10" fill="none" stroke="{bed_rail}" stroke-width="0.6" opacity="0.45"/>'
            f'<rect x="68" y="28" width="144" height="58" rx="14" fill="url(#pillowGrad)" stroke="{bed_rail}" stroke-width="0.9"/>'
            f'<rect x="39" y="122" width="5.5" height="172" rx="2.75" fill="{bed_rail}"/>'
            f'<rect x="235.5" y="122" width="5.5" height="172" rx="2.75" fill="{bed_rail}"/>'
            f'<rect x="44" y="144" width="5" height="5" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="44" y="268" width="5" height="5" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="231" y="144" width="5" height="5" fill="{bed_rail}" opacity="0.7"/>'
            f'<rect x="231" y="268" width="5" height="5" fill="{bed_rail}" opacity="0.7"/>'
        )
        if not expose_lower_legs:
            # Clean EMS transport blanket/sheet neatly tucked within stretcher rails
            sheet_front_svg = (
                f'<path d="M 50 {sheet_top_c:.1f} Q {cx:.1f} {sheet_top_c-5.5:.1f} 230 {sheet_top_c:.1f} '
                f'L 230 404 Q 230 412 220 412 L 60 412 Q 50 412 50 404 Z" '
                f'fill="url(#sheetGrad)" stroke="{bed_rail}" stroke-width="0.85"/>'
                f'<path d="M 50 {sheet_top_c:.1f} Q {cx:.1f} {sheet_top_c-5.5:.1f} 230 {sheet_top_c:.1f} '
                f'L 230 {sheet_top_c+14.0:.1f} Q {cx:.1f} {sheet_top_c+8.5:.1f} 50 {sheet_top_c+14.0:.1f} Z" '
                f'fill="{sheet_hi}" stroke="{bed_rail}" stroke-width="0.7"/>'
                f'<path d="M {cx-leg_sep_c-2:.1f} {sheet_top_c+22:.1f} Q {cx-leg_sep_c:.1f} {sheet_mid_c:.1f} {cx-leg_sep_c:.1f} {foot_y_c-6:.1f}" '
                f'fill="none" stroke="{sheet_hi}" stroke-width="3.6" opacity="0.34" stroke-linecap="round" filter="url(#aoSoft)"/>'
                f'<path d="M {cx+leg_sep_c+2:.1f} {sheet_top_c+22:.1f} Q {cx+leg_sep_c:.1f} {sheet_mid_c:.1f} {cx+leg_sep_c:.1f} {foot_y_c-6:.1f}" '
                f'fill="none" stroke="{sheet_hi}" stroke-width="3.6" opacity="0.34" stroke-linecap="round" filter="url(#aoSoft)"/>'
            )
        else:
            scene_back_svg += (
                f'<rect x="52" y="413.0" width="176" height="8.5" rx="4.0" fill="url(#sheetGrad)" stroke="{bed_rail}" stroke-width="0.8"/>'
            )
    elif scene_mode == "chair":
        # Sleek, ergonomically proportioned modern clinical chair (seat at y=272..294, armrests clear of elbows!)
        chair_hw = max(41.0 if is_child else 53.0, eff_sh + 10.5, eff_hip + 13.5)
        back_hw = chair_hw - 1.5
        arm_x_off = max(chair_hw + 4.0, (w_sh + 3.0 + arm_w * 0.44 + 6.5) * body_scale)
        arm_pad_y = y_shift + (waist_y + 17.5) * body_scale
        scene_back_svg = (
            f'<ellipse cx="{cx:.1f}" cy="414.5" rx="{chair_hw+18:.1f}" ry="8.5" fill="{floor_col}" opacity="0.82" filter="url(#aoWide)"/>'
            # Recessed rear legs
            f'<line x1="{cx-(chair_hw-13):.1f}" y1="292" x2="{cx-(chair_hw-10):.1f}" y2="399" stroke="{chair_leg}" stroke-width="3.6" opacity="0.54" stroke-linecap="round"/>'
            f'<line x1="{cx+(chair_hw-13):.1f}" y1="292" x2="{cx+(chair_hw-10):.1f}" y2="399" stroke="{chair_leg}" stroke-width="3.6" opacity="0.54" stroke-linecap="round"/>'
            # Front legs touching floor y=412 with metallic specular edge & dark rubber glides
            f'<line x1="{cx-(chair_hw-6):.1f}" y1="292" x2="{cx-(chair_hw-3):.1f}" y2="411.5" stroke="{chair_leg}" stroke-width="4.4" stroke-linecap="round"/>'
            f'<line x1="{cx+(chair_hw-6):.1f}" y1="292" x2="{cx+(chair_hw-3):.1f}" y2="411.5" stroke="{chair_leg}" stroke-width="4.4" stroke-linecap="round"/>'
            f'<line x1="{cx-(chair_hw-6.9):.1f}" y1="295" x2="{cx-(chair_hw-3.9):.1f}" y2="408.0" stroke="{chair_metal_hi}" stroke-width="0.95" opacity="0.52" stroke-linecap="round"/>'
            f'<line x1="{cx+(chair_hw-6.9):.1f}" y1="295" x2="{cx+(chair_hw-3.9):.1f}" y2="408.0" stroke="{chair_metal_hi}" stroke-width="0.95" opacity="0.52" stroke-linecap="round"/>'
            f'<ellipse cx="{cx-(chair_hw-3):.1f}" cy="412.2" rx="3.2" ry="1.6" fill="#23282E"/>'
            f'<ellipse cx="{cx+(chair_hw-3):.1f}" cy="412.2" rx="3.2" ry="1.6" fill="#23282E"/>'
            # Under-seat frame rail
            f'<line x1="{cx-(chair_hw-6):.1f}" y1="296" x2="{cx+(chair_hw-6):.1f}" y2="296" stroke="{chair_leg}" stroke-width="3.0" opacity="0.8"/>'
            # Upholstered clinical backrest framing torso cleanly + subtle top-edge sheen
            f'<rect x="{cx-back_hw:.1f}" y="148" width="{2*back_hw:.1f}" height="126" rx="14" fill="url(#chairGrad)" stroke="{chair_leg}" stroke-width="1.2"/>'
            f'<path d="M {cx-back_hw+12:.1f} 150.2 L {cx+back_hw-12:.1f} 150.2" stroke="#FFFFFF" stroke-width="1.0" opacity="0.18" stroke-linecap="round"/>'
            f'<rect x="{cx-back_hw+7:.1f}" y="158" width="{2*back_hw-14:.1f}" height="104" rx="9" fill="none" stroke="{chair_hi}" stroke-width="0.9" opacity="0.34"/>'
            # Sleek T-armrest posts & padded caps positioned cleanly outside/below seated elbows
            f'<line x1="{cx-arm_x_off:.1f}" y1="{arm_pad_y+5:.1f}" x2="{cx-arm_x_off:.1f}" y2="288" stroke="{chair_leg}" stroke-width="3.4" stroke-linecap="round"/>'
            f'<line x1="{cx+arm_x_off:.1f}" y1="{arm_pad_y+5:.1f}" x2="{cx+arm_x_off:.1f}" y2="288" stroke="{chair_leg}" stroke-width="3.4" stroke-linecap="round"/>'
            f'<line x1="{cx-arm_x_off:.1f}" y1="286" x2="{cx-chair_hw+3:.1f}" y2="286" stroke="{chair_leg}" stroke-width="3.0" stroke-linecap="round"/>'
            f'<line x1="{cx+arm_x_off:.1f}" y1="286" x2="{cx+chair_hw-3:.1f}" y2="286" stroke="{chair_leg}" stroke-width="3.0" stroke-linecap="round"/>'
            f'<rect x="{cx-arm_x_off-5.0:.1f}" y="{arm_pad_y:.1f}" width="10.5" height="9.0" rx="4.2" fill="{chair_sh}" stroke="{chair_leg}" stroke-width="1.0"/>'
            f'<rect x="{cx+arm_x_off-5.5:.1f}" y="{arm_pad_y:.1f}" width="10.5" height="9.0" rx="4.2" fill="{chair_sh}" stroke="{chair_leg}" stroke-width="1.0"/>'
            # Contoured seat cushion + subtle seated contact shadow & front bevel
            f'<rect x="{cx-chair_hw:.1f}" y="272" width="{2*chair_hw:.1f}" height="22" rx="8" fill="url(#chairGrad)" stroke="{chair_leg}" stroke-width="1.2"/>'
            f'<rect x="{cx-chair_hw+6:.1f}" y="272.5" width="{2*chair_hw-12:.1f}" height="10" rx="5" fill="url(#seatShadowGrad)"/>'
            f'<path d="M {cx-chair_hw+5:.1f} 290 L {cx+chair_hw-5:.1f} 290" stroke="{chair_sh}" stroke-width="2.8" opacity="0.58" stroke-linecap="round"/>'
        )
    elif scene_mode == "wheelchair":
        wc_hw = max(40.0 if is_child else 50.0, eff_sh + 6.5, eff_hip + 11.5)
        wc_back_hw = wc_hw - 4.0
        wc_arm_x = max(wc_hw + 3.5, (w_sh + 3.0 + arm_w * 0.44 + 5.5) * body_scale)
        wc_arm_y = y_shift + (waist_y + 17.5) * body_scale
        footplate_y = y_shift + (foot_y + 1.5) * body_scale
        ank_sep_c = ankle_sep * body_scale
        fp_w = 28.0 * body_scale
        scene_back_svg = (
            f'<ellipse cx="{cx:.1f}" cy="414.5" rx="{wc_hw+26:.1f}" ry="9.0" fill="{floor_col}" opacity="0.82" filter="url(#aoWide)"/>'
            # Realistic rear propulsion tires flush with floor y=412 + metallic push-rims + hubs + axles
            f'<rect x="{cx-wc_hw-16:.1f}" y="264" width="11" height="148" rx="5.5" fill="#1C2127" stroke="{chair_leg}" stroke-width="1.3"/>'
            f'<rect x="{cx+wc_hw+5:.1f}" y="264" width="11" height="148" rx="5.5" fill="#1C2127" stroke="{chair_leg}" stroke-width="1.3"/>'
            f'<rect x="{cx-wc_hw-21:.1f}" y="278" width="3.8" height="120" rx="1.9" fill="{chair_leg}" opacity="0.88"/>'
            f'<rect x="{cx+wc_hw+17.2:.1f}" y="278" width="3.8" height="120" rx="1.9" fill="{chair_leg}" opacity="0.88"/>'
            f'<circle cx="{cx-wc_hw-10.5:.1f}" cy="338" r="4.0" fill="{chair_hi}" stroke="{chair_leg}" stroke-width="1.0"/>'
            f'<circle cx="{cx+wc_hw+10.5:.1f}" cy="338" r="4.0" fill="{chair_hi}" stroke="{chair_leg}" stroke-width="1.0"/>'
            f'<line x1="{cx-wc_hw-6:.1f}" y1="338" x2="{cx-wc_hw+6:.1f}" y2="338" stroke="{chair_leg}" stroke-width="3.2"/>'
            f'<line x1="{cx+wc_hw-6:.1f}" y1="338" x2="{cx+wc_hw+6:.1f}" y2="338" stroke="{chair_leg}" stroke-width="3.2"/>'
            # Front caster wheels touching floor y=412
            f'<rect x="{cx-wc_hw+6:.1f}" y="386" width="5.5" height="26" rx="2.7" fill="#232830" stroke="{chair_leg}" stroke-width="0.9"/>'
            f'<rect x="{cx+wc_hw-11.5:.1f}" y="386" width="5.5" height="26" rx="2.7" fill="#232830" stroke="{chair_leg}" stroke-width="0.9"/>'
            # Push uprights & handles
            f'<line x1="{cx-wc_hw+3:.1f}" y1="134" x2="{cx-wc_hw+3:.1f}" y2="292" stroke="{chair_leg}" stroke-width="4.0" stroke-linecap="round"/>'
            f'<line x1="{cx+wc_hw-3:.1f}" y1="134" x2="{cx+wc_hw-3:.1f}" y2="292" stroke="{chair_leg}" stroke-width="4.0" stroke-linecap="round"/>'
            f'<rect x="{cx-wc_hw-1:.1f}" y="124" width="8" height="15" rx="3.5" fill="#2A3038"/>'
            f'<rect x="{cx+wc_hw-7:.1f}" y="124" width="8" height="15" rx="3.5" fill="#2A3038"/>'
            # Sling backrest, elbow-clear armrests & seat sling
            f'<rect x="{cx-wc_back_hw:.1f}" y="160" width="{2*wc_back_hw:.1f}" height="114" rx="9" fill="url(#chairGrad)" stroke="{chair_leg}" stroke-width="1.15"/>'
            f'<line x1="{cx-wc_arm_x:.1f}" y1="{wc_arm_y+5:.1f}" x2="{cx-wc_arm_x:.1f}" y2="288" stroke="{chair_leg}" stroke-width="3.2"/>'
            f'<line x1="{cx+wc_arm_x:.1f}" y1="{wc_arm_y+5:.1f}" x2="{cx+wc_arm_x:.1f}" y2="288" stroke="{chair_leg}" stroke-width="3.2"/>'
            f'<rect x="{cx-wc_arm_x-4.5:.1f}" y="{wc_arm_y:.1f}" width="9.5" height="8.5" rx="3.8" fill="{chair_sh}" stroke="{chair_leg}" stroke-width="0.95"/>'
            f'<rect x="{cx+wc_arm_x-5.0:.1f}" y="{wc_arm_y:.1f}" width="9.5" height="8.5" rx="3.8" fill="{chair_sh}" stroke="{chair_leg}" stroke-width="0.95"/>'
            f'<rect x="{cx-wc_hw:.1f}" y="274" width="{2*wc_hw:.1f}" height="20" rx="6" fill="url(#chairGrad)" stroke="{chair_leg}" stroke-width="1.15"/>'
            # Dynamic footrest hangers & twin footplates aligned directly beneath shoes
            f'<line x1="{cx-wc_hw+6:.1f}" y1="294" x2="{cx-ank_sep_c-fp_w*0.42:.1f}" y2="{footplate_y:.1f}" stroke="{chair_leg}" stroke-width="3.2" stroke-linecap="round"/>'
            f'<line x1="{cx+wc_hw-6:.1f}" y1="294" x2="{cx+ank_sep_c+fp_w*0.42:.1f}" y2="{footplate_y:.1f}" stroke="{chair_leg}" stroke-width="3.2" stroke-linecap="round"/>'
            f'<rect x="{cx-ank_sep_c-fp_w*0.5:.1f}" y="{footplate_y:.1f}" width="{fp_w:.1f}" height="5.5" rx="2.5" fill="{chair_leg}"/>'
            f'<rect x="{cx+ank_sep_c-fp_w*0.5:.1f}" y="{footplate_y:.1f}" width="{fp_w:.1f}" height="5.5" rx="2.5" fill="{chair_leg}"/>'
        )
    else:  # standing
        scene_back_svg = (
            f'<ellipse cx="{cx:.1f}" cy="414.5" rx="{max(56.0, eff_sh+16):.1f}" ry="9.0" fill="{floor_col}" opacity="0.82" filter="url(#aoWide)"/>'
        )

    # =========================================================================
    # 2. FACE, EYES, BROWS, NOSE, LIPS & VOLUMINOUS MULTI-LAYERED HAIR
    # =========================================================================
    eye_y = head_cy - 1.5
    eye_dx = 8.4 * head_ratio
    # Anatomical perspective: patient's right eye is at viewer-left (`pr_l`), patient's left eye is at viewer-right (`pr_r`)
    pr_right_eye = 2.2
    pr_left_eye = 2.2
    if has_horner:
        if ptosis_left and not ptosis_right:
            pr_left_eye = 1.55
        elif ptosis_right and not ptosis_left:
            pr_right_eye = 1.55
        else:
            pr_right_eye = 1.55
            pr_left_eye = 1.55
    else:
        if miosis:
            if miosis_l and not miosis_r:
                pr_left_eye = 1.55
            elif miosis_r and not miosis_l:
                pr_right_eye = 1.55
            elif anisocoria and not miosis_bi:
                if ptosis_left and not ptosis_right:
                    pr_left_eye = 1.55
                else:
                    pr_right_eye = 1.55
            else:
                pr_right_eye = 1.55
                pr_left_eye = 1.55
        if mydriasis:
            if myd_l and not myd_r:
                pr_left_eye = 3.1
            elif myd_r and not myd_l:
                pr_right_eye = 3.1
            elif anisocoria and not myd_bi:
                if ptosis_left and not ptosis_right:
                    pr_left_eye = 3.1
                elif ptosis_right and not ptosis_left:
                    pr_right_eye = 3.1
                else:
                    pr_left_eye = 3.1
            else:
                pr_right_eye = 3.1
                pr_left_eye = 3.1
        if anisocoria and not miosis and not mydriasis:
            pr_right_eye = 2.9
            pr_left_eye = 1.55
    pr_l, pr_r = pr_right_eye, pr_left_eye
    # Exophthalmos: enlarged vertical palpebral fissure with unchanged iris -> visible superior/inferior scleral show
    iris_r = 3.2 if exophthalmos else 3.3
    eye_ry = 4.3 if exophthalmos else (2.7 if eyes_drowsy else 3.2)

    if eyes_closed:
        eyes_svg = (
            f'<path d="M {cx-eye_dx-4.6:.1f} {eye_y:.1f} Q {cx-eye_dx:.1f} {eye_y+3.0:.1f} {cx-eye_dx+4.6:.1f} {eye_y:.1f}" fill="none" stroke="#3A2B24" stroke-width="1.5" stroke-linecap="round"/>'
            f'<path d="M {cx+eye_dx-4.6:.1f} {eye_y:.1f} Q {cx+eye_dx:.1f} {eye_y+3.0:.1f} {cx+eye_dx+4.6:.1f} {eye_y:.1f}" fill="none" stroke="#3A2B24" stroke-width="1.5" stroke-linecap="round"/>'
        )
    else:
        def _one_eye(ex: float, pr: float, clip_id: str, has_ptosis: bool = False) -> str:
            lid_drop = 2.15 if has_ptosis else (1.75 if eyes_drowsy else 0.0)
            return (
                f'<g clip-path="url(#{clip_id})">'
                f'<ellipse cx="{ex:.1f}" cy="{eye_y:.1f}" rx="4.9" ry="{eye_ry:.1f}" fill="{pal["sclera"]}"/>'
                # Subtle upper-eyelid cast shadow across sclera for natural ocular depth
                f'<rect x="{ex-5.5:.1f}" y="{eye_y-eye_ry-0.5:.1f}" width="11.0" height="2.2" fill="#0F172A" opacity="0.14"/>'
                f'<circle cx="{ex:.1f}" cy="{eye_y:.1f}" r="{iris_r:.1f}" fill="url(#irisGrad)"/>'
                f'<circle cx="{ex:.1f}" cy="{eye_y:.1f}" r="{pr:.1f}" fill="#101216"/>'
                f'<circle cx="{ex-1.15:.1f}" cy="{eye_y-1.05:.1f}" r="0.85" fill="#FFFFFF" opacity="0.92"/>'
                f'<circle cx="{ex+1.05:.1f}" cy="{eye_y+0.95:.1f}" r="0.38" fill="#FFFFFF" opacity="0.52"/>'
                + (
                    f'<rect x="{ex-6:.1f}" y="{eye_y-eye_ry-1:.1f}" width="12" height="{lid_drop+1.8:.1f}" fill="{pal["mid"]}" opacity="0.96"/>'
                    if lid_drop > 0
                    else ""
                )
                + f'</g>'
                f'<path d="M {ex-4.9:.1f} {eye_y+lid_drop*0.35:.1f} Q {ex:.1f} {eye_y-eye_ry+lid_drop:.1f} {ex+4.9:.1f} {eye_y+lid_drop*0.35:.1f}" fill="none" stroke="#3A2B24" stroke-width="1.3" stroke-linecap="round"/>'
                f'<path d="M {ex-4.0:.1f} {eye_y+eye_ry*0.75:.1f} Q {ex:.1f} {eye_y+eye_ry*1.05:.1f} {ex+4.0:.1f} {eye_y+eye_ry*0.75:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.55" opacity="0.26"/>'
                f'<path d="M {ex-4.2:.1f} {eye_y-eye_ry-1.2:.1f} Q {ex:.1f} {eye_y-eye_ry-2.6:.1f} {ex+4.2:.1f} {eye_y-eye_ry-1.2:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.6" opacity="0.42"/>'
            )

        eyes_svg = (
            _one_eye(cx - eye_dx, pr_l, "eyeClipL", has_ptosis=ptosis_right)
            + _one_eye(cx + eye_dx, pr_r, "eyeClipR", has_ptosis=ptosis_left)
        )

    brow_y = eye_y - 6.6
    if in_pain or resp_distress:
        brow_svg = (
            f'<path d="M {cx-eye_dx-4.8:.1f} {brow_y+1.1:.1f} Q {cx-eye_dx:.1f} {brow_y-1.6:.1f} {cx-eye_dx+4.2:.1f} {brow_y+1.8:.1f}" fill="none" stroke="{hair_sh}" stroke-width="1.6" stroke-linecap="round"/>'
            f'<path d="M {cx+eye_dx-4.2:.1f} {brow_y+1.8:.1f} Q {cx+eye_dx:.1f} {brow_y-1.6:.1f} {cx+eye_dx+4.8:.1f} {brow_y+1.1:.1f}" fill="none" stroke="{hair_sh}" stroke-width="1.6" stroke-linecap="round"/>'
        )
    else:
        brow_svg = (
            f'<path d="M {cx-eye_dx-4.8:.1f} {brow_y+0.4:.1f} Q {cx-eye_dx:.1f} {brow_y-1.6:.1f} {cx-eye_dx+4.5:.1f} {brow_y:.1f}" fill="none" stroke="{hair_sh}" stroke-width="1.5" stroke-linecap="round"/>'
            f'<path d="M {cx+eye_dx-4.5:.1f} {brow_y:.1f} Q {cx+eye_dx:.1f} {brow_y-1.6:.1f} {cx+eye_dx+4.8:.1f} {brow_y+0.4:.1f}" fill="none" stroke="{hair_sh}" stroke-width="1.5" stroke-linecap="round"/>'
        )

    mouth_y = head_cy + 13.5 * head_ratio
    if facial_droop:
        if facial_droop_right:
            mouth_svg = (
                f'<path d="M {cx-7.0:.1f} {mouth_y+4.4:.1f} Q {cx:.1f} {mouth_y+1.0:.1f} {cx+7.0:.1f} {mouth_y-0.5:.1f}" fill="none" stroke="{pal["lip"]}" stroke-width="2.1" stroke-linecap="round"/>'
                f'<path d="M {cx+11.5:.1f} {head_cy+6.5:.1f} Q {cx+10.5:.1f} {mouth_y+1.0:.1f} {cx+8.2:.1f} {mouth_y+2.8:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.7" opacity="0.34"/>'
            )
        else:
            mouth_svg = (
                f'<path d="M {cx-7.0:.1f} {mouth_y-0.5:.1f} Q {cx:.1f} {mouth_y+1.0:.1f} {cx+7.0:.1f} {mouth_y+4.4:.1f}" fill="none" stroke="{pal["lip"]}" stroke-width="2.1" stroke-linecap="round"/>'
                f'<path d="M {cx-11.5:.1f} {head_cy+6.5:.1f} Q {cx-10.5:.1f} {mouth_y+1.0:.1f} {cx-8.2:.1f} {mouth_y+2.8:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.7" opacity="0.34"/>'
            )
    elif resp_distress:
        mouth_svg = (
            f'<path d="M {cx-6.2:.1f} {mouth_y+0.5:.1f} Q {cx-2.4:.1f} {mouth_y-1.5:.1f} {cx:.1f} {mouth_y-0.8:.1f} Q {cx+2.4:.1f} {mouth_y-1.5:.1f} {cx+6.2:.1f} {mouth_y+0.5:.1f} '
            f'Q {cx:.1f} {mouth_y+4.2:.1f} {cx-6.2:.1f} {mouth_y+0.5:.1f} Z" fill="{pal["lip"]}" opacity="0.88"/>'
            f'<ellipse cx="{cx:.1f}" cy="{mouth_y+1.1:.1f}" rx="3.4" ry="1.6" fill="#5D3035" opacity="0.82"/>'
        )
    elif in_pain:
        mouth_svg = (
            f'<path d="M {cx-6.8:.1f} {mouth_y+1.8:.1f} Q {cx:.1f} {mouth_y-1.4:.1f} {cx+6.8:.1f} {mouth_y+1.8:.1f}" fill="none" stroke="{pal["lip"]}" stroke-width="2.0" stroke-linecap="round"/>'
            f'<path d="M {cx-4.2:.1f} {mouth_y+2.5:.1f} Q {cx:.1f} {mouth_y+1.3:.1f} {cx+4.2:.1f} {mouth_y+2.5:.1f}" fill="none" stroke="{pal["lip_hi"]}" stroke-width="0.9" opacity="0.75"/>'
        )
    elif has_angioedema:
        mouth_svg = (
            f'<path d="M {cx-7.4:.1f} {mouth_y:.1f} Q {cx-2.6:.1f} {mouth_y-2.6:.1f} {cx:.1f} {mouth_y-1.4:.1f} Q {cx+2.6:.1f} {mouth_y-2.6:.1f} {cx+7.4:.1f} {mouth_y:.1f} '
            f'Q {cx:.1f} {mouth_y+4.6:.1f} {cx-7.4:.1f} {mouth_y:.1f} Z" fill="{pal["lip"]}" opacity="0.92"/>'
            f'<path d="M {cx-4.6:.1f} {mouth_y+1.8:.1f} Q {cx:.1f} {mouth_y+3.0:.1f} {cx+4.6:.1f} {mouth_y+1.8:.1f}" fill="none" stroke="{pal["lip_hi"]}" stroke-width="1.15" stroke-linecap="round" opacity="0.84"/>'
        )
    else:
        mouth_svg = (
            f'<path d="M {cx-6.5:.1f} {mouth_y:.1f} Q {cx-2.2:.1f} {mouth_y-1.5:.1f} {cx:.1f} {mouth_y-0.7:.1f} Q {cx+2.2:.1f} {mouth_y-1.5:.1f} {cx+6.5:.1f} {mouth_y:.1f} '
            f'Q {cx:.1f} {mouth_y+2.7:.1f} {cx-6.5:.1f} {mouth_y:.1f} Z" fill="{pal["lip"]}" opacity="0.90"/>'
            f'<path d="M {cx-4.0:.1f} {mouth_y+1.2:.1f} Q {cx:.1f} {mouth_y+2.1:.1f} {cx+4.0:.1f} {mouth_y+1.2:.1f}" fill="none" stroke="{pal["lip_hi"]}" stroke-width="0.95" stroke-linecap="round" opacity="0.82"/>'
        )

    age_lines = ""
    if is_elderly:
        age_lines = (
            f'<path d="M {cx-10:.1f} {head_cy-14.0:.1f} Q {cx:.1f} {head_cy-15.4:.1f} {cx+10:.1f} {head_cy-14.0:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.7" opacity="0.28"/>'
            f'<path d="M {cx-10.5:.1f} {head_cy+8.2:.1f} Q {cx-9.5:.1f} {mouth_y+0.5:.1f} {cx-8.0:.1f} {mouth_y+2.4:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.7" opacity="0.26"/>'
            f'<path d="M {cx+10.5:.1f} {head_cy+8.2:.1f} Q {cx+9.5:.1f} {mouth_y+0.5:.1f} {cx+8.0:.1f} {mouth_y+2.4:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="0.7" opacity="0.26"/>'
        )

    # Voluminous Multi-Layered Hair (deterministic per-case style variety, crisp Light-mode silver contrast, zero bald-cap!)
    hair_stroke = (
        f' stroke="{hair_sh if is_dark else "#6E7A8A"}" stroke-width="{"0.55" if is_dark else "0.75"}" stroke-opacity="{"0.58" if is_dark else "0.72"}"'
        if is_elderly
        else ""
    )
    h_var = (case_seed >> 11) % 3
    if is_child and is_female:
        crown_y = skull_top_y - 8.5
        if h_var == 1:
            # Pediatric girl variant B: cute twin low pigtails with subtle soft hair ties
            hair_back = (
                f'<path d="M {cx-rx_h-4.0:.1f} {head_cy-8:.1f} '
                f'C {cx-rx_h-7.5:.1f} {head_cy+6:.1f}, {cx-rx_h-4.5:.1f} {chin_y:.1f}, {cx-rx_h+1.5:.1f} {chin_y+3.5:.1f} '
                f'Q {cx:.1f} {chin_y+6.0:.1f} {cx+rx_h-1.5:.1f} {chin_y+3.5:.1f} '
                f'C {cx+rx_h+4.5:.1f} {chin_y:.1f}, {cx+rx_h+7.5:.1f} {head_cy+6:.1f}, {cx+rx_h+4.0:.1f} {head_cy-8:.1f} Z" fill="url(#hairBackGrad)"/>'
                f'<path d="M {cx-rx_h-4.5:.1f} {head_cy+6:.1f} C {cx-rx_h-12.0:.1f} {head_cy+14:.1f}, {cx-rx_h-12.5:.1f} {chin_y+10:.1f}, {cx-rx_h-5.5:.1f} {chin_y+13.0:.1f} '
                f'C {cx-rx_h-3.0:.1f} {chin_y+7:.1f}, {cx-rx_h-3.0:.1f} {head_cy+10:.1f}, {cx-rx_h-4.5:.1f} {head_cy+6:.1f} Z" fill="url(#hairBackGrad)"/>'
                f'<path d="M {cx+rx_h+4.5:.1f} {head_cy+6:.1f} C {cx+rx_h+12.0:.1f} {head_cy+14:.1f}, {cx+rx_h+12.5:.1f} {chin_y+10:.1f}, {cx+rx_h+5.5:.1f} {chin_y+13.0:.1f} '
                f'C {cx+rx_h+3.0:.1f} {chin_y+7:.1f}, {cx+rx_h+3.0:.1f} {head_cy+10:.1f}, {cx+rx_h+4.5:.1f} {head_cy+6:.1f} Z" fill="url(#hairBackGrad)"/>'
                f'<circle cx="{cx-rx_h-4.6:.1f}" cy="{head_cy+6.8:.1f}" r="2.2" fill="{gown_hi}"/>'
                f'<circle cx="{cx+rx_h+4.6:.1f}" cy="{head_cy+6.8:.1f}" r="2.2" fill="{gown_hi}"/>'
            )
        else:
            # Soft rounded chin-length bob (tapers naturally inward instead of boxy helmet silhouette)
            hair_back = (
                f'<path d="M {cx-rx_h-4.0:.1f} {head_cy-9:.1f} '
                f'C {cx-rx_h-7.2:.1f} {head_cy+7:.1f}, {cx-rx_h-4.8:.1f} {chin_y+2:.1f}, {cx-rx_h+3.5:.1f} {chin_y+7.5:.1f} '
                f'Q {cx:.1f} {chin_y+10.0:.1f} {cx+rx_h-3.5:.1f} {chin_y+7.5:.1f} '
                f'C {cx+rx_h+4.8:.1f} {chin_y+2:.1f}, {cx+rx_h+7.2:.1f} {head_cy+7:.1f}, {cx+rx_h+4.0:.1f} {head_cy-9:.1f} Z" fill="url(#hairBackGrad)"/>'
            )
        hair_front = (
            f'<path d="M {cx-rx_h-1.8:.1f} {chin_y+0.5:.1f} '
            f'C {cx-rx_h-6.4:.1f} {head_cy+5:.1f}, {cx-rx_h-6.0:.1f} {head_cy-11:.1f}, {cx-15.5:.1f} {crown_y:.1f} '
            f'Q {cx:.1f} {crown_y-3.4:.1f} {cx+15.5:.1f} {crown_y:.1f} '
            f'C {cx+rx_h+6.0:.1f} {head_cy-11:.1f}, {cx+rx_h+6.4:.1f} {head_cy+5:.1f}, {cx+rx_h+1.8:.1f} {chin_y+0.5:.1f} '
            f'C {cx+rx_h+1.6:.1f} {head_cy+9:.1f}, {cx+rx_h+0.8:.1f} {head_cy-8:.1f}, {cx+13:.1f} {head_cy-15.5:.1f} '
            f'Q {cx:.1f} {head_cy-14.2:.1f} {cx-13:.1f} {head_cy-15.5:.1f} '
            f'C {cx-rx_h-0.8:.1f} {head_cy-8:.1f}, {cx-rx_h-1.6:.1f} {head_cy+9:.1f}, {cx-rx_h-1.8:.1f} {chin_y+0.5:.1f} Z" fill="url(#hairGrad)"/>'
            f'<path d="M {cx-12:.1f} {crown_y+5.5:.1f} Q {cx:.1f} {crown_y+1.8:.1f} {cx+12:.1f} {crown_y+5.5:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.38" stroke-linecap="round"/>'
        )
    elif is_child:
        # Pediatric boy: tousled crop (A) or soft curly textured top (B)
        crown_y = skull_top_y - (9.4 if h_var == 1 else 8.8)
        hair_back = (
            f'<path d="M {cx-rx_h-2.5:.1f} {head_cy-10:.1f} '
            f'C {cx-rx_h-4.5:.1f} {head_cy-2:.1f}, {cx-rx_h-2.5:.1f} {head_cy+5:.1f}, {cx-rx_h+1.5:.1f} {head_cy+6:.1f} '
            f'L {cx+rx_h-1.5:.1f} {head_cy+6:.1f} '
            f'C {cx+rx_h+2.5:.1f} {head_cy+5:.1f}, {cx+rx_h+4.5:.1f} {head_cy-2:.1f}, {cx+rx_h+2.5:.1f} {head_cy-10:.1f} Z" fill="url(#hairBackGrad)"/>'
        )
        if h_var == 1:
            hair_front = (
                f'<path d="M {cx-rx_h-0.6:.1f} {head_cy+2.4:.1f} '
                f'C {cx-rx_h-6.0:.1f} {head_cy-10:.1f}, {cx-19:.1f} {crown_y+2.0:.1f}, {cx-8:.1f} {crown_y-1.6:.1f} '
                f'Q {cx:.1f} {crown_y-4.0:.1f} {cx+8:.1f} {crown_y-1.6:.1f} '
                f'C {cx+19:.1f} {crown_y+2.0:.1f}, {cx+rx_h+6.0:.1f} {head_cy-10:.1f}, {cx+rx_h+0.6:.1f} {head_cy+2.4:.1f} '
                f'C {cx+rx_h-1.6:.1f} {head_cy-9:.1f}, {cx+14:.1f} {head_cy-15.5:.1f}, {cx+5:.1f} {head_cy-13.5:.1f} '
                f'Q {cx:.1f} {head_cy-16.5:.1f} {cx-5:.1f} {head_cy-13.5:.1f} '
                f'C {cx-14:.1f} {head_cy-15.5:.1f}, {cx-rx_h+1.6:.1f} {head_cy-9:.1f}, {cx-rx_h-0.6:.1f} {head_cy+2.4:.1f} Z" fill="url(#hairGrad)"/>'
                f'<path d="M {cx-11:.1f} {crown_y+4.2:.1f} Q {cx:.1f} {crown_y+1.2:.1f} {cx+11:.1f} {crown_y+4.2:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.4" opacity="0.36" stroke-linecap="round"/>'
            )
        else:
            hair_front = (
                f'<path d="M {cx-rx_h-0.4:.1f} {head_cy+2.2:.1f} '
                f'C {cx-rx_h-4.8:.1f} {head_cy-11:.1f}, {cx-17:.1f} {crown_y+1.5:.1f}, {cx-5:.1f} {crown_y-1.2:.1f} '
                f'C {cx+5:.1f} {crown_y-2.2:.1f}, {cx+17:.1f} {crown_y+1.0:.1f}, {cx+rx_h+4.6:.1f} {head_cy-11:.1f} '
                f'L {cx+rx_h+0.4:.1f} {head_cy+2.2:.1f} '
                f'C {cx+rx_h-2.0:.1f} {head_cy-9:.1f}, {cx+14:.1f} {head_cy-16.5:.1f}, {cx+7:.1f} {head_cy-14.2:.1f} '
                f'Q {cx+1:.1f} {head_cy-17.2:.1f} {cx-4:.1f} {head_cy-14.0:.1f} '
                f'Q {cx-11:.1f} {head_cy-17.0:.1f} {cx-rx_h+2.2:.1f} {head_cy-9:.1f} Z" fill="url(#hairGrad)"/>'
                f'<path d="M {cx-10:.1f} {crown_y+5.0:.1f} Q {cx+1:.1f} {crown_y+2.0:.1f} {cx+11:.1f} {crown_y+5.5:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.38" stroke-linecap="round"/>'
            )
    elif is_female and is_elderly:
        # Elderly female: soft rounded silver bob (A) or classic swept silver updo/chignon (B)
        crown_y = skull_top_y - (8.8 if h_var == 1 else 7.4)
        part_x = cx - 5.5
        if h_var == 1:
            hair_back = (
                f'<ellipse cx="{cx:.1f}" cy="{crown_y+5.2:.1f}" rx="16.5" ry="8.2" fill="url(#hairBackGrad)"{hair_stroke}/>'
                f'<path d="M {cx-rx_h-3.0:.1f} {head_cy-8:.1f} C {cx-rx_h-5.0:.1f} {head_cy+3:.1f}, {cx-rx_h-2.5:.1f} {head_cy+10:.1f}, {cx-rx_h+2.5:.1f} {head_cy+11:.1f} '
                f'L {cx+rx_h-2.5:.1f} {head_cy+11:.1f} C {cx+rx_h+2.5:.1f} {head_cy+10:.1f}, {cx+rx_h+5.0:.1f} {head_cy+3:.1f}, {cx+rx_h+3.0:.1f} {head_cy-8:.1f} Z" '
                f'fill="url(#hairBackGrad)"{hair_stroke}/>'
            )
            hair_front = (
                f'<path d="M {cx-rx_h-1.8:.1f} {head_cy+6.5:.1f} '
                f'C {cx-rx_h-6.2:.1f} {head_cy-5:.1f}, {cx-rx_h-5.2:.1f} {head_cy-14:.1f}, {cx-14.0:.1f} {crown_y+1.8:.1f} '
                f'C {cx-8.0:.1f} {crown_y-1.8:.1f}, {cx+8.0:.1f} {crown_y-1.8:.1f}, {cx+14.0:.1f} {crown_y+1.8:.1f} '
                f'C {cx+rx_h+5.2:.1f} {head_cy-14:.1f}, {cx+rx_h+6.2:.1f} {head_cy-5:.1f}, {cx+rx_h+1.8:.1f} {head_cy+6.5:.1f} '
                f'C {cx+rx_h+0.4:.1f} {head_cy-7:.1f}, {cx+10.5:.1f} {head_cy-16.5:.1f}, {part_x:.1f} {head_cy-18.8:.1f} '
                f'C {cx-12.5:.1f} {head_cy-15.2:.1f}, {cx-rx_h-0.4:.1f} {head_cy-7:.1f}, {cx-rx_h-1.8:.1f} {head_cy+6.5:.1f} Z" '
                f'fill="url(#hairGrad)"{hair_stroke}/>'
                f'<path d="M {cx-11:.1f} {crown_y+5.2:.1f} Q {cx:.1f} {crown_y+1.8:.1f} {cx+11:.1f} {crown_y+5.2:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.54" stroke-linecap="round"/>'
            )
        else:
            hair_back = (
                f'<path d="M {cx-rx_h-3.8:.1f} {head_cy-8:.1f} '
                f'C {cx-rx_h-7.2:.1f} {head_cy+6:.1f}, {cx-rx_h-5.0:.1f} {chin_y+1:.1f}, {cx-rx_h+3.0:.1f} {chin_y+4.5:.1f} '
                f'Q {cx:.1f} {chin_y+7.2:.1f} {cx+rx_h-3.0:.1f} {chin_y+4.5:.1f} '
                f'C {cx+rx_h+5.0:.1f} {chin_y+1:.1f}, {cx+rx_h+7.2:.1f} {head_cy+6:.1f}, {cx+rx_h+3.8:.1f} {head_cy-8:.1f} Z" '
                f'fill="url(#hairBackGrad)"{hair_stroke}/>'
            )
            hair_front = (
                f'<path d="M {cx-rx_h-2.2:.1f} {chin_y-4.5:.1f} '
                f'C {cx-rx_h-7.0:.1f} {head_cy+5:.1f}, {cx-rx_h-6.4:.1f} {head_cy-11:.1f}, {cx-15.5:.1f} {crown_y+1.2:.1f} '
                f'C {cx-11.0:.1f} {crown_y-1.6:.1f}, {part_x-2.0:.1f} {crown_y-2.0:.1f}, {part_x:.1f} {crown_y-2.0:.1f} '
                f'C {cx+6.5:.1f} {crown_y-2.4:.1f}, {cx+14.5:.1f} {crown_y-0.4:.1f}, {cx+rx_h+5.8:.1f} {head_cy-11:.1f} '
                f'C {cx+rx_h+7.0:.1f} {head_cy+5:.1f}, {cx+rx_h+6.4:.1f} {head_cy+14:.1f}, {cx+rx_h+2.2:.1f} {chin_y-4.5:.1f} '
                f'C {cx+rx_h+1.4:.1f} {head_cy+7:.1f}, {cx+rx_h+0.4:.1f} {head_cy-7:.1f}, {cx+10.0:.1f} {head_cy-16.2:.1f} '
                f'Q {part_x:.1f} {head_cy-18.6:.1f} {cx-12.5:.1f} {head_cy-15.0:.1f} '
                f'C {cx-rx_h-0.4:.1f} {head_cy-7:.1f}, {cx-rx_h-1.4:.1f} {head_cy+7:.1f}, {cx-rx_h-2.2:.1f} {chin_y-4.5:.1f} Z" '
                f'fill="url(#hairGrad)"{hair_stroke}/>'
                f'<path d="M {part_x+1:.1f} {crown_y+3.8:.1f} Q {cx+4:.1f} {crown_y+1.6:.1f} {cx+13:.1f} {crown_y+5.8:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.52" stroke-linecap="round"/>'
            )
    elif is_female:
        # Adult female: 3 distinct seamless styles (0=long layered, 1=collarbone lob, 2=sleek low bun with framing tendrils)
        crown_y = skull_top_y - 8.8
        part_x = cx - 5.5
        if h_var == 2:
            # Sleek low clinical bun/chignon + soft cheek-framing temple strands
            hair_back = (
                f'<ellipse cx="{cx:.1f}" cy="{chin_y-1.0:.1f}" rx="17.5" ry="12.5" fill="url(#hairBackGrad)"/>'
                f'<path d="M {cx-rx_h-3.0:.1f} {head_cy-9:.1f} C {cx-rx_h-5.0:.1f} {head_cy+4:.1f}, {cx-rx_h-2.0:.1f} {chin_y-4:.1f}, {cx-rx_h+4.0:.1f} {chin_y+1:.1f} '
                f'L {cx+rx_h-4.0:.1f} {chin_y+1:.1f} C {cx+rx_h+2.0:.1f} {chin_y-4:.1f}, {cx+rx_h+5.0:.1f} {head_cy+4:.1f}, {cx+rx_h+3.0:.1f} {head_cy-9:.1f} Z" fill="url(#hairBackGrad)"/>'
            )
            hair_front = (
                f'<path d="M {cx-rx_h-0.4:.1f} {chin_y-1.5:.1f} '
                f'C {cx-rx_h-5.8:.1f} {head_cy+6:.1f}, {cx-rx_h-6.0:.1f} {head_cy-11:.1f}, {cx-16:.1f} {crown_y+1.0:.1f} '
                f'C {cx-10:.1f} {crown_y-1.4:.1f}, {part_x-2:.1f} {crown_y-1.4:.1f}, {part_x:.1f} {crown_y-1.4:.1f} '
                f'C {cx+8:.1f} {crown_y-2.2:.1f}, {cx+17:.1f} {crown_y+0.8:.1f}, {cx+rx_h+5.8:.1f} {head_cy-11:.1f} '
                f'C {cx+rx_h+6.0:.1f} {head_cy+6:.1f}, {cx+rx_h+5.8:.1f} {head_cy+12:.1f}, {cx+rx_h+0.4:.1f} {chin_y-1.5:.1f} '
                f'C {cx+rx_h+1.4:.1f} {head_cy+6:.1f}, {cx+rx_h+0.2:.1f} {head_cy-8:.1f}, {cx+11.5:.1f} {head_cy-16.8:.1f} '
                f'Q {part_x:.1f} {head_cy-19.0:.1f} {cx-12.5:.1f} {head_cy-16.0:.1f} '
                f'C {cx-rx_h-0.2:.1f} {head_cy-8:.1f}, {cx-rx_h-1.4:.1f} {head_cy+6:.1f}, {cx-rx_h-0.4:.1f} {chin_y-1.5:.1f} Z" fill="url(#hairGrad)"/>'
                f'<path d="M {part_x+1:.1f} {crown_y+3.2:.1f} Q {cx+7:.1f} {crown_y+1.4:.1f} {cx+15:.1f} {crown_y+6.8:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.4" opacity="0.38" stroke-linecap="round"/>'
            )
        else:
            # 0 = Long layered over shoulders; 1 = Chin/collarbone curved lob
            lock_drop = 15.0 if h_var == 0 else 4.5
            back_drop = 17.5 if h_var == 0 else 7.5
            hair_back = (
                f'<path d="M {cx-rx_h-3.8:.1f} {head_cy-10:.1f} '
                f'C {cx-rx_h-8.5:.1f} {head_cy+12:.1f}, {cx-rx_h-7.8:.1f} {sh_y+back_drop-11:.1f}, {cx-rx_h-1.0:.1f} {sh_y+back_drop:.1f} '
                f'Q {cx:.1f} {sh_y+back_drop+4.0:.1f} {cx+rx_h+1.0:.1f} {sh_y+back_drop:.1f} '
                f'C {cx+rx_h+7.8:.1f} {sh_y+back_drop-11:.1f}, {cx+rx_h+8.5:.1f} {head_cy+12:.1f}, {cx+rx_h+3.8:.1f} {head_cy-10:.1f} Z" '
                f'fill="url(#hairBackGrad)"/>'
            )
            hair_front = (
                # Soft blurred shadow cast by long locks onto collarbones/shoulders
                f'<path d="M {cx-rx_h-0.8:.1f} {sh_y+lock_drop+1.5:.1f} C {cx-rx_h-6.8:.1f} {sh_y+lock_drop-11:.1f}, {cx-rx_h-7.0:.1f} {head_cy+12:.1f}, {cx-rx_h-2.0:.1f} {head_cy+6:.1f} Z" fill="#0B1120" opacity="0.22" filter="url(#aoSoft)"/>'
                f'<path d="M {cx+rx_h+0.8:.1f} {sh_y+lock_drop+1.5:.1f} C {cx+rx_h+6.8:.1f} {sh_y+lock_drop-11:.1f}, {cx+rx_h+7.0:.1f} {head_cy+12:.1f}, {cx+rx_h+2.0:.1f} {head_cy+6:.1f} Z" fill="#0B1120" opacity="0.22" filter="url(#aoSoft)"/>'
                f'<path d="M {cx-rx_h-1.8:.1f} {sh_y+lock_drop:.1f} '
                f'C {cx-rx_h-8.0:.1f} {sh_y+lock_drop-13:.1f}, {cx-rx_h-8.6:.1f} {head_cy+10:.1f}, {cx-rx_h-6.2:.1f} {head_cy-11:.1f} '
                f'C {cx-18:.1f} {crown_y+0.8:.1f}, {part_x-4:.1f} {crown_y-1.0:.1f}, {part_x:.1f} {crown_y-1.2:.1f} '
                f'C {cx+9:.1f} {crown_y-2.4:.1f}, {cx+19:.1f} {crown_y+0.6:.1f}, {cx+rx_h+6.2:.1f} {head_cy-11:.1f} '
                f'C {cx+rx_h+8.6:.1f} {head_cy+10:.1f}, {cx+rx_h+8.0:.1f} {sh_y+lock_drop-13:.1f}, {cx+rx_h+1.8:.1f} {sh_y+lock_drop:.1f} '
                f'C {cx+rx_h+2.2:.1f} {sh_y+lock_drop-14:.1f}, {cx+rx_h+2.0:.1f} {chin_y-4.0:.1f}, {cx+rx_h+0.8:.1f} {head_cy+4.0:.1f} '
                f'C {cx+rx_h+0.0:.1f} {head_cy-8.5:.1f}, {cx+11.5:.1f} {head_cy-17.0:.1f}, {part_x:.1f} {head_cy-19.2:.1f} '
                f'C {cx-12.5:.1f} {head_cy-16.2:.1f}, {cx-rx_h+0.0:.1f} {head_cy-8.5:.1f}, {cx-rx_h-0.8:.1f} {head_cy+4.0:.1f} '
                f'C {cx-rx_h-2.0:.1f} {chin_y-4.0:.1f}, {cx-rx_h-2.2:.1f} {sh_y+lock_drop-14:.1f}, {cx-rx_h-1.8:.1f} {sh_y+lock_drop:.1f} Z" '
                f'fill="url(#hairGrad)"/>'
                f'<path d="M {part_x+1:.1f} {crown_y+3.2:.1f} Q {cx+7:.1f} {crown_y+1.4:.1f} {cx+16:.1f} {crown_y+7.2:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.45" opacity="0.38" stroke-linecap="round"/>'
                f'<path d="M {cx-rx_h-4.6:.1f} {head_cy+6:.1f} Q {cx-rx_h-5.0:.1f} {chin_y+4:.1f} {cx-rx_h-2.2:.1f} {sh_y+lock_drop-4:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.05" opacity="0.24" stroke-linecap="round"/>'
                f'<path d="M {cx+rx_h+4.6:.1f} {head_cy+6:.1f} Q {cx+rx_h+5.0:.1f} {chin_y+4:.1f} {cx+rx_h+2.2:.1f} {sh_y+lock_drop-4:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.05" opacity="0.24" stroke-linecap="round"/>'
            )
    elif is_elderly:
        # Elderly male: distinguished combed silver side-part (A) or soft swept-back crown (B)
        crown_y = skull_top_y - (8.2 if h_var == 1 else 7.8)
        part_x = cx - (2.0 if h_var == 1 else 8.5)
        hair_back = (
            f'<path d="M {cx-rx_h-2.6:.1f} {head_cy-10:.1f} '
            f'C {cx-rx_h-4.4:.1f} {head_cy-1:.1f}, {cx-rx_h-2.2:.1f} {head_cy+4:.1f}, {cx-rx_h+1.5:.1f} {head_cy+5:.1f} '
            f'L {cx+rx_h-1.5:.1f} {head_cy+5:.1f} '
            f'C {cx+rx_h+2.2:.1f} {head_cy+4:.1f}, {cx+rx_h+4.4:.1f} {head_cy-1:.1f}, {cx+rx_h+2.6:.1f} {head_cy-10:.1f} Z" fill="url(#hairBackGrad)" opacity="0.88"/>'
        )
        hair_front = (
            f'<path d="M {cx-rx_h-0.3:.1f} {head_cy+3.4:.1f} '
            f'C {cx-rx_h-4.8:.1f} {head_cy-9.5:.1f}, {cx-18:.1f} {crown_y+1.5:.1f}, {part_x:.1f} {crown_y+0.8:.1f} '
            f'C {cx+3:.1f} {crown_y-3.0:.1f}, {cx+18.5:.1f} {crown_y-0.5:.1f}, {cx+rx_h+4.6:.1f} {head_cy-9.5:.1f} '
            f'C {cx+rx_h+3.2:.1f} {head_cy-3.5:.1f}, {cx+rx_h+1.6:.1f} {head_cy+0.5:.1f}, {cx+rx_h+0.3:.1f} {head_cy+3.4:.1f} '
            f'C {cx+rx_h-1.8:.1f} {head_cy-8.5:.1f}, {cx+14:.1f} {head_cy-17.2:.1f}, {cx+5:.1f} {head_cy-18.8:.1f} '
            f'Q {cx-3:.1f} {head_cy-17.2:.1f} {part_x:.1f} {head_cy-18.5:.1f} '
            f'C {cx-15:.1f} {head_cy-16.5:.1f}, {cx-rx_h+1.8:.1f} {head_cy-8.5:.1f}, {cx-rx_h-0.3:.1f} {head_cy+3.4:.1f} Z" '
            f'fill="url(#hairGrad)"{hair_stroke}/>'
            f'<path d="M {part_x+1.5:.1f} {crown_y+4.2:.1f} Q {cx+4:.1f} {crown_y+1.2:.1f} {cx+14.5:.1f} {crown_y+5.2:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.56" stroke-linecap="round"/>'
        )
    else:
        # Young & Middle-aged Male: 3 distinct cuts (0=side-parted crop, 1=fuller wavy executive top, 2=neat textured short curls)
        crown_lift = (9.6 if h_var == 1 else (9.0 if h_var == 2 else 8.8)) + (0.0 if is_midage else 1.0)
        crown_y = skull_top_y - crown_lift
        if is_bed_scene and body_scale >= 0.95:
            crown_y = max(29.0, crown_y)
        part_x = cx - (6.0 if h_var == 1 else 8.5)
        hair_back = (
            f'<path d="M {cx-rx_h-3.2:.1f} {head_cy-11:.1f} '
            f'C {cx-rx_h-5.0:.1f} {head_cy-2:.1f}, {cx-rx_h-2.5:.1f} {head_cy+4:.1f}, {cx-rx_h+1.5:.1f} {head_cy+5.5:.1f} '
            f'L {cx+rx_h-1.5:.1f} {head_cy+5.5:.1f} '
            f'C {cx+rx_h+2.5:.1f} {head_cy+4:.1f}, {cx+rx_h+5.0:.1f} {head_cy-2:.1f}, {cx+rx_h+3.2:.1f} {head_cy-11:.1f} Z" fill="url(#hairBackGrad)"/>'
        )
        temple_y = head_cy - (17.2 if is_midage else 15.8)
        silver_temples = (
            f'<path d="M {cx-rx_h-2.0:.1f} {head_cy-6:.1f} Q {cx-rx_h-1.0:.1f} {head_cy-1.5:.1f} {cx-rx_h-0.3:.1f} {head_cy+1.5:.1f}" fill="none" stroke="#9BA4B0" stroke-width="1.2" opacity="0.44" stroke-linecap="round"/>'
            f'<path d="M {cx+rx_h+2.0:.1f} {head_cy-6:.1f} Q {cx+rx_h+1.0:.1f} {head_cy-1.5:.1f} {cx+rx_h+0.3:.1f} {head_cy+1.5:.1f}" fill="none" stroke="#9BA4B0" stroke-width="1.2" opacity="0.44" stroke-linecap="round"/>'
            if is_midage
            else ""
        )
        if h_var == 2 or phototype == "deep_brown":
            # Neat short textured/coily rounded crop
            hair_front = (
                f'<path d="M {cx-rx_h-0.3:.1f} {head_cy+3.4:.1f} '
                f'C {cx-rx_h-5.6:.1f} {head_cy-9.0:.1f}, {cx-19.5:.1f} {crown_y+2.2:.1f}, {cx-9.5:.1f} {crown_y-0.8:.1f} '
                f'Q {cx:.1f} {crown_y-3.2:.1f} {cx+9.5:.1f} {crown_y-0.8:.1f} '
                f'C {cx+19.5:.1f} {crown_y+2.2:.1f}, {cx+rx_h+5.6:.1f} {head_cy-9.0:.1f}, {cx+rx_h+0.3:.1f} {head_cy+3.4:.1f} '
                f'C {cx+rx_h-1.5:.1f} {head_cy-8.5:.1f}, {cx+15.0:.1f} {temple_y-0.5:.1f}, {cx+6.5:.1f} {temple_y+0.8:.1f} '
                f'Q {cx:.1f} {temple_y-0.8:.1f} {cx-6.5:.1f} {temple_y+0.8:.1f} '
                f'C {cx-15.0:.1f} {temple_y-0.5:.1f}, {cx-rx_h+1.5:.1f} {head_cy-8.5:.1f}, {cx-rx_h-0.3:.1f} {head_cy+3.4:.1f} Z" fill="url(#hairGrad)"/>'
                f'<path d="M {cx-11:.1f} {crown_y+4.2:.1f} Q {cx:.1f} {crown_y+1.4:.1f} {cx+11:.1f} {crown_y+4.2:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.35" opacity="0.34" stroke-linecap="round"/>'
                + silver_temples
            )
        else:
            hair_front = (
                f'<path d="M {cx-rx_h-0.3:.1f} {head_cy+3.6:.1f} '
                f'C {cx-rx_h-5.0:.1f} {head_cy-9.0:.1f}, {cx-18.5:.1f} {crown_y+1.8:.1f}, {part_x:.1f} {crown_y+1.4:.1f} '
                f'C {cx+1.5:.1f} {crown_y-3.4:.1f}, {cx+18.5:.1f} {crown_y-1.0:.1f}, {cx+rx_h+5.0:.1f} {head_cy-9.0:.1f} '
                f'C {cx+rx_h+3.8:.1f} {head_cy-3.0:.1f}, {cx+rx_h+1.6:.1f} {head_cy+1.0:.1f}, {cx+rx_h+0.3:.1f} {head_cy+3.6:.1f} '
                f'C {cx+rx_h-1.8:.1f} {head_cy-9.0:.1f}, {cx+14.5:.1f} {temple_y-1.2:.1f}, {cx+6.0:.1f} {temple_y+1.6:.1f} '
                f'Q {cx-2.0:.1f} {temple_y+3.2:.1f} {part_x+1.0:.1f} {temple_y-0.8:.1f} '
                f'C {cx-15.0:.1f} {temple_y+1.0:.1f}, {cx-rx_h+1.8:.1f} {head_cy-9.0:.1f}, {cx-rx_h-0.3:.1f} {head_cy+3.6:.1f} Z" fill="url(#hairGrad)"/>'
                f'<path d="M {part_x+1.5:.1f} {crown_y+4.6:.1f} Q {cx+4.5:.1f} {crown_y+0.8:.1f} {cx+15.5:.1f} {crown_y+5.4:.1f}" fill="none" stroke="{hair_hi}" stroke-width="1.45" opacity="0.40" stroke-linecap="round"/>'
                f'<path d="M {part_x+2.5:.1f} {crown_y+8.4:.1f} Q {cx+5.5:.1f} {crown_y+5.2:.1f} {cx+14.0:.1f} {crown_y+9.0:.1f}" fill="none" stroke="{hair_hi}" stroke-width="0.95" opacity="0.26" stroke-linecap="round"/>'
                + silver_temples
            )

    # =========================================================================
    # 3. NECK, CLAVICLES & JVD OVERLAY
    # =========================================================================
    neck_trapezius_svg = (
        f'<path d="M {cx-neck_w:.1f} {neck_top:.1f} L {cx+neck_w:.1f} {neck_top:.1f} '
        f'L {cx+neck_w+1.5:.1f} {sh_y+3:.1f} '
        f'Q {cx+neck_w+12:.1f} {sh_y+6:.1f} {cx+neck_w+18:.1f} {sh_y+16:.1f} '
        f'L {cx:.1f} {sh_y+27:.1f} L {cx-neck_w-18:.1f} {sh_y+16:.1f} '
        f'Q {cx-neck_w-12:.1f} {sh_y+6:.1f} {cx-neck_w-1.5:.1f} {sh_y+3:.1f} Z" fill="url(#skinNeck)"/>'
        # Soft blurred submental chin shadow, delicate SCM V-lines & clavicle contours
        f'<path d="M {cx-neck_w*0.88:.1f} {neck_top+2.5:.1f} Q {cx:.1f} {neck_top+11.5:.1f} {cx+neck_w*0.88:.1f} {neck_top+2.5:.1f} '
        f'Q {cx:.1f} {neck_top+7.0:.1f} {cx-neck_w*0.88:.1f} {neck_top+2.5:.1f} Z" fill="{pal["deep"]}" opacity="0.34" filter="url(#aoMicro)"/>'
        f'<path d="M {cx-neck_w*0.72:.1f} {neck_top+7.0:.1f} Q {cx-neck_w*0.42:.1f} {sh_y-1.5:.1f} {cx-2.4:.1f} {sh_y+5.5:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.7" opacity="0.24" stroke-linecap="round"/>'
        f'<path d="M {cx+neck_w*0.72:.1f} {neck_top+7.0:.1f} Q {cx+neck_w*0.42:.1f} {sh_y-1.5:.1f} {cx+2.4:.1f} {sh_y+5.5:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.7" opacity="0.24" stroke-linecap="round"/>'
        f'<path d="M {cx-4.2:.1f} {sh_y+9.5:.1f} Q {cx-neck_w*0.95:.1f} {sh_y+7.5:.1f} {cx-neck_w-9.5:.1f} {sh_y+8.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.8" opacity="0.38" stroke-linecap="round"/>'
        f'<path d="M {cx+4.2:.1f} {sh_y+9.5:.1f} Q {cx+neck_w*0.95:.1f} {sh_y+7.5:.1f} {cx+neck_w+9.5:.1f} {sh_y+8.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.8" opacity="0.38" stroke-linecap="round"/>'
    )

    neck_overlays: list[str] = []
    if has_jvd:
        neck_overlays.append(
            f'<path d="M {cx-neck_w+2.8:.1f} {neck_top+5:.1f} Q {cx-neck_w+4.4:.1f} {sh_y-3:.1f} {cx-neck_w+2.2:.1f} {sh_y+8:.1f}" '
            f'fill="none" stroke="#535D94" stroke-width="2.1" opacity="0.72" stroke-linecap="round"/>'
        )
    if has_goiter:
        neck_overlays.append(
            f'<ellipse cx="{cx-4.2:.1f}" cy="{sh_y-0.5:.1f}" rx="5.8" ry="4.0" fill="{pal["mid"]}" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.88"/>'
            f'<ellipse cx="{cx+4.2:.1f}" cy="{sh_y-0.5:.1f}" rx="5.8" ry="4.0" fill="{pal["mid"]}" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.88"/>'
            f'<path d="M {cx-8.8:.1f} {sh_y+2.2:.1f} Q {cx:.1f} {sh_y+5.2:.1f} {cx+8.8:.1f} {sh_y+2.2:.1f}" fill="none" stroke="{pal["deep"]}" stroke-width="1.1" opacity="0.42" stroke-linecap="round"/>'
        )
    if has_cervical_collar:
        col_top = chin_y - 1.2
        col_bot = sh_y + 9.2
        col_w = neck_w + 6.5
        neck_overlays.append(
            f'<g data-role="cervical-collar">'
            f'<path d="M {cx-col_w:.1f} {col_top:.1f} Q {cx:.1f} {col_top+3.2:.1f} {cx+col_w:.1f} {col_top:.1f} '
            f'L {cx+col_w+2.4:.1f} {col_bot:.1f} Q {cx:.1f} {col_bot+4.0:.1f} {cx-col_w-2.4:.1f} {col_bot:.1f} Z" '
            f'fill="#CBD5E1" stroke="#475569" stroke-width="1.1"/>'
            f'<path d="M {cx-col_w+1.0:.1f} {col_top+1.5:.1f} Q {cx:.1f} {col_top+4.5:.1f} {cx+col_w-1.0:.1f} {col_top+1.5:.1f}" fill="none" stroke="#64748B" stroke-width="1.6" opacity="0.65"/>'
            f'<ellipse cx="{cx:.1f}" cy="{(col_top+col_bot)*0.5+0.8:.1f}" rx="4.2" ry="2.6" fill="#334155" stroke="#64748B" stroke-width="0.7"/>'
            f'<line x1="{cx-col_w-0.8:.1f}" y1="{(col_top+col_bot)*0.5+1.0:.1f}" x2="{cx-5.5:.1f}" y2="{(col_top+col_bot)*0.5+1.0:.1f}" stroke="#475569" stroke-width="1.5"/>'
            f'<line x1="{cx+5.5:.1f}" y1="{(col_top+col_bot)*0.5+1.0:.1f}" x2="{cx+col_w+0.8:.1f}" y2="{(col_top+col_bot)*0.5+1.0:.1f}" stroke="#475569" stroke-width="1.5"/>'
            f'</g>'
        )

    # =========================================================================
    # 4. PARAMETRIC 3-JOINT ARMS & EXACT 0px-GAP SLEEVE GEOMETRY
    # =========================================================================
    r_del = arm_w * 0.54
    r_mid = arm_w * 0.48
    r_elb = arm_w * 0.44
    r_wr = arm_w * 0.31

    def _arm_skeleton(side: float) -> dict[str, float]:
        sx = cx + side * (w_sh - r_del * 0.40)
        sy = sh_y + 18.0  # Starts cleanly inside the garment shoulder cap (zero shoulder skin peek!)
        if is_seated:
            ex = cx + side * (w_sh + 3.0)
            ey = waist_y + 14.0
            wx = cx + side * (knee_sep - 0.5)
            wy = hip_y + 23.0
        else:
            ex = cx + side * (w_sh + 4.0)
            ey = waist_y - 2.0
            wx = cx + side * max(w_sh + 5.0, w_hip + r_wr + 9.0, w_waist + r_wr + 6.0)
            wy = hip_y + 22.0
        dx, dy = ex - sx, ey - sy
        L = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / L, dy / L
        # Outward perpendicular unit normal (strictly u · n = 0)
        nx, ny = side * uy, -side * ux
        return {
            "side": side,
            "sx": sx, "sy": sy, "ex": ex, "ey": ey, "wx": wx, "wy": wy,
            "ux": ux, "uy": uy, "nx": nx, "ny": ny, "L": L,
        }

    arm_l_sk = _arm_skeleton(-1.0)
    arm_r_sk = _arm_skeleton(1.0)

    def _build_arm_svg(sk: dict[str, float]) -> tuple[str, str]:
        """Returns `(upper_or_full_arm_svg, seated_forearm_front_svg)` with zero shoulder peek & zero elbow hinge seam."""
        side = sk["side"]
        sx, sy, ex, ey, wx, wy = sk["sx"], sk["sy"], sk["ex"], sk["ey"], sk["wx"], sk["wy"]
        nx, ny = sk["nx"], sk["ny"]
        mx, my = (sx + ex) * 0.5, (sy + ey) * 0.5

        s_out_x, s_out_y = sx + nx * r_del, sy + ny * r_del
        m_out_x, m_out_y = mx + nx * r_mid, my + ny * r_mid
        e_out_x, e_out_y = ex + nx * r_elb, ey + ny * r_elb
        s_in_x, s_in_y = sx - nx * r_del, sy - ny * r_del
        m_in_x, m_in_y = mx - nx * r_mid, my - ny * r_mid
        e_in_x, e_in_y = ex - nx * r_elb, ey - ny * r_elb

        if is_seated:
            # Start continuous visible arm at the exact sleeve cuff (`t_st = t_cuff`) and close along
            # the sleeve hem curve so zero skin overlaps fabric AND zero elbow corner pokes out!
            t_st = 0.50 if outpatient_attire else 0.56
            bx = sx + t_st * (ex - sx)
            by = sy + t_st * (ey - sy)
            r_b = r_del * (1.0 - t_st) + r_elb * t_st
            b_out_x, b_out_y = bx + nx * r_b, by + ny * r_b
            b_in_x, b_in_y = bx - nx * r_b, by - ny * r_b
            mid_hem_x, mid_hem_y = bx + sk["ux"] * 2.2, by + sk["uy"] * 2.2

            # Upper stub stays strictly inside the sleeve (S -> t_cuff) so nothing protrudes at the elbow.
            upper_svg = (
                f'<path d="M {s_out_x:.1f} {s_out_y:.1f} '
                f'L {b_out_x:.1f} {b_out_y:.1f} '
                f'L {b_in_x:.1f} {b_in_y:.1f} '
                f'L {s_in_x:.1f} {s_in_y:.1f} Z" '
                f'fill="url(#skinNeck)"/>'
            )
            fdx, fdy = wx - ex, wy - ey
            fL = max(1.0, math.hypot(fdx, fdy))
            fux, fuy = fdx / fL, fdy / fL
            fnx, fny = side * fuy, -side * fux
            fmx, fmy = (ex + wx) * 0.5, (ey + wy) * 0.5
            r_fm = (r_elb + r_wr) * 0.52

            hand_ang = math.degrees(math.atan2(fuy, fux)) - 90.0
            hand_svg = (
                f'<g transform="translate({wx:.1f},{wy:.1f}) rotate({hand_ang:.1f})">'
                f'<ellipse cx="0" cy="8.5" rx="7.2" ry="5.0" fill="#0B1120" opacity="0.28" filter="url(#aoSoft)"/>'
                f'<path d="M {-side*(r_wr+0.6):.1f} -1.0 '
                f'C {-side*(r_wr+2.4):.1f} 3.2, {-side*(r_wr+2.8):.1f} 7.4, {-side*(r_wr+0.8):.1f} 8.6 '
                f'L {-side*(r_wr-0.6):.1f} 6.4 '
                f'C {-side*(r_wr-1.4):.1f} 12.0, {side*0.6:.1f} 15.2, {side*2.6:.1f} 14.2 '
                f'C {side*5.0:.1f} 12.8, {side*5.2:.1f} 6.2, {side*(r_wr+0.6):.1f} -1.0 Z" '
                f'fill="url(#skinNeck)" stroke="{pal["sh"]}" stroke-width="0.6"/>'
                # Seamless wrist skin bridge covering the forearm/hand stroke seam
                f'<rect x="{-(r_wr+0.1):.1f}" y="-2.2" width="{2*(r_wr+0.1):.1f}" height="3.6" rx="1.0" fill="url(#skinNeck)"/>'
                f'<line x1="{-side*0.4:.1f}" y1="7.8" x2="{-side*0.1:.1f}" y2="12.6" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.48"/>'
                f'<line x1="{side*1.7:.1f}" y1="7.4" x2="{side*2.0:.1f}" y2="12.2" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.48"/>'
                + (
                    f'<ellipse cx="{side*1.2:.1f}" cy="13.0" rx="1.5" ry="1.0" fill="{pal["nail"]}" opacity="0.86"/>'
                    if has_cyanosis
                    else ""
                )
                + "</g>"
            )
            # Single seamless arm contour starting flush with sleeve hem curve around rounded elbow to wrist!
            forearm_svg = (
                f'<path d="M {b_out_x:.1f} {b_out_y:.1f} '
                f'C {e_out_x+side*1.2:.1f} {ey-3.0:.1f}, {ex+fnx*(r_elb+1.6):.1f} {ey+fny*(r_elb+1.6)+4.0:.1f}, {fmx+fnx*r_fm:.1f} {fmy+fny*r_fm:.1f} '
                f'L {wx+fnx*(r_wr+0.4):.1f} {wy+fny*(r_wr+0.4):.1f} '
                f'L {wx-fnx*(r_wr+0.4):.1f} {wy-fny*(r_wr+0.4):.1f} '
                f'L {fmx-fnx*r_fm:.1f} {fmy-fny*r_fm:.1f} '
                f'Q {e_in_x-side*1.0:.1f} {ey-1.0:.1f} {b_in_x:.1f} {b_in_y:.1f} '
                f'Q {mid_hem_x:.1f} {mid_hem_y:.1f} {b_out_x:.1f} {b_out_y:.1f} Z" '
                f'fill="url(#skinNeck)" stroke="{pal["sh"]}" stroke-width="0.55" stroke-linejoin="round"/>'
                + hand_svg
            )
            return upper_svg, forearm_svg

        # Standing / Bed / Stretcher: continuous full arm S -> E -> W + refined anatomical hand
        fdx, fdy = wx - ex, wy - ey
        fL = max(1.0, math.hypot(fdx, fdy))
        fux, fuy = fdx / fL, fdy / fL
        fnx, fny = side * fuy, -side * fux
        hand_svg = (
            f'<path d="M {wx-side*r_wr:.1f} {wy-1.0:.1f} '
            f'C {wx-side*(r_wr+1.8):.1f} {wy+3.5:.1f}, {wx-side*(r_wr+1.9):.1f} {wy+8.8:.1f}, {wx-side*(r_wr+0.1):.1f} {wy+9.6:.1f} '
            f'L {wx-side*(r_wr-1.0):.1f} {wy+6.5:.1f} '
            f'C {wx-side*(r_wr-1.5):.1f} {wy+13.0:.1f}, {wx+side*0.5:.1f} {wy+16.2:.1f}, {wx+side*2.3:.1f} {wy+15.2:.1f} '
            f'C {wx+side*4.6:.1f} {wy+13.8:.1f}, {wx+side*4.8:.1f} {wy+6.5:.1f}, {wx+side*r_wr:.1f} {wy-1.0:.1f} Z" '
            f'fill="url(#skinNeck)" stroke="{pal["sh"]}" stroke-width="0.6"/>'
            f'<line x1="{wx-side*0.4:.1f}" y1="{wy+8.2:.1f}" x2="{wx-side*0.2:.1f}" y2="{wy+13.5:.1f}" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.48"/>'
            f'<line x1="{wx+side*1.5:.1f}" y1="{wy+7.8:.1f}" x2="{wx+side*1.8:.1f}" y2="{wy+13.0:.1f}" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.48"/>'
            + (
                f'<ellipse cx="{wx+side*1.2:.1f}" cy="{wy+13.8:.1f}" rx="1.5" ry="1.0" fill="{pal["nail"]}" opacity="0.88"/>'
                if has_cyanosis
                else ""
            )
        )
        full_arm_svg = (
            f'<path d="M {s_out_x:.1f} {s_out_y:.1f} '
            f'Q {m_out_x:.1f} {m_out_y:.1f} {e_out_x:.1f} {e_out_y:.1f} '
            f'L {wx+fnx*r_wr:.1f} {wy+fny*r_wr:.1f} '
            f'L {wx-fnx*r_wr:.1f} {wy-fny*r_wr:.1f} '
            f'L {e_in_x:.1f} {e_in_y:.1f} '
            f'Q {m_in_x:.1f} {m_in_y:.1f} {s_in_x:.1f} {s_in_y:.1f} Z" '
            f'fill="url(#skinNeck)" stroke="{pal["sh"]}" stroke-width="0.55"/>'
            + hand_svg
        )
        return full_arm_svg, ""

    arm_l_svg, fa_l_svg = _build_arm_svg(arm_l_sk)
    arm_r_svg, fa_r_svg = _build_arm_svg(arm_r_sk)
    arms_upper_svg = arm_l_svg + arm_r_svg
    forearms_front_svg = fa_l_svg + fa_r_svg

    # =========================================================================
    # 5. TWO-PLANE LEGS, KNEES, ANKLES & STRUCTURED SHOES / FEET
    # =========================================================================
    lx_hip, rx_hip = cx - leg_sep, cx + leg_sep
    lx_knee, rx_knee = cx - knee_sep, cx + knee_sep
    lx_ank, rx_ank = cx - ankle_sep, cx + ankle_sep
    l_calf_extra = (4.6 if (has_dvt_calf and not dvt_is_left) else 0.0) + (2.2 if has_edema else 0.0)
    r_calf_extra = (4.6 if (has_dvt_calf and dvt_is_left) else 0.0) + (2.2 if has_edema else 0.0)

    def _render_foot_or_shoe(ax: float, side: float) -> str:
        aw = calf_w * 0.42
        if outpatient_attire:
            sh_shadow = (
                f'<ellipse cx="{ax+side*1.0:.1f}" cy="{foot_y+2.4:.1f}" rx="{aw*1.55:.1f}" ry="3.2" fill="{floor_col}" opacity="0.78" filter="url(#aoSoft)"/>'
                if scene_mode == "standing" or (scene_mode == "chair" and not is_child)
                else ""
            )
            return (
                sh_shadow
                + f'<path d="M {ax-aw:.1f} {ankle_y-1:.1f} L {ax+aw:.1f} {ankle_y-1:.1f} '
                f'C {ax+aw+3.4:.1f} {foot_y-4.8:.1f}, {ax+aw+3.6:.1f} {foot_y+1.0:.1f}, {ax+aw+1.0:.1f} {foot_y+1.7:.1f} '
                f'Q {ax:.1f} {foot_y+2.6:.1f} {ax-aw-1.0:.1f} {foot_y+1.7:.1f} '
                f'C {ax-aw-3.6:.1f} {foot_y+1.0:.1f}, {ax-aw-3.4:.1f} {foot_y-4.8:.1f}, {ax-aw:.1f} {ankle_y-1:.1f} Z" '
                f'fill="url(#shoeGrad)" stroke="{shoe_sh}" stroke-width="0.9"/>'
                # Sculpted tongue/vamp seam, rubber outsole & soft top-lit toe-box highlight
                f'<path d="M {ax-aw*0.62:.1f} {ankle_y+2.2:.1f} Q {ax:.1f} {ankle_y+4.2:.1f} {ax+aw*0.62:.1f} {ankle_y+2.2:.1f}" fill="none" stroke="{shoe_sh}" stroke-width="0.95" opacity="0.58" stroke-linecap="round"/>'
                f'<line x1="{ax-aw*0.42:.1f}" y1="{ankle_y+5.0:.1f}" x2="{ax+aw*0.42:.1f}" y2="{ankle_y+5.0:.1f}" stroke="#CBD5E1" stroke-width="0.7" opacity="0.24" stroke-linecap="round"/>'
                f'<line x1="{ax-aw*0.46:.1f}" y1="{ankle_y+7.2:.1f}" x2="{ax+aw*0.46:.1f}" y2="{ankle_y+7.2:.1f}" stroke="#CBD5E1" stroke-width="0.7" opacity="0.20" stroke-linecap="round"/>'
                f'<path d="M {ax-aw-1.6:.1f} {foot_y+0.5:.1f} Q {ax:.1f} {foot_y+2.5:.1f} {ax+aw+1.6:.1f} {foot_y+0.5:.1f}" '
                f'fill="none" stroke="{shoe_sh}" stroke-width="2.3" stroke-linecap="round"/>'
                f'<path d="M {ax-aw*0.58:.1f} {foot_y-3.8:.1f} Q {ax:.1f} {foot_y-5.4:.1f} {ax+aw*0.58:.1f} {foot_y-3.8:.1f}" '
                f'fill="none" stroke="#FFFFFF" stroke-width="0.9" opacity="0.26" stroke-linecap="round"/>'
            )
        return (
            f'<path d="M {ax-aw:.1f} {ankle_y-1:.1f} L {ax+aw:.1f} {ankle_y-1:.1f} '
            f'C {ax+aw+2.6:.1f} {foot_y-3.5:.1f}, {ax+aw+2.8:.1f} {foot_y+1.0:.1f}, {ax+aw+0.6:.1f} {foot_y+1.5:.1f} '
            f'Q {ax:.1f} {foot_y+2.6:.1f} {ax-aw-0.6:.1f} {foot_y+1.5:.1f} '
            f'C {ax-aw-2.8:.1f} {foot_y+1.0:.1f}, {ax-aw-2.6:.1f} {foot_y-3.5:.1f}, {ax-aw:.1f} {ankle_y-1:.1f} Z" '
            f'fill="{pal["mid"]}" stroke="{pal["sh"]}" stroke-width="0.65"/>'
            # Subtle toe division ticks on bare forefoot
            f'<line x1="{ax-side*1.8:.1f}" y1="{foot_y-0.5:.1f}" x2="{ax-side*1.9:.1f}" y2="{foot_y+1.5:.1f}" stroke="{pal["sh"]}" stroke-width="0.55" opacity="0.52"/>'
            f'<line x1="{ax+side*0.4:.1f}" y1="{foot_y-0.3:.1f}" x2="{ax+side*0.4:.1f}" y2="{foot_y+1.7:.1f}" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.45"/>'
            f'<line x1="{ax+side*2.3:.1f}" y1="{foot_y-0.6:.1f}" x2="{ax+side*2.5:.1f}" y2="{foot_y+1.3:.1f}" stroke="{pal["sh"]}" stroke-width="0.5" opacity="0.42"/>'
        )

    legs_lower_svg = ""
    garment_lower_svg = ""
    seated_thighs_knees_svg = ""

    if is_seated:
        kn_rx = max(9.8, thigh_w * 0.56)
        kn_ry = max(8.8, thigh_w * 0.50)

        def _seated_shin(kx: float, ax: float, c_extra: float, side: float) -> tuple[str, str]:
            cw = (calf_w + c_extra) * 0.64
            aw = calf_w * 0.42
            shin_skin = (
                f'<path d="M {kx-kn_rx*0.76:.1f} {knee_y+2:.1f} '
                f'C {kx-cw:.1f} {knee_y+24:.1f}, {ax-cw*0.76:.1f} {ankle_y-22:.1f}, {ax-aw:.1f} {ankle_y:.1f} '
                f'L {ax+aw:.1f} {ankle_y:.1f} '
                f'C {ax+cw*0.76:.1f} {ankle_y-22:.1f}, {kx+cw:.1f} {knee_y+24:.1f}, {kx+kn_rx*0.76:.1f} {knee_y+2:.1f} Z" '
                f'fill="url(#skinShinDepthGrad)" stroke="{pal["sh"]}" stroke-width="0.55"/>'
                + _render_foot_or_shoe(ax, side)
            )
            trouser_leg = ""
            if outpatient_attire:
                is_short_tr = has_dvt_calf or rash_lower_limbs
                tr_end = (knee_y + kn_ry + 4.0) if is_short_tr else ((ankle_y - 20.0) if has_edema else (ankle_y + 1.0))
                t_cw = cw + 1.8
                t_aw = (kn_rx * 0.88) if is_short_tr else (aw + 2.5)
                dy_t = max(6.0, tr_end - (knee_y + 1.0))
                cp1_y = knee_y + 1.0 + dy_t * 0.35
                cp2_y = knee_y + 1.0 + dy_t * 0.72
                c_mid_w = t_cw if dy_t >= 26.0 else max(t_aw, kn_rx * 0.90)
                shin_decor = ""
                if dy_t >= 26.0:
                    spec_mid_y = knee_y + (tr_end - knee_y) * 0.55
                    shin_decor = (
                        f'<path d="M {kx+side*0.8:.1f} {knee_y+16.0:.1f} Q {ax+side*0.7:.1f} {spec_mid_y:.1f} {ax+side*0.4:.1f} {tr_end-8.0:.1f}" '
                        f'fill="none" stroke="{pants_lit}" stroke-width="2.4" opacity="0.18" stroke-linecap="round"/>'
                        f'<path d="M {kx-side*(t_cw*0.56):.1f} {knee_y+14.0:.1f} L {ax-side*(t_aw*0.54):.1f} {tr_end-5.0:.1f}" '
                        f'fill="none" stroke="{pants_deep}" stroke-width="1.0" opacity="0.16" stroke-linecap="round"/>'
                    )
                trouser_leg = (
                    # Recessed vertical shin shaded with depth gradient (monotonic Bezier control points for both long & rolled trousers)
                    f'<path d="M {kx-kn_rx*0.86:.1f} {knee_y+1:.1f} '
                    f'C {kx-c_mid_w:.1f} {cp1_y:.1f}, {ax-c_mid_w*0.88:.1f} {cp2_y:.1f}, {ax-t_aw:.1f} {tr_end:.1f} '
                    f'Q {ax:.1f} {tr_end+2.2:.1f} {ax+t_aw:.1f} {tr_end:.1f} '
                    f'C {ax+c_mid_w*0.88:.1f} {cp2_y:.1f}, {kx+c_mid_w:.1f} {cp1_y:.1f}, {kx+kn_rx*0.86:.1f} {knee_y+1:.1f} Z" '
                    f'fill="url(#shinDepthGrad)" stroke="{pants_sh}" stroke-width="0.75"/>'
                    + shin_decor
                    + f'<path d="M {ax-t_aw+0.4:.1f} {tr_end-0.4:.1f} Q {ax:.1f} {tr_end+2.0:.1f} {ax+t_aw-0.4:.1f} {tr_end-0.4:.1f}" '
                    f'fill="none" stroke="{pants_deep}" stroke-width="1.35" opacity="0.58" stroke-linecap="round"/>'
                )
            return shin_skin, trouser_leg

        sh_l, tr_l = _seated_shin(lx_knee, lx_ank, l_calf_extra, -1.0)
        sh_r, tr_r = _seated_shin(rx_knee, rx_ank, r_calf_extra, 1.0)
        legs_lower_svg = sh_l + sh_r
        garment_lower_svg = tr_l + tr_r

        # Plane 2 — Volumetric 3D foreshortened seated thighs & tailored bent knees (top-lit depth, ZERO circles!)
        thigh_fill = "url(#thighTopGrad)" if outpatient_attire else "url(#skinThighGrad)"
        thigh_stroke = pants_sh if outpatient_attire else pal["sh"]
        thigh_cyl_hi = pants_lit if outpatient_attire else pal["hi"]
        thigh_fold_dark = pants_deep if outpatient_attire else pal["deep"]
        seated_thighs_knees_svg = (
            # Pelvis/lap bridge + bilateral forward-projecting thighs & sculpted anterior knee roll
            f'<path d="M {cx-w_hip-1.5:.1f} {hip_y-6:.1f} '
            f'L {cx+w_hip+1.5:.1f} {hip_y-6:.1f} '
            f'C {cx+w_hip+3.2:.1f} {hip_y+14:.1f}, {rx_knee+kn_rx+1.6:.1f} {knee_y-13:.1f}, {rx_knee+kn_rx:.1f} {knee_y:.1f} '
            f'C {rx_knee+kn_rx*0.96:.1f} {knee_y+kn_ry*0.94:.1f}, {rx_knee-kn_rx*0.96:.1f} {knee_y+kn_ry*0.94:.1f}, {rx_knee-kn_rx:.1f} {knee_y:.1f} '
            f'C {rx_knee-kn_rx-0.4:.1f} {knee_y-12:.1f}, {cx+4.5:.1f} {hip_y+21:.1f}, {cx:.1f} {hip_y+15:.1f} '
            f'C {cx-4.5:.1f} {hip_y+21:.1f}, {lx_knee+kn_rx+0.4:.1f} {knee_y-12:.1f}, {lx_knee+kn_rx:.1f} {knee_y:.1f} '
            f'C {lx_knee+kn_rx*0.96:.1f} {knee_y+kn_ry*0.94:.1f}, {lx_knee-kn_rx*0.96:.1f} {knee_y+kn_ry*0.94:.1f}, {lx_knee-kn_rx:.1f} {knee_y:.1f} '
            f'C {lx_knee-kn_rx-1.6:.1f} {knee_y-13:.1f}, {cx-w_hip-3.2:.1f} {hip_y+14:.1f}, {cx-w_hip-1.5:.1f} {hip_y-6:.1f} Z" '
            f'fill="{thigh_fill}" stroke="{thigh_stroke}" stroke-width="0.8"/>'
            # Soft cylindrical top-light ribbons along each forward thigh fading cleanly into the knee bend
            f'<path d="M {cx-leg_sep*0.92:.1f} {hip_y+11:.1f} Q {lx_knee-0.8:.1f} {hip_y+28:.1f} {lx_knee:.1f} {knee_y-2.5:.1f}" '
            f'fill="none" stroke="{thigh_cyl_hi}" stroke-width="5.2" opacity="0.24" stroke-linecap="round"/>'
            f'<path d="M {cx+leg_sep*0.92:.1f} {hip_y+11:.1f} Q {rx_knee+0.8:.1f} {hip_y+28:.1f} {rx_knee:.1f} {knee_y-2.5:.1f}" '
            f'fill="none" stroke="{thigh_cyl_hi}" stroke-width="5.2" opacity="0.24" stroke-linecap="round"/>'
            # Natural oblique inguinal / seated lap tension folds (fabric physics when seated)
            f'<path d="M {cx-3.6:.1f} {hip_y+11:.1f} Q {cx:.1f} {hip_y+25:.1f} {cx+3.6:.1f} {hip_y+11:.1f}" fill="{thigh_fold_dark}" opacity="0.34"/>'
            f'<path d="M {cx-w_hip*0.80:.1f} {hip_y+8:.1f} Q {cx-w_hip*0.36:.1f} {hip_y+16:.1f} {cx-4.5:.1f} {hip_y+16:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="1.15" opacity="0.30" stroke-linecap="round"/>'
            f'<path d="M {cx+w_hip*0.80:.1f} {hip_y+8:.1f} Q {cx+w_hip*0.36:.1f} {hip_y+16:.1f} {cx+4.5:.1f} {hip_y+16:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="1.15" opacity="0.30" stroke-linecap="round"/>'
            f'<path d="M {cx-w_hip*0.66:.1f} {hip_y+14:.1f} Q {cx-w_hip*0.26:.1f} {hip_y+20:.1f} {cx-6.0:.1f} {hip_y+21:.1f}" fill="none" stroke="{thigh_cyl_hi}" stroke-width="0.9" opacity="0.20" stroke-linecap="round"/>'
            f'<path d="M {cx+w_hip*0.66:.1f} {hip_y+14:.1f} Q {cx+w_hip*0.26:.1f} {hip_y+20:.1f} {cx+6.0:.1f} {hip_y+21:.1f}" fill="none" stroke="{thigh_cyl_hi}" stroke-width="0.9" opacity="0.20" stroke-linecap="round"/>'
            # Soft blurred ambient occlusion band under knee overhang seamlessly bridging lit thigh into shaded recessed shin!
            f'<path d="M {lx_knee-kn_rx*0.84:.1f} {knee_y+kn_ry*0.72:.1f} Q {lx_knee:.1f} {knee_y+kn_ry*1.12:.1f} {lx_knee+kn_rx*0.84:.1f} {knee_y+kn_ry*0.72:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="4.2" opacity="0.46" stroke-linecap="round" filter="url(#aoSoft)"/>'
            f'<path d="M {rx_knee-kn_rx*0.84:.1f} {knee_y+kn_ry*0.72:.1f} Q {rx_knee:.1f} {knee_y+kn_ry*1.12:.1f} {rx_knee+kn_rx*0.84:.1f} {knee_y+kn_ry*0.72:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="4.2" opacity="0.46" stroke-linecap="round" filter="url(#aoSoft)"/>'
            f'<path d="M {lx_knee-kn_rx*0.78:.1f} {knee_y+kn_ry*0.64:.1f} Q {lx_knee:.1f} {knee_y+kn_ry*1.00:.1f} {lx_knee+kn_rx*0.78:.1f} {knee_y+kn_ry*0.64:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="1.05" opacity="0.24" stroke-linecap="round"/>'
            f'<path d="M {rx_knee-kn_rx*0.78:.1f} {knee_y+kn_ry*0.64:.1f} Q {rx_knee:.1f} {knee_y+kn_ry*1.00:.1f} {rx_knee+kn_rx*0.78:.1f} {knee_y+kn_ry*0.64:.1f}" fill="none" stroke="{thigh_fold_dark}" stroke-width="1.05" opacity="0.24" stroke-linecap="round"/>'
        )
    else:
        def _standing_leg(hx: float, kx: float, ax: float, c_extra: float, side: float) -> str:
            tw = thigh_w * 0.56
            kw = calf_w * 0.55
            cw = (calf_w + c_extra) * 0.62
            aw = calf_w * 0.42
            return (
                f'<path d="M {hx-tw:.1f} {hip_y-4:.1f} '
                f'C {hx-tw*0.95:.1f} {(hip_y+knee_y)/2:.1f}, {kx-kw*1.08:.1f} {knee_y-10:.1f}, {kx-kw:.1f} {knee_y:.1f} '
                f'C {kx-cw:.1f} {knee_y+26:.1f}, {ax-cw*0.75:.1f} {ankle_y-24:.1f}, {ax-aw:.1f} {ankle_y:.1f} '
                f'L {ax+aw:.1f} {ankle_y:.1f} '
                f'C {ax+cw*0.75:.1f} {ankle_y-24:.1f}, {kx+cw:.1f} {knee_y+26:.1f}, {kx+kw:.1f} {knee_y:.1f} '
                f'C {kx+kw*1.08:.1f} {knee_y-10:.1f}, {hx+tw*0.95:.1f} {(hip_y+knee_y)/2:.1f}, {hx+tw:.1f} {hip_y-4:.1f} Z" '
                f'fill="url(#skinNeck)" stroke="{pal["sh"]}" stroke-width="0.55"/>'
                # Subtle anatomical knee brackets (medial/lateral patellar contour — zero circles!) + tibial sheen
                f'<path d="M {kx-kw*0.48:.1f} {knee_y-4.5:.1f} Q {kx-kw*0.64:.1f} {knee_y:.1f} {kx-kw*0.42:.1f} {knee_y+5.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.7" opacity="0.34" stroke-linecap="round"/>'
                f'<path d="M {kx+kw*0.48:.1f} {knee_y-4.5:.1f} Q {kx+kw*0.64:.1f} {knee_y:.1f} {kx+kw*0.42:.1f} {knee_y+5.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.7" opacity="0.34" stroke-linecap="round"/>'
                f'<path d="M {kx+side*0.6:.1f} {knee_y+12:.1f} L {ax+side*0.4:.1f} {ankle_y-14:.1f}" fill="none" stroke="{pal["hi"]}" stroke-width="1.5" opacity="0.28" stroke-linecap="round"/>'
                + _render_foot_or_shoe(ax, side)
            )

        legs_lower_svg = _standing_leg(lx_hip, lx_knee, lx_ank, l_calf_extra, -1.0) + _standing_leg(rx_hip, rx_knee, rx_ank, r_calf_extra, 1.0)

        if outpatient_attire:
            is_short_tr = has_dvt_calf or rash_lower_limbs
            tr_end = (knee_y - 4.0) if is_short_tr else ((ankle_y - 22.0) if has_edema else (ankle_y + 0.5))
            pw_l = thigh_w * 0.62
            pw_b = max(thigh_w * 0.58, calf_w * 0.68) if is_short_tr else (calf_w * 0.58)
            hem_lx = lx_knee if is_short_tr else lx_ank
            hem_rx = rx_knee if is_short_tr else rx_ank
            outer_cp_y = hip_y + (tr_end - hip_y) * 0.42
            garment_lower_svg = (
                f'<path d="M {cx-w_hip-1:.1f} {hip_y-8:.1f} L {cx+w_hip+1:.1f} {hip_y-8:.1f} '
                f'C {cx+w_hip+2:.1f} {hip_y+8:.1f}, {rx_hip+pw_l:.1f} {outer_cp_y:.1f}, {hem_rx+pw_b:.1f} {tr_end:.1f} '
                f'L {hem_rx-pw_b:.1f} {tr_end:.1f} '
                f'L {cx+2.5:.1f} {hip_y+24:.1f} L {cx-2.5:.1f} {hip_y+24:.1f} '
                f'L {hem_lx+pw_b:.1f} {tr_end:.1f} L {hem_lx-pw_b:.1f} {tr_end:.1f} '
                f'C {lx_hip-pw_l:.1f} {outer_cp_y:.1f}, {cx-w_hip-2:.1f} {hip_y+8:.1f}, {cx-w_hip-1:.1f} {hip_y-8:.1f} Z" '
                f'fill="url(#pantsGrad)" stroke="{pants_sh}" stroke-width="0.75"/>'
                f'<path d="M {lx_hip:.1f} {hip_y+18:.1f} L {hem_lx:.1f} {tr_end-6:.1f}" fill="none" stroke="{pants_lit}" stroke-width="2.0" opacity="0.20" stroke-linecap="round"/>'
                f'<path d="M {rx_hip:.1f} {hip_y+18:.1f} L {hem_rx:.1f} {tr_end-6:.1f}" fill="none" stroke="{pants_lit}" stroke-width="2.0" opacity="0.20" stroke-linecap="round"/>'
            )

    # =========================================================================
    # 6. PARAMETRIC GARMENT UPPER WITH EXACT S->E COUPLED SLEEVES (0px GAP!)
    # =========================================================================
    t_cuff = 0.50 if outpatient_attire else 0.56
    ease_out, ease_in = (2.4, 1.8) if outpatient_attire else (3.4, 2.6)

    def _sleeve_pts(sk: dict[str, float]) -> dict[str, float]:
        side = sk["side"]
        sx, sy, ex, ey = sk["sx"], sk["sy"], sk["ex"], sk["ey"]
        ux, uy, nx, ny = sk["ux"], sk["uy"], sk["nx"], sk["ny"]
        pcx = sx + t_cuff * (ex - sx)
        pcy = sy + t_cuff * (ey - sy)
        rc = r_del * (1.0 - t_cuff) + r_elb * t_cuff
        c_out_x, c_out_y = pcx + nx * (rc + ease_out), pcy + ny * (rc + ease_out)
        c_in_x, c_in_y = pcx - nx * (rc + ease_in), pcy - ny * (rc + ease_in)
        cap_x = sx + nx * (r_del + ease_out * 0.85)
        cap_y = sy - 4.5 + ny * (r_del + ease_out * 0.85)
        # Axilla smoothly joins inner sleeve into lateral torso without any crease pinch
        ax_x = cx + side * min(abs(c_in_x - cx) - 1.0, max(w_waist + 2.5, w_sh - r_del * 1.3))
        ax_y = max(c_in_y + 2.0, chest_y + 10.0)
        return {
            "pcx": pcx, "pcy": pcy, "ux": ux, "uy": uy,
            "c_out_x": c_out_x, "c_out_y": c_out_y,
            "c_in_x": c_in_x, "c_in_y": c_in_y,
            "cap_x": cap_x, "cap_y": cap_y,
            "ax_x": ax_x, "ax_y": ax_y,
            "mid_hem_x": pcx + ux * 2.2, "mid_hem_y": pcy + uy * 2.2,
            "sh_x": pcx + ux * 3.8, "sh_y": pcy + uy * 3.8,
        }

    sl_l = _sleeve_pts(arm_l_sk)
    sl_r = _sleeve_pts(arm_r_sk)
    cuff_details_svg = (
        # Subtle sleeve hem stitching + soft cast shadow on bare upper arm directly below cuffs
        f'<path d="M {sl_l["c_out_x"]:.1f} {sl_l["c_out_y"]:.1f} Q {sl_l["mid_hem_x"]:.1f} {sl_l["mid_hem_y"]:.1f} {sl_l["c_in_x"]:.1f} {sl_l["c_in_y"]:.1f}" '
        f'fill="none" stroke="{gown_sh}" stroke-width="1.2" opacity="0.52" stroke-linecap="round"/>'
        f'<path d="M {sl_r["c_out_x"]:.1f} {sl_r["c_out_y"]:.1f} Q {sl_r["mid_hem_x"]:.1f} {sl_r["mid_hem_y"]:.1f} {sl_r["c_in_x"]:.1f} {sl_r["c_in_y"]:.1f}" '
        f'fill="none" stroke="{gown_sh}" stroke-width="1.2" opacity="0.52" stroke-linecap="round"/>'
        f'<path d="M {sl_l["c_out_x"]+sl_l["ux"]*2.0:.1f} {sl_l["c_out_y"]+sl_l["uy"]*2.0:.1f} Q {sl_l["sh_x"]:.1f} {sl_l["sh_y"]:.1f} {sl_l["c_in_x"]+sl_l["ux"]*2.0:.1f} {sl_l["c_in_y"]+sl_l["uy"]*2.0:.1f}" '
        f'fill="none" stroke="{pal["deep"]}" stroke-width="2.0" opacity="0.22" stroke-linecap="round"/>'
        f'<path d="M {sl_r["c_out_x"]+sl_r["ux"]*2.0:.1f} {sl_r["c_out_y"]+sl_r["uy"]*2.0:.1f} Q {sl_r["sh_x"]:.1f} {sl_r["sh_y"]:.1f} {sl_r["c_in_x"]+sl_r["ux"]*2.0:.1f} {sl_r["c_in_y"]+sl_r["uy"]*2.0:.1f}" '
        f'fill="none" stroke="{pal["deep"]}" stroke-width="2.0" opacity="0.22" stroke-linecap="round"/>'
    )

    if outpatient_attire:
        top_hem = hip_y + 7.5
        garment_upper_svg = (
            f'<path d="M {cx-neck_w-4.5:.1f} {sh_y+1.5:.1f} '
            f'Q {cx-w_sh*0.62:.1f} {sh_y+3.5:.1f} {sl_l["cap_x"]:.1f} {sl_l["cap_y"]:.1f} '
            f'L {sl_l["c_out_x"]:.1f} {sl_l["c_out_y"]:.1f} '
            f'Q {sl_l["mid_hem_x"]:.1f} {sl_l["mid_hem_y"]:.1f} {sl_l["c_in_x"]:.1f} {sl_l["c_in_y"]:.1f} '
            f'L {sl_l["ax_x"]:.1f} {sl_l["ax_y"]:.1f} '
            f'C {cx-w_waist-1.5:.1f} {waist_y:.1f}, {cx-w_hip-1.5:.1f} {hip_y-6:.1f}, {cx-w_hip-2.5:.1f} {top_hem:.1f} '
            f'Q {cx:.1f} {top_hem+5.5:.1f} {cx+w_hip+2.5:.1f} {top_hem:.1f} '
            f'C {cx+w_hip+1.5:.1f} {hip_y-6:.1f}, {cx+w_waist+1.5:.1f} {waist_y:.1f}, {sl_r["ax_x"]:.1f} {sl_r["ax_y"]:.1f} '
            f'L {sl_r["c_in_x"]:.1f} {sl_r["c_in_y"]:.1f} '
            f'Q {sl_r["mid_hem_x"]:.1f} {sl_r["mid_hem_y"]:.1f} {sl_r["c_out_x"]:.1f} {sl_r["c_out_y"]:.1f} '
            f'L {sl_r["cap_x"]:.1f} {sl_r["cap_y"]:.1f} '
            f'Q {cx+w_sh*0.62:.1f} {sh_y+3.5:.1f} {cx+neck_w+4.5:.1f} {sh_y+1.5:.1f} '
            f'Q {cx:.1f} {sh_y+15.5:.1f} {cx-neck_w-4.5:.1f} {sh_y+1.5:.1f} Z" '
            f'fill="url(#gownGrad)" stroke="{gown_sh}" stroke-width="0.8"/>'
            f'<path d="M {cx-neck_w-4.5:.1f} {sh_y+1.5:.1f} Q {cx:.1f} {sh_y+15.5:.1f} {cx+neck_w+4.5:.1f} {sh_y+1.5:.1f}" '
            f'fill="none" stroke="{gown_hi}" stroke-width="1.5" stroke-linecap="round"/>'
            # Subtle seated waist fabric compression & cast shadow of shirt hem onto lap
            + (
                f'<path d="M {cx-w_waist*0.62:.1f} {waist_y+18:.1f} Q {cx:.1f} {waist_y+21.5:.1f} {cx+w_waist*0.62:.1f} {waist_y+18:.1f}" fill="none" stroke="{gown_sh}" stroke-width="1.0" opacity="0.16" stroke-linecap="round"/>'
                f'<path d="M {cx-w_hip-1.5:.1f} {top_hem+2.2:.1f} Q {cx:.1f} {top_hem+8.2:.1f} {cx+w_hip+1.5:.1f} {top_hem+2.2:.1f}" fill="none" stroke="#0B1120" stroke-width="4.2" opacity="0.28" stroke-linecap="round" filter="url(#aoSoft)"/>'
                if is_seated
                else ""
            )
            + f'<path d="M {cx-w_hip-1.0:.1f} {top_hem-1.0:.1f} Q {cx:.1f} {top_hem+4.5:.1f} {cx+w_hip+1.0:.1f} {top_hem-1.0:.1f}" '
            f'fill="none" stroke="#0B1120" stroke-width="1.2" opacity="0.16" stroke-linecap="round"/>'
        )
    else:
        # Modest mid-to-lower thigh hospital gown (`gown_hem` >= 64% hip->knee) with subtle pleats & pocket
        hem_hw = w_hip + 5.0
        garment_upper_svg = (
            f'<path d="M {cx-neck_w-4.5:.1f} {sh_y+1.5:.1f} '
            f'Q {cx-w_sh*0.62:.1f} {sh_y+3.5:.1f} {sl_l["cap_x"]:.1f} {sl_l["cap_y"]:.1f} '
            f'L {sl_l["c_out_x"]:.1f} {sl_l["c_out_y"]:.1f} '
            f'Q {sl_l["mid_hem_x"]:.1f} {sl_l["mid_hem_y"]:.1f} {sl_l["c_in_x"]:.1f} {sl_l["c_in_y"]:.1f} '
            f'L {sl_l["ax_x"]:.1f} {sl_l["ax_y"]:.1f} '
            f'C {cx-w_waist-2.0:.1f} {waist_y:.1f}, {cx-w_hip-4.0:.1f} {hip_y+12:.1f}, {cx-hem_hw:.1f} {gown_hem:.1f} '
            f'Q {cx:.1f} {gown_hem+6.5:.1f} {cx+hem_hw:.1f} {gown_hem:.1f} '
            f'C {cx+w_hip+4.0:.1f} {hip_y+12:.1f}, {cx+w_waist+2.0:.1f} {waist_y:.1f}, {sl_r["ax_x"]:.1f} {sl_r["ax_y"]:.1f} '
            f'L {sl_r["c_in_x"]:.1f} {sl_r["c_in_y"]:.1f} '
            f'Q {sl_r["mid_hem_x"]:.1f} {sl_r["mid_hem_y"]:.1f} {sl_r["c_out_x"]:.1f} {sl_r["c_out_y"]:.1f} '
            f'L {sl_r["cap_x"]:.1f} {sl_r["cap_y"]:.1f} '
            f'Q {cx+w_sh*0.62:.1f} {sh_y+3.5:.1f} {cx+neck_w+4.5:.1f} {sh_y+1.5:.1f} '
            f'L {cx:.1f} {sh_y+21.5:.1f} Z" fill="url(#gownGrad)" stroke="{gown_sh}" stroke-width="0.8"/>'
            # Soft gown drape folds & clinical left-chest pocket outline
            f'<path d="M {cx-15:.1f} {chest_y+14:.1f} Q {cx-20:.1f} {hip_y+10:.1f} {cx-24:.1f} {gown_hem+1:.1f}" fill="none" stroke="{gown_sh}" stroke-width="0.95" opacity="0.34"/>'
            f'<path d="M {cx+15:.1f} {chest_y+14:.1f} Q {cx+20:.1f} {hip_y+10:.1f} {cx+24:.1f} {gown_hem+1:.1f}" fill="none" stroke="{gown_sh}" stroke-width="0.95" opacity="0.34"/>'
            f'<rect x="{cx+8.5:.1f}" y="{chest_y+1.5:.1f}" width="13.5" height="15.0" rx="2.0" fill="none" stroke="{gown_hi}" stroke-width="0.75" opacity="0.28"/>'
            f'<path d="M {cx-neck_w-4.5:.1f} {sh_y+1.5:.1f} L {cx:.1f} {sh_y+21.5:.1f} L {cx+neck_w+4.5:.1f} {sh_y+1.5:.1f}" fill="none" stroke="{gown_hi}" stroke-width="1.55" stroke-linejoin="round"/>'
        )
    if has_ascites:
        # Subtle domed abdominal distension contour & lower-belly shading over garment
        garment_upper_svg += (
            f'<ellipse cx="{cx:.1f}" cy="{waist_y+6.0:.1f}" rx="{w_waist*0.72:.1f}" ry="18.0" fill="{gown_hi}" opacity="0.20" filter="url(#aoSoft)"/>'
            f'<path d="M {cx-w_waist*0.78:.1f} {waist_y+12.0:.1f} Q {cx:.1f} {hip_y+2.0:.1f} {cx+w_waist*0.78:.1f} {waist_y+12.0:.1f}" '
            f'fill="none" stroke="{gown_sh}" stroke-width="2.6" opacity="0.42" stroke-linecap="round" filter="url(#aoMicro)"/>'
        )

    # =========================================================================
    # 7. SITE-AWARE FACE & LIMB CLINICAL OVERLAYS (ZERO painGlow, ZERO clown cheek dots!)
    # =========================================================================
    face_overlays: list[str] = []
    sweat_overlays: list[str] = []
    if has_diaphoresis:
        for dx, dy, dr in ((cx - 12.0, head_cy - 11.2, 1.05), (cx + 11.2, head_cy - 12.0, 1.15), (cx + 15.0, head_cy - 4.8, 0.95)):
            sweat_overlays.append(_teardrop_svg(dx, dy, dr))
    if has_periorbital_edema or has_angioedema:
        face_overlays.append(
            f'<path d="M {cx-eye_dx-5.2:.1f} {eye_y+3.8:.1f} Q {cx-eye_dx:.1f} {eye_y+7.2:.1f} {cx-eye_dx+5.2:.1f} {eye_y+3.8:.1f}" '
            f'fill="{pal["blush"]}" fill-opacity="0.34" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.72"/>'
            f'<path d="M {cx+eye_dx-5.2:.1f} {eye_y+3.8:.1f} Q {cx+eye_dx:.1f} {eye_y+7.2:.1f} {cx+eye_dx+5.2:.1f} {eye_y+3.8:.1f}" '
            f'fill="{pal["blush"]}" fill-opacity="0.34" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.72"/>'
        )
    if has_malar_rash:
        face_overlays.append(
            f'<path d="M {cx-14.5:.1f} {head_cy+5:.1f} Q {cx-7.5:.1f} {head_cy+1.2:.1f} {cx:.1f} {head_cy+3.5:.1f} '
            f'Q {cx+7.5:.1f} {head_cy+1.2:.1f} {cx+14.5:.1f} {head_cy+5:.1f} '
            f'Q {cx+10.5:.1f} {head_cy+11:.1f} {cx+5:.1f} {head_cy+8:.1f} '
            f'Q {cx:.1f} {head_cy+6.5:.1f} {cx-5:.1f} {head_cy+8:.1f} '
            f'Q {cx-10.5:.1f} {head_cy+11:.1f} {cx-14.5:.1f} {head_cy+5:.1f} Z" fill="#C9464A" opacity="0.36"/>'
        )

    limb_overlays: list[str] = []
    if has_rash:
        dot_col = "#A42E3E" if is_petechial else "#C85058"
        dot_r = 0.85 if is_petechial else 1.15
        dot_op = "0.72" if is_petechial else "0.46"

        if (rash_face or rash_diffuse) and not face_spared:
            # Fine lateral stippling (ONLY when face/diffuse rash is clinically present and face is not spared!)
            f_pts = [
                (cx - 12.5, head_cy + 5.5), (cx - 10.0, head_cy + 8.5), (cx - 13.8, head_cy + 9.0),
                (cx + 12.2, head_cy + 6.0), (cx + 10.4, head_cy + 9.2), (cx + 13.6, head_cy + 8.2),
            ]
            face_overlays.append(
                f'<g fill="{dot_col}" opacity="{dot_op}">'
                + "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r*0.88:.2f}"/>' for px, py in f_pts)
                + "</g>"
            )

        skin_pts: list[tuple[float, float]] = []
        if rash_trunk:
            if outpatient_attire:
                skin_pts.extend([
                    (cx - 7.8, sh_y + 2.0), (cx - 4.2, sh_y + 4.2), (cx - 1.5, sh_y + 6.4),
                    (cx + 1.8, sh_y + 3.2), (cx + 4.8, sh_y + 5.8), (cx + 7.6, sh_y + 2.4),
                    (cx - 5.6, sh_y + 7.2), (cx + 2.4, sh_y + 8.0),
                ])
            else:
                skin_pts.extend([
                    (cx - 7.2, sh_y + 6.8), (cx - 3.6, sh_y + 9.2), (cx - 0.8, sh_y + 13.2),
                    (cx + 2.8, sh_y + 10.4), (cx + 6.4, sh_y + 7.6), (cx - 4.6, sh_y + 14.4),
                    (cx + 4.2, sh_y + 14.8), (cx + 0.6, sh_y + 16.8),
                ])
        if rash_upper_limbs:
            for sk_a in (arm_l_sk, arm_r_sk):
                fmx = (sk_a["ex"] + sk_a["wx"]) * 0.5
                fmy = (sk_a["ey"] + sk_a["wy"]) * 0.5
                skin_pts.extend([(fmx - 1.8, fmy - 3.5), (fmx + 1.6, fmy + 0.5), (fmx - 0.8, fmy + 4.8)])
        if rash_lower_limbs:
            # Clustered anterior shin & ankle stippling on exposed lower legs
            shin_mid_y = knee_y + (ankle_y - knee_y) * 0.52
            for sx_l, ax_l in ((lx_knee, lx_ank), (rx_knee, rx_ank)):
                mx_l = (sx_l + ax_l) * 0.5
                skin_pts.extend([
                    (mx_l - 2.4, shin_mid_y - 12.0), (mx_l + 1.8, shin_mid_y - 6.0), (mx_l - 1.2, shin_mid_y + 1.5),
                    (mx_l + 2.6, shin_mid_y + 8.5), (ax_l - 1.6, ankle_y - 14.0), (ax_l + 1.5, ankle_y - 9.0),
                ])
        if skin_pts:
            limb_overlays.append(
                f'<g fill="{dot_col}" opacity="{dot_op}">'
                + "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r:.2f}"/>' for px, py in skin_pts)
                + "</g>"
            )

    if has_dvt_calf:
        dvt_x = (rx_ank + 1.0) if dvt_is_left else (lx_ank - 1.0)
        limb_overlays.append(
            f'<ellipse cx="{dvt_x:.1f}" cy="{(knee_y+ankle_y)/2-4:.1f}" rx="10.2" ry="23" fill="url(#dvtGlow)" opacity="0.56"/>'
        )
    if has_edema:
        limb_overlays.append(
            f'<ellipse cx="{lx_ank:.1f}" cy="{ankle_y-4:.1f}" rx="9.2" ry="6.0" fill="{pal["blush"]}" opacity="0.30"/>'
            f'<ellipse cx="{rx_ank:.1f}" cy="{ankle_y-4:.1f}" rx="9.2" ry="6.0" fill="{pal["blush"]}" opacity="0.30"/>'
        )

    # =========================================================================
    # 8. BEDSIDE MONITORING & CONTINUOUS OFF-FRAME O2 / IV / SpO2 DEVICES
    # =========================================================================
    devices: list[str] = []
    if monitored:
        # 3-lead IEC ECG electrodes routed neatly into a molded trunk yoke -> single continuous cable off-frame!
        hub_x = min(cx + w_sh + 16.0, 206.0)
        hub_y = waist_y + 14.0
        lead_pts = (
            (cx - 16.5, sh_y + 22.0, "#D65A5A"),
            (cx + 16.5, sh_y + 22.0, "#D6B24C"),
            (cx + 18.0, waist_y - 4.0, "#46A876"),
        )
        # Single bundled trunk cable exiting continuously beyond canvas edge (off_right_x >= 286)
        devices.append(
            f'<path data-role="wire-exit" d="M {hub_x+3.5:.1f} {hub_y+5.0:.1f} '
            f'C {hub_x+24:.1f} {hub_y+10.0:.1f}, {hub_x+46:.1f} {hub_y+16.0:.1f}, {off_right_x:.1f} {hub_y+14.0:.1f}" '
            f'fill="none" stroke="#475569" stroke-width="2.2" stroke-linecap="round" opacity="0.88"/>'
            f'<path d="M {hub_x+3.5:.1f} {hub_y+5.0:.1f} '
            f'C {hub_x+24:.1f} {hub_y+10.0:.1f}, {hub_x+46:.1f} {hub_y+16.0:.1f}, {off_right_x:.1f} {hub_y+14.0:.1f}" '
            f'fill="none" stroke="#94A3B8" stroke-width="0.55" stroke-linecap="round" opacity="0.65"/>'
        )
        for ex_p, ey_p, col_lead in lead_pts:
            ctrl_x = ex_p + (hub_x - ex_p) * 0.55
            devices.append(
                f'<path d="M {ex_p:.1f} {ey_p:.1f} Q {ctrl_x:.1f} {max(ey_p, hub_y)+6:.1f} {hub_x:.1f} {hub_y+5.0:.1f}" '
                f'fill="none" stroke="{col_lead}" stroke-width="0.95" opacity="0.76" stroke-linecap="round"/>'
                f'<circle cx="{ex_p:.1f}" cy="{ey_p:.1f}" r="3.4" fill="#F2F5F8" stroke="#9AA5B1" stroke-width="0.75"/>'
                f'<circle cx="{ex_p:.1f}" cy="{ey_p:.1f}" r="1.45" fill="{col_lead}"/>'
            )
        # Molded ECG trunk yoke hub
        devices.append(
            f'<rect x="{hub_x-2.0:.1f}" y="{hub_y:.1f}" width="7.2" height="10.0" rx="2.4" fill="#334155" stroke="#64748B" stroke-width="0.75"/>'
        )

        # Angle-coupled cylindrical NIBP cuff cleanly BELOW sleeve hem (t=0.78) + continuous air hose off-frame!
        t_nibp = 0.78
        nb_cx = arm_r_sk["sx"] + t_nibp * (arm_r_sk["ex"] - arm_r_sk["sx"])
        nb_cy = arm_r_sk["sy"] + t_nibp * (arm_r_sk["ey"] - arm_r_sk["sy"])
        nb_ang = math.degrees(math.atan2(arm_r_sk["uy"], arm_r_sk["ux"])) - 90.0
        cuff_w = max(12.5, 2.0 * r_mid + 3.2)
        cuff_h = 18.0
        port_x = nb_cx + cuff_w * 0.45
        port_y = nb_cy + 5.5
        devices.append(
            f'<path data-role="wire-exit" d="M {port_x:.1f} {port_y:.1f} '
            f'C {port_x+20:.1f} {port_y+2:.1f}, {port_x+45:.1f} {port_y-4:.1f}, {off_right_x:.1f} {port_y-2:.1f}" '
            f'fill="none" stroke="#526275" stroke-width="1.75" stroke-linecap="round" opacity="0.86"/>'
            f'<g transform="translate({nb_cx:.1f},{nb_cy:.1f}) rotate({nb_ang:.1f})">'
            f'<rect x="{-cuff_w*0.5:.1f}" y="{-cuff_h*0.5:.1f}" width="{cuff_w:.1f}" height="{cuff_h:.1f}" rx="3.2" fill="url(#cuffGrad)" stroke="#475C72" stroke-width="0.85"/>'
            f'<line x1="{-cuff_w*0.5+2:.1f}" y1="-5.2" x2="{cuff_w*0.5-2:.1f}" y2="-5.2" stroke="#7B93AB" stroke-width="0.6" opacity="0.52"/>'
            f'<line x1="{-cuff_w*0.5+2:.1f}" y1="5.2" x2="{cuff_w*0.5-2:.1f}" y2="5.2" stroke="#1E293B" stroke-width="0.6" opacity="0.45"/>'
            f'<rect x="{cuff_w*0.5-3.2:.1f}" y="2.0" width="2.2" height="5.5" rx="0.8" fill="#1E293B" opacity="0.6"/>'
            f'</g>'
        )

        # Digital SpO2 fingertip pulse oximeter sensor on patient's left hand + cable off-frame
        ox_x = arm_r_sk["wx"] + (3.2 if is_seated else 2.0)
        ox_y = arm_r_sk["wy"] + (10.5 if is_seated else 13.0)
        devices.append(
            f'<g data-role="spo2-sensor">'
            f'<path data-role="wire-exit" d="M {ox_x+2.4:.1f} {ox_y+1.0:.1f} '
            f'C {ox_x+22:.1f} {ox_y+10:.1f}, {ox_x+44:.1f} {ox_y+8:.1f}, {off_right_x:.1f} {ox_y+6:.1f}" '
            f'fill="none" stroke="#64748B" stroke-width="1.05" stroke-linecap="round" opacity="0.82"/>'
            f'<rect x="{ox_x-2.4:.1f}" y="{ox_y-2.2:.1f}" width="5.2" height="5.6" rx="1.6" fill="#334155" stroke="#94A3B8" stroke-width="0.65"/>'
            f'<circle cx="{ox_x+0.2:.1f}" cy="{ox_y+0.6:.1f}" r="1.0" fill="#EF4444" opacity="0.85"/>'
            f'</g>'
        )

    if has_iv_access:
        # Peripheral IV cannula on patient's left forearm (viewer's right) with clear dressing + line off-frame
        iv_x = (arm_r_sk["ex"] + arm_r_sk["wx"]) * 0.52
        iv_y = (arm_r_sk["ey"] + arm_r_sk["wy"]) * 0.52
        devices.append(
            f'<g data-role="iv-line">'
            f'<path data-role="wire-exit" d="M {iv_x+3.5:.1f} {iv_y+1.5:.1f} '
            f'C {iv_x+24:.1f} {iv_y+10:.1f}, {iv_x+48:.1f} {iv_y+4:.1f}, {off_right_x:.1f} {iv_y+2:.1f}" '
            f'fill="none" stroke="#93C5FD" stroke-width="1.35" stroke-linecap="round" opacity="0.84"/>'
            f'<rect x="{iv_x-4.2:.1f}" y="{iv_y-3.4:.1f}" width="8.4" height="6.8" rx="1.8" fill="#E0F2FE" fill-opacity="0.58" stroke="#60A5FA" stroke-width="0.65"/>'
            f'<rect x="{iv_x-1.2:.1f}" y="{iv_y-1.6:.1f}" width="4.6" height="3.2" rx="1.0" fill="#3B82F6" stroke="#1D4ED8" stroke-width="0.55"/>'
            f'</g>'
        )

    # 5-Tier Oxygen Delivery Devices (ALL with continuous supply tubing routing cleanly below ECG/NIBP off canvas edge!)
    o2_route_mid_y = waist_y + 22.0
    o2_route_exit_y = waist_y + 34.0
    if o2_device == "intubated":
        ett_y = mouth_y + 1.0
        devices.append(
            f'<g data-role="intubated-ett">'
            # Corrugated ventilator circuit exiting continuously off-frame below ECG/NIBP
            f'<path data-role="wire-exit" d="M {cx+2.0:.1f} {ett_y+9.5:.1f} '
            f'C {cx+12:.1f} {o2_route_mid_y:.1f}, {cx+56:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#5B8FA8" stroke-width="4.4" stroke-linecap="round" opacity="0.90"/>'
            f'<path d="M {cx+2.0:.1f} {ett_y+9.5:.1f} '
            f'C {cx+12:.1f} {o2_route_mid_y:.1f}, {cx+56:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#D2ECF5" stroke-width="2.5" stroke-dasharray="2.5,3.5" stroke-linecap="round" opacity="0.78"/>'
            # ETT securement holder strap across upper lip / cheeks
            f'<path d="M {cx-rx_h+1.5:.1f} {ett_y-1.5:.1f} Q {cx:.1f} {ett_y-3.5:.1f} {cx+rx_h-1.5:.1f} {ett_y-1.5:.1f}" '
            f'fill="none" stroke="#CBD5E1" stroke-width="2.4" stroke-linecap="round" opacity="0.90"/>'
            f'<path d="M {cx-rx_h+1.5:.1f} {ett_y-1.5:.1f} Q {cx:.1f} {ett_y-3.5:.1f} {cx+rx_h-1.5:.1f} {ett_y-1.5:.1f}" '
            f'fill="none" stroke="#64748B" stroke-width="0.6" stroke-linecap="round" opacity="0.75"/>'
            # Bite block + endotracheal tube + 15mm blue universal connector
            f'<rect x="{cx-4.0:.1f}" y="{ett_y-2.4:.1f}" width="8.0" height="4.8" rx="1.6" fill="#E2E8F0" stroke="#475569" stroke-width="0.8"/>'
            f'<rect x="{cx-2.2:.1f}" y="{ett_y+1.8:.1f}" width="4.4" height="6.8" rx="1.2" fill="#BAE6FD" stroke="#0284C7" stroke-width="0.8"/>'
            f'<rect x="{cx-2.8:.1f}" y="{ett_y+7.2:.1f}" width="5.6" height="4.2" rx="1.2" fill="#2563EB" stroke="#1E40AF" stroke-width="0.65"/>'
            f'</g>'
        )
    elif o2_device == "cpap_niv":
        devices.append(
            f'<g>'
            # 4-point headgear straps
            f'<path d="M {cx-rx_h-1.0:.1f} {head_cy-6:.1f} L {cx-11:.1f} {head_cy+4:.1f} M {cx+rx_h+1.0:.1f} {head_cy-6:.1f} L {cx+11:.1f} {head_cy+4:.1f}" stroke="#475569" stroke-width="1.4" opacity="0.82"/>'
            f'<path d="M {cx-rx_h-1.0:.1f} {head_cy+7:.1f} L {cx-11:.1f} {head_cy+18:.1f} M {cx+rx_h+1.0:.1f} {head_cy+7:.1f} L {cx+11:.1f} {head_cy+18:.1f}" stroke="#475569" stroke-width="1.4" opacity="0.82"/>'
            # Corrugated ventilator circuit sweeping along sternum below LA ECG electrode & NIBP cuff
            f'<path data-role="wire-exit" d="M {cx+2.0:.1f} {head_cy+18:.1f} C {cx+10:.1f} {o2_route_mid_y:.1f}, {cx+54:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#6B9FB5" stroke-width="4.2" stroke-linecap="round" opacity="0.88"/>'
            f'<path d="M {cx+2.0:.1f} {head_cy+18:.1f} C {cx+10:.1f} {o2_route_mid_y:.1f}, {cx+54:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#CDE8F2" stroke-width="2.4" stroke-dasharray="2.5,3.5" stroke-linecap="round" opacity="0.72"/>'
            # Cushioned silicone oronasal NIV mask + front elbow swivel
            f'<path d="M {cx-11.5:.1f} {head_cy+15:.1f} C {cx-13.0:.1f} {head_cy+5:.1f}, {cx-5.5:.1f} {head_cy+0.5:.1f}, {cx:.1f} {head_cy+0.5:.1f} '
            f'C {cx+5.5:.1f} {head_cy+0.5:.1f}, {cx+13.0:.1f} {head_cy+5:.1f}, {cx+11.5:.1f} {head_cy+15:.1f} '
            f'Q {cx:.1f} {head_cy+24.5:.1f} {cx-11.5:.1f} {head_cy+15:.1f} Z" '
            f'fill="#BBE7F2" fill-opacity="0.58" stroke="#3B7A9E" stroke-width="1.6"/>'
            f'<circle cx="{cx:.1f}" cy="{head_cy+14.5:.1f}" r="3.4" fill="#3B7A9E" stroke="#E2F6FF" stroke-width="0.7"/>'
            f'</g>'
        )
    elif o2_device == "reservoir_mask":
        bag_top = head_cy + 23.0
        devices.append(
            f'<g>'
            f'<path d="M {cx-rx_h-1.5:.1f} {head_cy+1:.1f} Q {cx-16:.1f} {head_cy+10:.1f} {cx-11.5:.1f} {head_cy+12:.1f}" fill="none" stroke="#6AC4D1" stroke-width="1.05" opacity="0.82"/>'
            f'<path d="M {cx+rx_h+1.5:.1f} {head_cy+1:.1f} Q {cx+16:.1f} {head_cy+10:.1f} {cx+11.5:.1f} {head_cy+12:.1f}" fill="none" stroke="#6AC4D1" stroke-width="1.05" opacity="0.82"/>'
            # Continuous O2 supply tubing from T-port sweeping cleanly below ECG/NIBP off-frame
            f'<path data-role="wire-exit" d="M {cx+3.5:.1f} {bag_top+1.5:.1f} '
            f'C {cx+10:.1f} {o2_route_mid_y:.1f}, {cx+54:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#7CC4D1" stroke-width="2.1" stroke-linecap="round" opacity="0.88"/>'
            # Clear translucent reservoir bag beneath mask
            f'<path d="M {cx-3.2:.1f} {bag_top:.1f} L {cx+3.2:.1f} {bag_top:.1f} '
            f'C {cx+10.5:.1f} {bag_top+7:.1f}, {cx+10.5:.1f} {bag_top+24:.1f}, {cx+6.2:.1f} {bag_top+28:.1f} '
            f'Q {cx:.1f} {bag_top+31:.1f} {cx-6.2:.1f} {bag_top+28:.1f} '
            f'C {cx-10.5:.1f} {bag_top+24:.1f}, {cx-10.5:.1f} {bag_top+7:.1f}, {cx-3.2:.1f} {bag_top:.1f} Z" '
            f'fill="#D8F2F7" fill-opacity="0.46" stroke="#5EA9B8" stroke-width="1.0"/>'
            f'<path d="M {cx-2.5:.1f} {bag_top+6:.1f} Q {cx-4.0:.1f} {bag_top+16:.1f} {cx-1.8:.1f} {bag_top+24:.1f}" fill="none" stroke="#FFFFFF" stroke-width="0.85" opacity="0.48" stroke-linecap="round"/>'
            # Contoured translucent mask + metal nose clip + one-way valve disc + T-connector
            f'<path d="M {cx-11.5:.1f} {head_cy+14.5:.1f} C {cx-12.5:.1f} {head_cy+5:.1f}, {cx-5:.1f} {head_cy+1:.1f}, {cx:.1f} {head_cy+1:.1f} '
            f'C {cx+5:.1f} {head_cy+1:.1f}, {cx+12.5:.1f} {head_cy+5:.1f}, {cx+11.5:.1f} {head_cy+14.5:.1f} '
            f'Q {cx:.1f} {head_cy+23.5:.1f} {cx-11.5:.1f} {head_cy+14.5:.1f} Z" '
            f'fill="#BBE7F2" fill-opacity="0.54" stroke="#5EA9B8" stroke-width="1.2"/>'
            f'<path d="M {cx-3.4:.1f} {head_cy+2.8:.1f} Q {cx:.1f} {head_cy+1.2:.1f} {cx+3.4:.1f} {head_cy+2.8:.1f}" fill="none" stroke="#CBD5E1" stroke-width="1.25" stroke-linecap="round"/>'
            f'<circle cx="{cx-7.5:.1f}" cy="{head_cy+12.5:.1f}" r="2.2" fill="#E2F6FF" fill-opacity="0.72" stroke="#5EA9B8" stroke-width="0.65"/>'
            f'<rect x="{cx-3.0:.1f}" y="{bag_top-2.0:.1f}" width="6.0" height="4.5" rx="1.2" fill="#5EA9B8"/>'
            f'</g>'
        )
    elif o2_device == "venturi_or_simple_mask":
        port_y = head_cy + 21.0
        venturi_barrel = (
            f'<rect x="{cx-2.6:.1f}" y="{port_y:.1f}" width="5.2" height="8.5" rx="1.5" fill="#2CA39B" stroke="#1E746E" stroke-width="0.7"/>'
            if is_venturi
            else ""
        )
        tube_start_y = port_y + (8.0 if is_venturi else 1.0)
        devices.append(
            f'<g>'
            f'<path d="M {cx-rx_h-1.5:.1f} {head_cy+1:.1f} Q {cx-16:.1f} {head_cy+10:.1f} {cx-11.5:.1f} {head_cy+12:.1f}" fill="none" stroke="#6AC4D1" stroke-width="1.05" opacity="0.82"/>'
            f'<path d="M {cx+rx_h+1.5:.1f} {head_cy+1:.1f} Q {cx+16:.1f} {head_cy+10:.1f} {cx+11.5:.1f} {head_cy+12:.1f}" fill="none" stroke="#6AC4D1" stroke-width="1.05" opacity="0.82"/>'
            # Continuous O2 supply tubing sweeping smoothly below ECG/NIBP off-frame
            f'<path data-role="wire-exit" d="M {cx:.1f} {tube_start_y:.1f} '
            f'C {cx+8:.1f} {o2_route_mid_y:.1f}, {cx+52:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'fill="none" stroke="#7CC4D1" stroke-width="2.1" stroke-linecap="round" opacity="0.88"/>'
            + venturi_barrel
            + f'<path d="M {cx-11.5:.1f} {head_cy+14.5:.1f} C {cx-12.5:.1f} {head_cy+5:.1f}, {cx-5:.1f} {head_cy+1:.1f}, {cx:.1f} {head_cy+1:.1f} '
            f'C {cx+5:.1f} {head_cy+1:.1f}, {cx+12.5:.1f} {head_cy+5:.1f}, {cx+11.5:.1f} {head_cy+14.5:.1f} '
            f'Q {cx:.1f} {head_cy+23.5:.1f} {cx-11.5:.1f} {head_cy+14.5:.1f} Z" '
            f'fill="#BBE7F2" fill-opacity="0.54" stroke="#5EA9B8" stroke-width="1.2"/>'
            f'<path d="M {cx-3.4:.1f} {head_cy+2.8:.1f} Q {cx:.1f} {head_cy+1.2:.1f} {cx+3.4:.1f} {head_cy+2.8:.1f}" fill="none" stroke="#CBD5E1" stroke-width="1.25" stroke-linecap="round"/>'
            f'</g>'
        )
    elif o2_device == "nasal_cannula":
        cinch_y = chin_y + 10.5
        devices.append(
            f'<g fill="none" stroke="#6AC4D1" stroke-linecap="round">'
            # Nasal prongs + bridge + cheek loops over ears + submandibular loops to chin cinch
            f'<line x1="{cx-2.2:.1f}" y1="{head_cy+8.8:.1f}" x2="{cx-2.2:.1f}" y2="{head_cy+6.4:.1f}" stroke-width="1.4"/>'
            f'<line x1="{cx+2.2:.1f}" y1="{head_cy+8.8:.1f}" x2="{cx+2.2:.1f}" y2="{head_cy+6.4:.1f}" stroke-width="1.4"/>'
            f'<path d="M {cx-4.2:.1f} {head_cy+8.9:.1f} L {cx+4.2:.1f} {head_cy+8.9:.1f}" stroke-width="1.6"/>'
            f'<path d="M {cx-4.2:.1f} {head_cy+8.9:.1f} Q {cx-15:.1f} {head_cy+11:.1f} {cx-rx_h-1.2:.1f} {head_cy+1:.1f}" stroke-width="1.2" opacity="0.88"/>'
            f'<path d="M {cx+4.2:.1f} {head_cy+8.9:.1f} Q {cx+15:.1f} {head_cy+11:.1f} {cx+rx_h+1.2:.1f} {head_cy+1:.1f}" stroke-width="1.2" opacity="0.88"/>'
            f'<path d="M {cx-rx_h-0.8:.1f} {head_cy+6:.1f} Q {cx-12:.1f} {chin_y+4:.1f} {cx:.1f} {cinch_y:.1f}" stroke-width="1.15" opacity="0.78"/>'
            f'<path d="M {cx+rx_h+0.8:.1f} {head_cy+6:.1f} Q {cx+12:.1f} {chin_y+4:.1f} {cx:.1f} {cinch_y:.1f}" stroke-width="1.15" opacity="0.78"/>'
            # Continuous single O2 supply tube from chin cinch sweeping smoothly below ECG/NIBP off-frame
            f'<path data-role="wire-exit" d="M {cx:.1f} {cinch_y+2.0:.1f} '
            f'C {cx+8:.1f} {o2_route_mid_y:.1f}, {cx+50:.1f} {o2_route_exit_y-4:.1f}, {off_right_x:.1f} {o2_route_exit_y:.1f}" '
            f'stroke-width="1.85" opacity="0.88"/>'
            f'<rect x="{cx-2.6:.1f}" y="{cinch_y-1.6:.1f}" width="5.2" height="4.2" rx="1.4" fill="#CBEFF5" stroke="#5EA9B8" stroke-width="0.75"/>'
            f'</g>'
        )

    # =========================================================================
    # 9. SCULPTED HEAD, ANATOMICAL EARS & SOFT NOSE
    # =========================================================================
    jaw_w = rx_h * (0.54 if is_female else 0.64)
    ear_rx = 3.6 * head_ratio
    ear_ry = 6.2 * head_ratio
    ears_svg = (
        f'<ellipse cx="{cx-rx_h+0.6:.1f}" cy="{head_cy+1.5:.1f}" rx="{ear_rx:.1f}" ry="{ear_ry:.1f}" fill="{pal["mid"]}" stroke="{pal["sh"]}" stroke-width="0.65"/>'
        f'<path d="M {cx-rx_h+1.2:.1f} {head_cy-1.8:.1f} Q {cx-rx_h-0.8:.1f} {head_cy+1.5:.1f} {cx-rx_h+1.0:.1f} {head_cy+4.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.65" stroke-linecap="round"/>'
        f'<ellipse cx="{cx+rx_h-0.6:.1f}" cy="{head_cy+1.5:.1f}" rx="{ear_rx:.1f}" ry="{ear_ry:.1f}" fill="{pal["mid"]}" stroke="{pal["sh"]}" stroke-width="0.65"/>'
        f'<path d="M {cx+rx_h-1.2:.1f} {head_cy-1.8:.1f} Q {cx+rx_h+0.8:.1f} {head_cy+1.5:.1f} {cx+rx_h-1.0:.1f} {head_cy+4.2:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.65" opacity="0.65" stroke-linecap="round"/>'
    )

    # Optional deterministic facial hair (adult males without O2 mask or facial droop) & thin glasses (adults without O2 or ocular signs)
    facial_hair_svg = ""
    if (not is_female) and age >= 22.0 and o2_device == "none" and not facial_droop and ((case_seed >> 14) % 3 == 0):
        beard_style = (case_seed >> 16) % 2
        if beard_style == 0:
            # Tailored short beard following jawline + neat mustache
            facial_hair_svg = (
                f'<path d="M {cx-rx_h*0.84:.1f} {head_cy+9.5:.1f} '
                f'C {cx-rx_h*0.78:.1f} {chin_y-4.5:.1f}, {cx-jaw_w*0.92:.1f} {chin_y+0.8:.1f}, {cx:.1f} {chin_y+1.4:.1f} '
                f'C {cx+jaw_w*0.92:.1f} {chin_y+0.8:.1f}, {cx+rx_h*0.78:.1f} {chin_y-4.5:.1f}, {cx+rx_h*0.84:.1f} {head_cy+9.5:.1f} '
                f'C {cx+rx_h*0.70:.1f} {head_cy+14.5:.1f}, {cx+10.5:.1f} {mouth_y+5.2:.1f}, {cx:.1f} {mouth_y+4.6:.1f} '
                f'C {cx-10.5:.1f} {mouth_y+5.2:.1f}, {cx-rx_h*0.70:.1f} {head_cy+14.5:.1f}, {cx-rx_h*0.84:.1f} {head_cy+9.5:.1f} Z" '
                f'fill="{hair_mid}" opacity="0.62"/>'
                f'<path d="M {cx-7.8:.1f} {mouth_y-1.2:.1f} Q {cx:.1f} {mouth_y-3.4:.1f} {cx+7.8:.1f} {mouth_y-1.2:.1f} '
                f'Q {cx:.1f} {mouth_y-0.5:.1f} {cx-7.8:.1f} {mouth_y-1.2:.1f} Z" fill="{hair_mid}" opacity="0.70"/>'
            )
        else:
            # Refined mustache & subtle chin goatee
            facial_hair_svg = (
                f'<path d="M {cx-8.2:.1f} {mouth_y-0.9:.1f} Q {cx:.1f} {mouth_y-3.4:.1f} {cx+8.2:.1f} {mouth_y-0.9:.1f} '
                f'Q {cx:.1f} {mouth_y-0.3:.1f} {cx-8.2:.1f} {mouth_y-0.9:.1f} Z" fill="{hair_mid}" opacity="0.72"/>'
                f'<path d="M {cx-5.5:.1f} {mouth_y+4.8:.1f} Q {cx:.1f} {chin_y+1.2:.1f} {cx+5.5:.1f} {mouth_y+4.8:.1f} '
                f'Q {cx:.1f} {mouth_y+6.2:.1f} {cx-5.5:.1f} {mouth_y+4.8:.1f} Z" fill="{hair_mid}" opacity="0.54"/>'
            )

    has_ocular_sign = (
        eyes_closed
        or has_jaundice
        or miosis
        or mydriasis
        or anisocoria
        or exophthalmos
        or ptosis_left
        or ptosis_right
        or has_periorbital_edema
        or has_angioedema
    )
    glasses_svg = ""
    if (
        age >= 28.0
        and o2_device == "none"
        and not has_ocular_sign
        and not (scene_mode == "stretcher" or (is_bed_scene and monitored))
        and ((case_seed >> 18) % 4 == 0)
    ):
        frame_col = "#364152" if (case_seed & 1) else "#5C4738"
        gl_w, gl_h = 11.4, 7.6
        gl_y = eye_y - gl_h * 0.50
        glasses_svg = (
            f'<g>'
            f'<rect x="{cx-eye_dx-gl_w*0.5:.1f}" y="{gl_y:.1f}" width="{gl_w:.1f}" height="{gl_h:.1f}" rx="3.2" fill="#E2F4FF" fill-opacity="0.10" stroke="{frame_col}" stroke-width="1.15"/>'
            f'<rect x="{cx+eye_dx-gl_w*0.5:.1f}" y="{gl_y:.1f}" width="{gl_w:.1f}" height="{gl_h:.1f}" rx="3.2" fill="#E2F4FF" fill-opacity="0.10" stroke="{frame_col}" stroke-width="1.15"/>'
            f'<path d="M {cx-eye_dx+gl_w*0.5:.1f} {eye_y-0.5:.1f} Q {cx:.1f} {eye_y-2.2:.1f} {cx+eye_dx-gl_w*0.5:.1f} {eye_y-0.5:.1f}" fill="none" stroke="{frame_col}" stroke-width="1.1"/>'
            f'<line x1="{cx-eye_dx-gl_w*0.5:.1f}" y1="{eye_y-0.8:.1f}" x2="{cx-rx_h-0.2:.1f}" y2="{eye_y-1.8:.1f}" stroke="{frame_col}" stroke-width="1.05" stroke-linecap="round"/>'
            f'<line x1="{cx+eye_dx+gl_w*0.5:.1f}" y1="{eye_y-0.8:.1f}" x2="{cx+rx_h+0.2:.1f}" y2="{eye_y-1.8:.1f}" stroke="{frame_col}" stroke-width="1.05" stroke-linecap="round"/>'
            f'<line x1="{cx-eye_dx-3.2:.1f}" y1="{gl_y+1.6:.1f}" x2="{cx-eye_dx-0.6:.1f}" y2="{gl_y+4.2:.1f}" stroke="#FFFFFF" stroke-width="0.7" opacity="0.24" stroke-linecap="round"/>'
            f'<line x1="{cx+eye_dx-3.2:.1f}" y1="{gl_y+1.6:.1f}" x2="{cx+eye_dx-0.6:.1f}" y2="{gl_y+4.2:.1f}" stroke="#FFFFFF" stroke-width="0.7" opacity="0.24" stroke-linecap="round"/>'
            f'</g>'
        )

    head_face_svg = (
        f'<path d="M {cx-rx_h:.1f} {head_cy-4:.1f} '
        f'C {cx-rx_h:.1f} {head_cy-ry_h*1.04:.1f}, {cx+rx_h:.1f} {head_cy-ry_h*1.04:.1f}, {cx+rx_h:.1f} {head_cy-4:.1f} '
        f'C {cx+rx_h*0.95:.1f} {head_cy+11:.1f}, {cx+jaw_w:.1f} {chin_y-2:.1f}, {cx:.1f} {chin_y:.1f} '
        f'C {cx-jaw_w:.1f} {chin_y-2:.1f}, {cx-rx_h*0.95:.1f} {head_cy+11:.1f}, {cx-rx_h:.1f} {head_cy-4:.1f} Z" '
        f'fill="url(#skinFace)" stroke="{pal["sh"]}" stroke-width="0.65"/>'
        # Soft blurred cheek blush / febrile flush, subtle nasal bridge shadow & nostrils
        f'<ellipse cx="{cx-11.2:.1f}" cy="{head_cy+6.8:.1f}" rx="5.0" ry="2.6" fill="{pal["blush"]}" opacity="{"0.52" if has_flushed else "0.24"}" filter="url(#aoMicro)"/>'
        f'<ellipse cx="{cx+11.2:.1f}" cy="{head_cy+6.8:.1f}" rx="5.0" ry="2.6" fill="{pal["blush"]}" opacity="{"0.52" if has_flushed else "0.24"}" filter="url(#aoMicro)"/>'
        f'<path d="M {cx+0.8:.1f} {head_cy-0.5:.1f} Q {cx+1.8:.1f} {head_cy+4.5:.1f} {cx+0.8:.1f} {head_cy+7.5:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="0.9" opacity="0.24" stroke-linecap="round"/>'
        f'<path d="M {cx-2.6:.1f} {head_cy+7.8:.1f} Q {cx:.1f} {head_cy+9.3:.1f} {cx+2.6:.1f} {head_cy+7.8:.1f}" fill="none" stroke="{pal["sh"]}" stroke-width="1.05" opacity="0.68" stroke-linecap="round"/>'
        f'<circle cx="{cx-1.9:.1f}" cy="{head_cy+8.2:.1f}" r="0.55" fill="{pal["deep"]}" opacity="0.30"/>'
        f'<circle cx="{cx+1.9:.1f}" cy="{head_cy+8.2:.1f}" r="0.55" fill="{pal["deep"]}" opacity="0.30"/>'
        + facial_hair_svg
        + brow_svg
        + eyes_svg
        + mouth_svg
        + age_lines
        + glasses_svg
    )

    # =========================================================================
    # 10. ASSEMBLE STRICTLY LAYERED SVG WITH DYNAMIC <defs> PRUNING (280 x 436)
    # =========================================================================
    svg_body = (
        f'<rect x="0.75" y="0.75" width="278.5" height="434.5" rx="10" fill="url(#bgGrad)" stroke="{frame_stroke}" stroke-width="1.2"/>'
        f'<g clip-path="url(#stageClip)">'
        + scene_back_svg
        + f'<g{body_transform}>'
        + hair_back
        + legs_lower_svg
        + arms_upper_svg
        + neck_trapezius_svg
        + "".join(neck_overlays)
        + garment_lower_svg
        + seated_thighs_knees_svg
        + garment_upper_svg
        + forearms_front_svg
        + cuff_details_svg
        + "".join(limb_overlays)
        + ears_svg
        + head_face_svg
        + "".join(face_overlays)
        + hair_front
        + "".join(sweat_overlays)
        + "".join(devices)
        + "</g>"
        + sheet_front_svg
        + "</g>"
    )

    all_defs: tuple[tuple[str, str], ...] = (
        ("stageClip", '<clipPath id="stageClip"><rect x="1" y="1" width="278" height="434" rx="10"/></clipPath>'),
        ("eyeClipL", f'<clipPath id="eyeClipL"><ellipse cx="{cx-eye_dx:.1f}" cy="{eye_y:.1f}" rx="4.9" ry="{eye_ry:.1f}"/></clipPath>'),
        ("eyeClipR", f'<clipPath id="eyeClipR"><ellipse cx="{cx+eye_dx:.1f}" cy="{eye_y:.1f}" rx="4.9" ry="{eye_ry:.1f}"/></clipPath>'),
        ("aoMicro", '<filter id="aoMicro" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="1.1"/></filter>'),
        ("aoSoft", '<filter id="aoSoft" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="2.0"/></filter>'),
        ("aoWide", '<filter id="aoWide" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="3.8"/></filter>'),
        ("bgGrad", f'<linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{bg_top}"/><stop offset="100%" stop-color="{bg_bot}"/></linearGradient>'),
        ("mattressGrad", f'<linearGradient id="mattressGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{mattress_hi}"/><stop offset="100%" stop-color="{mattress_lo}"/></linearGradient>'),
        ("pillowGrad", f'<linearGradient id="pillowGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{pillow_hi}"/><stop offset="100%" stop-color="{pillow_sh}"/></linearGradient>'),
        ("sheetGrad", f'<linearGradient id="sheetGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{sheet_hi}"/><stop offset="35%" stop-color="{sheet_mid}"/><stop offset="100%" stop-color="{sheet_sh}"/></linearGradient>'),
        ("chairGrad", f'<linearGradient id="chairGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{chair_hi}"/><stop offset="100%" stop-color="{chair_sh}"/></linearGradient>'),
        ("seatShadowGrad", '<linearGradient id="seatShadowGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#0B1120" stop-opacity="0.34"/><stop offset="100%" stop-color="#0B1120" stop-opacity="0"/></linearGradient>'),
        ("skinFace", f'<radialGradient id="skinFace" cx="42%" cy="32%" r="68%"><stop offset="0%" stop-color="{pal["hi"]}"/><stop offset="68%" stop-color="{pal["mid"]}"/><stop offset="100%" stop-color="{pal["sh"]}"/></radialGradient>'),
        ("skinNeck", f'<linearGradient id="skinNeck" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{pal["sh"]}"/><stop offset="28%" stop-color="{pal["mid"]}"/><stop offset="60%" stop-color="{pal["hi"]}"/><stop offset="100%" stop-color="{pal["sh"]}"/></linearGradient>'),
        ("skinThighGrad", f'<linearGradient id="skinThighGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{pal["sh"]}"/><stop offset="42%" stop-color="{pal["mid"]}"/><stop offset="76%" stop-color="{pal["hi"]}"/><stop offset="100%" stop-color="{pal["sh"]}"/></linearGradient>'),
        ("skinShinDepthGrad", f'<linearGradient id="skinShinDepthGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{pal["deep"]}"/><stop offset="22%" stop-color="{pal["sh"]}"/><stop offset="64%" stop-color="{pal["mid"]}"/><stop offset="100%" stop-color="{pal["sh"]}"/></linearGradient>'),
        ("irisGrad", f'<radialGradient id="irisGrad" cx="44%" cy="38%" r="58%"><stop offset="0%" stop-color="{iris_hi}"/><stop offset="62%" stop-color="{iris_mid}"/><stop offset="100%" stop-color="{iris_rim}"/></radialGradient>'),
        ("hairGrad", f'<linearGradient id="hairGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{hair_hi}"/><stop offset="55%" stop-color="{hair_mid}"/><stop offset="100%" stop-color="{hair_sh}"/></linearGradient>'),
        ("hairBackGrad", f'<linearGradient id="hairBackGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{hair_mid}"/><stop offset="100%" stop-color="{hair_sh}"/></linearGradient>'),
        ("gownGrad", f'<linearGradient id="gownGrad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{gown_sh}"/><stop offset="25%" stop-color="{gown_mid}"/><stop offset="55%" stop-color="{gown_hi}"/><stop offset="100%" stop-color="{gown_sh}"/></linearGradient>'),
        ("pantsGrad", f'<linearGradient id="pantsGrad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="{pants_sh}"/><stop offset="50%" stop-color="{pants_hi}"/><stop offset="100%" stop-color="{pants_sh}"/></linearGradient>'),
        ("thighTopGrad", f'<linearGradient id="thighTopGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{pants_sh}"/><stop offset="38%" stop-color="{pants_hi}"/><stop offset="74%" stop-color="{pants_lit}"/><stop offset="93%" stop-color="{pants_hi}"/><stop offset="100%" stop-color="{pants_sh}"/></linearGradient>'),
        ("shinDepthGrad", f'<linearGradient id="shinDepthGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{pants_deep}"/><stop offset="18%" stop-color="{pants_sh}"/><stop offset="56%" stop-color="{pants_hi}"/><stop offset="100%" stop-color="{pants_sh}"/></linearGradient>'),
        ("shoeGrad", f'<linearGradient id="shoeGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{shoe_hi}"/><stop offset="100%" stop-color="{shoe_sh}"/></linearGradient>'),
        ("cuffGrad", '<linearGradient id="cuffGrad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#22303F"/><stop offset="45%" stop-color="#3E546B"/><stop offset="100%" stop-color="#1E2936"/></linearGradient>'),
        ("dvtGlow", '<radialGradient id="dvtGlow" cx="50%" cy="50%" r="50%"><stop offset="0%" stop-color="#C84646" stop-opacity="0.72"/><stop offset="100%" stop-color="#C84646" stop-opacity="0"/></radialGradient>'),
    )
    active_defs = "".join(markup for def_id, markup in all_defs if f"url(#{def_id})" in svg_body)

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 280 436" width="560" height="872" preserveAspectRatio="xMidYMid meet">'
        f'<defs>{active_defs}</defs>'
        + svg_body
        + "</svg>"
    )
