"""
Deterministic classification, cross-exam splitting, row hygiene, and canonical ordering
for clinical diagnostic reports (`esami_effettuati`).

Shared by `ssm_generator.py` (post-generation normalization before Open-Access media
fetching) and `qbank_window.py` (read-time normalization before `render_patient_svg`
and UI serialization, repairing legacy saved sessions automatically).
"""

from __future__ import annotations

import copy
import re
from typing import Any

from .i18n import normalize_lang, tr

CANONICAL_EXAM_CATEGORIES: tuple[str, ...] = (
    "Laboratorio",
    "Emogasanalisi",
    "ECG",
    "Imaging",
    "Microscopia",
    "Funzionale",
)

CATEGORY_ORDER: dict[str, int] = {
    "Laboratorio": 0,
    "Emogasanalisi": 1,
    "ECG": 2,
    "Imaging": 3,
    "Microscopia": 4,
    "Funzionale": 5,
}

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "none",
        "n/a",
        "na",
        "n/d",
        "nd",
        "null",
        "nessuna",
        "nessuno",
        "aucune",
        "keine",
        "ninguna",
        "-",
        "—",
        "–",
        "nil",
    }
)

_GENERIC_DEPARTMENTS: frozenset[str] = frozenset(
    {
        "",
        "diagnostica",
        "servizio di diagnostica",
        "diagnostics",
        "clinical diagnostics unit",
        "diagnostic unit",
        "pronto soccorso",
        "emergency department",
        "ed",
        "ps",
        "urgencias",
        "urgences",
        "notaufnahme",
    }
)

_EGA_TITLE_RE = re.compile(
    r"\b(?:ega|abg|vbg|cbg|egv|gsv|vbga|cbga|bga)\b|emogas|blood\s+gas|gasometr[ií]a|gaz\s+du\s+sang|blutgas",
    re.IGNORECASE,
)

_VENOUS_OR_CAPILLARY_RE = re.compile(
    r"\b(?:venos\w*|venous|veineu\w*|ven[öo]s\w*|vbg|egv|gsv|vbga|capillar\w*|capilar\w*|kapill[aä]r\w*|cbg|cbga)\b",
    re.IGNORECASE,
)

_ARTERIAL_RE = re.compile(r"\barteri\w*\b", re.IGNORECASE)

_ECG_TITLE_RE = re.compile(
    r"\b(?:ecg|ekg)\b|elettrocardio|[eé]lectrocardio|elektrokardio|holter\s+ecg",
    re.IGNORECASE,
)

_MICROSCOPY_TITLE_RE = re.compile(
    r"\b(?:striscio|blood\s+smear|peripheral\s+smear|biopsi[ae]|biopsy|istologic\w*|histolog\w*"
    r"|citolog\w*|cytolog\w*|sedimento\s+urinario|urine\s+sediment|colorazione\s+di\s+gram"
    r"|gram\s+stain|midollo\s+osseo|bone\s+marrow|anatomia\s+patologica|pathology)\b",
    re.IGNORECASE,
)

_FUNCTIONAL_TITLE_RE = re.compile(
    r"\b(?:spirometr\w*|pulmonary\s+function|pft|dlco|elettromiograf\w*|electromyograph\w*|emg"
    r"|elettroencefalograf\w*|electroencephalograph\w*|eeg|polisonnograf\w*|polysomnograph\w*"
    r"|test\s+da\s+sforzo|ergometr\w*|stress\s+test|manometr\w*|ph[\s\-]?metr\w*"
    r"|audiometr\w*|uroflussometr\w*|tilt\s+test|holter\s+pressorio|abpm)\b",
    re.IGNORECASE,
)

_IMAGING_TITLE_RE = re.compile(
    r"\b(?:rx|cxr|x[\-\s]?ray|radiograf\w*|radiograph\w*|r[öo]ntgen\w*|roentgen\w*"
    r"|tc|tac|ct|ctpa|cta|hrct|tdm|angio[\s\-]?tc|uro[\s\-]?tc|tomograf\w*|tomograph\w*"
    r"|rm|rmn|mri|irm|mrt|mrcp|cprm|risonanza|resonancia"
    r"|ecograf\w*|ecocardio\w*|echocardio\w*|[eé]chograph\w*|doppler|pocus|tte|tee"
    r"|ultrasound|sonograf\w*|sonograph\w*|mammograf\w*|mammograph\w*"
    r"|pet|scintigraf\w*|scintigraph\w*|angiograf\w*|angiograph\w*|coronarograf\w*"
    r"|endoscop\w*|egds|gastroscop\w*|colonscop\w*|colonoscop\w*|broncoscop\w*|bronchoscop\w*"
    r"|ercp|dexa|moc|ortopantomograf\w*)\b",
    re.IGNORECASE,
)

_IMAGING_MEDIA_MODALITIES: frozenset[str] = frozenset({"xray", "ct", "mri", "ultrasound"})
_NON_LAB_MEDIA_MODALITIES: frozenset[str] = frozenset({"xray", "ct", "mri", "ultrasound", "ecg", "clinical_photo"})

_NATIVE_INSTRUMENTAL_RES: dict[str, re.Pattern[str]] = {
    "ECG": re.compile(
        r"\b(?:ritmo|rhythm|fc|hr|frequenza\s+cardiaca|heart\s+rate|pr|pq|qrs|qt[c]?"
        r"|asse|axis|st|onda\s+[ptu]|rr|conduzione|blocco|av|qtc[fb]?|intervallo\s+(?:pr|pq|qrs|qt))\b",
        re.IGNORECASE,
    ),
    "Imaging": re.compile(
        r"\b(?:fe|lvef|ef|frazione\s+di\s+eiezione|ejection\s+fraction|paps|spap|tapse"
        r"|e/e['’]?|e/a|gradiente|gradient|area\s+valvolare|ava|diametr\w*|calibro"
        r"|spessor\w*|thickness|aort\w*|ventricol\w*|atri[oa]|ivc|vci"
        r"|indice\s+di\s+resistenza|psv|edv|t[\-\s]?score|z[\-\s]?score"
        r"|nodul\w*|dimension\w*|volume|versamento|stenos\w*|cardiotoracic\w*|ctr)\b",
        re.IGNORECASE,
    ),
    "Funzionale": re.compile(
        r"\b(?:fev1|vems|fvc|cvf|fev1/fvc|tiffeneau|dlco|tlc|rv|pef|mef\w*|ahi|odi"
        r"|latenza|ampiezza|conduzione|mets|watt|carico)\b",
        re.IGNORECASE,
    ),
    "Microscopia": re.compile(
        r"\b(?:blast\w*|schistocit\w*|gram|ki[\-\s]?67|mitos\w*|grad[eo]|gleason"
        r"|margin\w*|ihc|her2|pd[\-\s]?l1|cellularit\w*|cilindr\w*|casts|infiltrat\w*"
        r"|eritrocit\w*|erythrocyt\w*|globuli\s+rossi|red\s+blood|rbc|emazi\w*|ematuri\w*"
        r"|leucocit\w*|leukocyt\w*|leukozyt\w*|globuli\s+bianchi|white\s+blood|wbc"
        r"|piastrin\w*|platelet\w*|thrombocyt\w*|thrombozyt\w*"
        r"|neutrofil\w*|neutrophil\w*|linfocit\w*|lymphocyt\w*|eosinofil\w*|eosinophil\w*"
        r"|monocit\w*|monocyt\w*|basofil\w*|basophil\w*|reticolocit\w*|reticulocyt\w*"
        r"|proteinuri\w*|glicosuri\w*|chetonuri\w*|nitrit\w*|cristall\w*|crystal\w*"
        r"|batteri\w*|bacteri\w*|cellule\s+epitelial\w*|epithelial\s+cells?"
        r"|morfologi\w*|morpholog\w*|anisocitos\w*|poichilocitos\w*|sferocit\w*|ellissocit\w*"
        r"|dacriocit\w*|target\s+cell\w*|howell[\s\-]?jolly|rouleaux|aggregat\w*)\b",
        re.IGNORECASE,
    ),
}

_LAB_ANALYTE_RE = re.compile(
    r"(?:"
    r"\b(?:hb|hgb|emoglobin\w*|hemoglobin\w*|hct|ematocrito|hematocrit|wbc|gb|leucocit\w*|leukocyt\w*|leukozyt\w*"
    r"|globuli\s+bianchi|white\s+blood|rbc|gr|eritrocit\w*|erythrocyt\w*|globuli\s+rossi|red\s+blood"
    r"|plt|piastrin\w*|platelet\w*|thrombocyt\w*|thrombozyt\w*|mcv|mch|mchc|rdw"
    r"|neutrofil\w*|neutrophil\w*|linfocit\w*|lymphocyt\w*|eosinofil\w*|eosinophil\w*"
    r"|monocit\w*|monocyt\w*|basofil\w*|basophil\w*|reticolocit\w*|reticulocyt\w*"
    r"|pcr|crp|proteina\s+c|c[\-\s]?reactive|ves|esr|procalcitonin\w*|pct|ferritin\w*"
    r"|creatinin\w*|egfr|vfg|azotemi\w*|bun|urea"
    r"|sodio|sodium|potassio|potassium|cloro|chloride|calcio|calcium|magnesio|magnesium"
    r"|fosfor\w*|phosphat\w*|glicemi\w*|glucos\w*|hba1c"
    r"|ast|got|alt|gpt|ggt|gamma[\-\s]?gt|alp|fosfatasi\s+alcalina|alkaline\s+phosphatase"
    r"|bilirubin\w*|albumin\w*|proteine\s+totali|total\s+protein|amilas\w*|amylas\w*|lipas\w*"
    r"|ldh|ck|cpk|acido\s+urico|uric\s+acid|colesterol\w*|cholesterol|ldl|hdl|triglicerid\w*|triglycerid\w*"
    r"|troponin\w*|hs[\-\s]?ctn\w*|bnp|nt[\-\s]?probnp|d[\-\s]?dimer\w*|inr|pt|aptt|ptt|fibrinogen\w*"
    r"|tsh|ft3|ft4|cortisol\w*|acth|pth|vitamin[ae]?\s*(?:d|b12)|folat\w*"
    r"|ana|ena|dsdna|anca|fattore\s+reumatoide|rheumatoid\s+factor|anti[\-\s]?ccp"
    r"|psa|cea|ca[\-\s]?125|afp|hcg|lattat\w*|lactat\w*|laktat\w*"
    r"|emocultur\w*|urinocoltur\w*|proteinuri\w*|ematuri\w*|glicosuri\w*|chetonuri\w*|nitrit\w*"
    r"|emocromo|cbc|blood\s+count)\b"
    r"|(?<![A-Za-z])(?:Na\+|K\+|Cl-|Ca2\+|Ca²\+)(?![A-Za-z])"
    r")",
    re.IGNORECASE,
)

# Clearly non-ABG analytes that do not belong inside an arterial/venous blood gas panel.
# Keeps POC ABG analytes intact (pH, PaCO2, PaO2, HCO3-, BE, Lactate, SaO2, FiO2, P/F,
# Na+, K+, Cl-, Ca2+, Glucose, Hb, Hct, COHb, MetHb, Anion Gap, Osmolality).
_NON_ABG_LAB_RE = re.compile(
    r"\b(?:pcr|crp|proteina\s+c|c[\-\s]?reactive|ves|esr|procalcitonin\w*|pct|ferritin\w*"
    r"|wbc|gb|leucocit\w*|leukocyt\w*|leukozyt\w*|globuli\s+bianchi|white\s+blood"
    r"|plt|piastrin\w*|platelet\w*|thrombocyt\w*|thrombozyt\w*"
    r"|neutrofil\w*|neutrophil\w*|linfocit\w*|lymphocyt\w*|eosinofil\w*|monocit\w*|basofil\w*"
    r"|creatinin\w*|egfr|vfg|azotemi\w*|bun|urea"
    r"|ast|got|alt|gpt|ggt|gamma[\-\s]?gt|alp|fosfatasi\s+alcalina|alkaline\s+phosphatase"
    r"|bilirubin\w*|albumin\w*|amilas\w*|amylas\w*|lipas\w*|ldh|ck|cpk"
    r"|troponin\w*|hs[\-\s]?ctn\w*|bnp|nt[\-\s]?probnp|d[\-\s]?dimer\w*"
    r"|inr|pt|aptt|ptt|fibrinogen\w*|tsh|ft3|ft4|emocromo|cbc|blood\s+count)\b",
    re.IGNORECASE,
)

_COMBINED_LAB_TITLE_SUFFIX_RE = re.compile(
    r"\s*(?:\+|&|,|\be\b|\bed\b|\band\b|\bet\b|\bund\b|\by\b)\s*"
    r"(?:esami\s+(?:ematochimici|di\s+laboratorio|del\s+sangue)|emocromo(?:\s+con\s+formula)?"
    r"|pcr|crp|indici\s+di\s+flogosi|biochimica|blood\s+(?:tests?|work|panel)|labs?|lab\s+(?:panel|tests?|results?)"
    r"|laboratory\s+(?:tests?|panel)|cbc|anal[ií]tica|bilan\s+sanguin|labor(?:werte)?)"
    r"(?:\s*(?:\+|&|,|\be\b|\bed\b|\band\b)\s*(?:pcr|crp|emocromo|cbc|indici\s+di\s+flogosi|biochimica|esami\s+ematochimici))*$",
    re.IGNORECASE,
)

_COMBINED_MULTI_EXAM_TITLE_RE = re.compile(
    r"(?:\b(?:rx|cxr|x[\-\s]?ray|radiograf\w*|radiograph\w*|r[öo]ntgen\w*|tc|tac|ct|rm|rmn|mri|irm|mrt|ecograf\w*|ecocardio\w*|echocardio\w*|ecg|ekg)\b"
    r"[^\n]{0,40}"
    r"(?:\+|&|,|\be\b|\bed\b|\band\b|\bet\b|\bund\b|\by\b)\s*"
    r"(?:esami\s+(?:ematochimici|di\s+laboratorio|del\s+sangue)|emocromo|pcr|crp|indici\s+di\s+flogosi|biochimica|blood\s+(?:tests?|work|panel)|labs?|lab\s+(?:panel|tests?)|cbc|ega|abg|emogas))",
    re.IGNORECASE,
)

_EGA_DG_KEYS: tuple[str, ...] = ("ega_ph", "ega_paco2", "ega_pao2", "ega_hco3", "ega_be", "ega_lattati")

_TRAILING_UNIT_NUM_RE = re.compile(r"^[<>≤≥+\-−]?\s*\d")


def normalize_flag(raw_flag: Any) -> str:
    """Normalize multilingual lab/exam flag strings to canonical `N|H|L|CRIT|POS|NEG`."""
    s = str(raw_flag or "").strip().upper()
    if not s:
        return "N"
    compact = re.sub(r"\s+", " ", s)
    if compact in ("CRIT", "CRITICO", "CRITICAL", "CRÍTICO", "CRITIQUE", "KRITISCH", "‼", "↓‼", "↑‼") or "‼" in compact:
        return "CRIT"
    if compact in ("POS", "POSITIVO", "POSITIVE", "POSITIF", "POSITIV", "+", "+ POSITIVO", "+ POSITIVE", "+ POSITIF", "+ POSITIV"):
        return "POS"
    if compact in ("NEG", "NEGATIVO", "NEGATIVE", "NÉGATIF", "NEGATIF", "NEGATIV"):
        return "NEG"
    if compact in ("H", "ALTO", "HIGH", "ÉLEVÉ", "ELEVE", "HOCH", "↑", "↑ ALTO", "↑ HIGH", "↑ ÉLEVÉ", "↑ HOCH"):
        return "H"
    if compact in ("L", "BASSO", "LOW", "BAJO", "BAS", "NIEDRIG", "↓", "↓ BASSO", "↓ LOW", "↓ BAJO", "↓ BAS", "↓ NIEDRIG"):
        return "L"
    if compact.startswith("CRIT") or compact.startswith("CRÍT") or compact.startswith("KRIT"):
        return "CRIT"
    if compact.startswith("POS"):
        return "POS"
    if compact.startswith("NEG") or compact.startswith("NÉG"):
        return "NEG"
    if compact.startswith(("↑", "HIGH", "ALTO", "ÉLEV", "ELEV", "HOCH")):
        return "H"
    if compact.startswith(("↓", "LOW", "BASSO", "BAJO", "BAS", "NIEDRIG")):
        return "L"
    return "N"


def _strip_placeholder(val: Any) -> str:
    s = str(val or "").strip()
    if s.lower() in _PLACEHOLDER_VALUES:
        return ""
    return s


def clean_lab_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Clean a single `valori_tabella` row: strip placeholders, deduplicate trailing units, normalize flag."""
    if not isinstance(row, dict):
        return None
    param = str(row.get("parametro") or "").strip()
    val_raw = row.get("valore")
    val = "" if val_raw is None else str(val_raw).strip()
    if not param or not val:
        return None
    unit = _strip_placeholder(row.get("unita"))
    ref = _strip_placeholder(row.get("range_rif"))
    # Deduplicate trailing unit appended to numeric valore (e.g. valore="14.2 g/dL", unita="g/dL")
    if unit and _TRAILING_UNIT_NUM_RE.match(val):
        u_pat = re.compile(r"\s+" + re.escape(unit) + r"\s*$", re.IGNORECASE)
        if u_pat.search(val):
            val = u_pat.sub("", val).strip()
    out = dict(row)
    out["parametro"] = param
    out["valore"] = val
    out["unita"] = unit
    out["range_rif"] = ref
    out["flag"] = normalize_flag(row.get("flag"))
    return out


def is_venous_or_capillary_blood_gas(rep: dict[str, Any]) -> bool:
    """Return True if report describes a venous/capillary blood gas rather than arterial."""
    blob = f"{rep.get('titolo_esame') or ''} {rep.get('categoria') or ''}"
    return bool(_VENOUS_OR_CAPILLARY_RE.search(blob) and not _ARTERIAL_RE.search(blob))


def infer_exam_category(rep: dict[str, Any]) -> str:
    """Infer the canonical category for a diagnostic report dictionary."""
    tit = str(rep.get("titolo_esame") or "").strip().lower()
    cat = str(rep.get("categoria") or "").strip().lower()
    tg = str(rep.get("tipo_grafico") or "").strip().lower()
    mm = str(rep.get("media_modality") or "").strip().lower()

    has_explicit_imaging = bool(_IMAGING_TITLE_RE.search(tit))
    has_explicit_ecg = bool(_ECG_TITLE_RE.search(tit))
    has_explicit_micro = bool(_MICROSCOPY_TITLE_RE.search(tit))
    has_explicit_func = bool(_FUNCTIONAL_TITLE_RE.search(tit))
    has_explicit_ega = bool(_EGA_TITLE_RE.search(tit))
    has_explicit_lab = bool(
        re.search(
            r"\b(?:emocromo|cbc|esami\s+ematochimici|biochimica|laboratorio|laboratory|blood\s+test|urin\w*|sierolog\w*|microbiolog\w*)\b",
            tit,
            re.IGNORECASE,
        )
    )

    # Priority 1: Emogasanalisi
    if has_explicit_ega or (
        tg == "ega"
        and not (has_explicit_imaging or has_explicit_ecg or has_explicit_micro or has_explicit_func)
    ):
        return "Emogasanalisi"

    # Priority 2: ECG
    if has_explicit_ecg or (
        tg == "ecg"
        and not (has_explicit_lab or has_explicit_ega or has_explicit_imaging or has_explicit_micro or has_explicit_func)
    ):
        return "ECG"

    # Priority 3: Microscopia
    if has_explicit_micro or mm == "microscopy":
        return "Microscopia"

    # Priority 4: Funzionale
    if has_explicit_func:
        return "Funzionale"

    # Priority 5: Imaging
    if has_explicit_imaging or mm in _IMAGING_MEDIA_MODALITIES:
        # Guard against a plain blood test erroneously given media_modality="xray"
        if not has_explicit_imaging and has_explicit_lab:
            return "Laboratorio"
        return "Imaging"

    # Priority 6: explicit `categoria` field
    if cat:
        if any(k in cat for k in ("emogas", "ega", "abg", "blood gas", "gasometr", "gaz du sang", "blutgas")):
            return "Emogasanalisi"
        if any(k in cat for k in ("ecg", "ekg", "elettrocardio", "electrocardio", "elektrokardio")):
            return "ECG"
        if any(k in cat for k in ("microscop", "istolog", "histolog", "patolog", "patholog", "citolog", "cytolog")):
            return "Microscopia"
        if any(k in cat for k in ("funzional", "functional", "spirom", "fonctionn", "funktion")):
            return "Funzionale"
        if any(k in cat for k in ("imaging", "radiolog", "eco", "tc", "rm", "image", "bildgeb")):
            return "Imaging"
        if any(k in cat for k in ("lab", "ematochim", "biochim", "ematolog", "urin", "microbiolog", "sierolog", "blood")):
            return "Laboratorio"

    if tg == "imaging_card":
        return "Imaging"
    return "Laboratorio"


def is_native_instrumental_row(row: dict[str, Any], category: str) -> bool:
    """Return True if a table row is a native measurement belonging to an instrumental/microscopy exam."""
    pat = _NATIVE_INSTRUMENTAL_RES.get(category)
    if pat is None:
        return False
    name = str(row.get("parametro") or "")
    return bool(pat.search(name))


def is_lab_analyte_row(row: dict[str, Any]) -> bool:
    """Return True if a table row looks like a blood/urine laboratory analyte."""
    name = str(row.get("parametro") or "")
    return bool(_LAB_ANALYTE_RE.search(name))


def is_non_abg_lab_row(row: dict[str, Any]) -> bool:
    """Return True if a table row is clearly a non-ABG lab analyte (never strips POC ABG metrics)."""
    name = str(row.get("parametro") or "")
    return bool(_NON_ABG_LAB_RE.search(name))


def default_department_for_category(cat: str, lang: str = "it") -> str:
    """Return a realistic, localized diagnostic unit name for the given canonical category."""
    l = normalize_lang(lang)
    if cat == "Laboratorio":
        return tr(
            l,
            it="Laboratorio Analisi",
            en="Clinical Laboratory",
            es="Laboratorio Clínico",
            fr="Laboratoire d'Analyses",
            de="Klinisches Labor",
        )
    if cat == "Emogasanalisi":
        return tr(
            l,
            it="Point-of-Care • Emogasanalisi",
            en="Point-of-Care • Blood Gas",
            es="Point-of-Care • Gasometría",
            fr="Biologie Délocalisée • Gaz du Sang",
            de="Point-of-Care • Blutgasanalyse",
        )
    if cat == "ECG":
        return tr(
            l,
            it="Cardiologia • Diagnostica Strumentale",
            en="Cardiology • Diagnostics",
            es="Cardiología • Diagnóstico",
            fr="Cardiologie • Explorations",
            de="Kardiologie • Funktionsdiagnostik",
        )
    if cat == "Imaging":
        return tr(
            l,
            it="Diagnostica per Immagini",
            en="Diagnostic Imaging",
            es="Diagnóstico por Imagen",
            fr="Imagerie Médicale",
            de="Bildgebende Diagnostik",
        )
    if cat == "Microscopia":
        return tr(
            l,
            it="Anatomia Patologica / Microscopia",
            en="Pathology / Microscopy",
            es="Anatomía Patológica / Microscopía",
            fr="Anatomie Pathologique / Microscopie",
            de="Pathologie / Mikroskopie",
        )
    if cat == "Funzionale":
        return tr(
            l,
            it="Diagnostica Funzionale",
            en="Functional Diagnostics",
            es="Diagnóstico Funcional",
            fr="Explorations Fonctionnelles",
            de="Funktionsdiagnostik",
        )
    return tr(
        l,
        it="Diagnostica",
        en="Diagnostics",
        es="Diagnóstico",
        fr="Diagnostic",
        de="Diagnostik",
    )


def default_lab_title(lang: str = "it") -> str:
    l = normalize_lang(lang)
    return tr(
        l,
        it="Esami ematochimici",
        en="Laboratory panel",
        es="Analítica sanguínea",
        fr="Bilan biologique",
        de="Laborbefund",
    )


def _has_any_ega_dg_value(dg: dict[str, Any]) -> bool:
    for k in _EGA_DG_KEYS:
        v = dg.get(k)
        if v is not None and str(v).strip() != "":
            return True
    return False


def _has_any_media(rep: dict[str, Any]) -> bool:
    if isinstance(rep.get("open_access_media"), dict) and rep["open_access_media"]:
        return True
    ml = rep.get("open_access_media_list")
    if isinstance(ml, list) and any(isinstance(x, dict) and x for x in ml):
        return True
    if rep.get("_media_data_uri"):
        return True
    mg = rep.get("_media_gallery")
    if isinstance(mg, list) and any(isinstance(x, dict) and x.get("uri") for x in mg):
        return True
    if rep.get("_ega_svg_uri"):
        return True
    return False


def _has_imaging_signs(rep: dict[str, Any]) -> bool:
    dg = rep.get("dati_grafico")
    if not isinstance(dg, dict):
        return False
    signs = dg.get("imaging_segni_chiave")
    return isinstance(signs, list) and any(str(s or "").strip() for s in signs)


def _report_is_empty(rep: dict[str, Any]) -> bool:
    vtbl = rep.get("valori_tabella")
    has_rows = isinstance(vtbl, list) and len(vtbl) > 0
    has_desc = bool(str(rep.get("referto_descrittivo") or "").strip())
    dg = rep.get("dati_grafico") if isinstance(rep.get("dati_grafico"), dict) else {}
    return not (has_rows or has_desc or _has_any_media(rep) or _has_any_ega_dg_value(dg) or _has_imaging_signs(rep))


def inspect_exam_structure_issues(reports: list[Any], question_category: str = "") -> list[str]:
    """Inspect raw generated `esami_effettuati` for structural cross-exam defects."""
    if not isinstance(reports, list):
        return []
    issues: list[str] = []
    for idx, rep in enumerate(reports):
        if not isinstance(rep, dict):
            continue
        tit = str(rep.get("titolo_esame") or "").strip()
        cat = infer_exam_category(rep)
        mm = str(rep.get("media_modality") or "").strip().lower()
        vtbl = rep.get("valori_tabella") if isinstance(rep.get("valori_tabella"), list) else []

        if _COMBINED_MULTI_EXAM_TITLE_RE.search(tit):
            issues.append(f"esami_effettuati[{idx}] combines multiple distinct exams in one title ({tit!r}); split into separate objects")

        if cat in ("Laboratorio", "Emogasanalisi") and mm in _NON_LAB_MEDIA_MODALITIES:
            issues.append(f"esami_effettuati[{idx}] ({cat}) has incompatible media_modality={mm!r}; set 'none'")

        if cat in ("Imaging", "ECG", "Microscopia", "Funzionale"):
            bad_rows = [
                str(r.get("parametro") or "").strip()
                for r in vtbl
                if isinstance(r, dict) and r.get("parametro") and is_lab_analyte_row(r) and not is_native_instrumental_row(r, cat)
            ]
            if bad_rows:
                sample = ", ".join(bad_rows[:4])
                issues.append(
                    f"esami_effettuati[{idx}] ({cat}: {tit!r}) mixes blood/lab parameters ({sample}) into a non-laboratory exam; split into a separate Laboratorio object"
                )
        elif cat == "Emogasanalisi":
            bad_rows = [
                str(r.get("parametro") or "").strip()
                for r in vtbl
                if isinstance(r, dict) and r.get("parametro") and is_non_abg_lab_row(r)
            ]
            if bad_rows:
                sample = ", ".join(bad_rows[:4])
                issues.append(
                    f"esami_effettuati[{idx}] (Emogasanalisi: {tit!r}) mixes non-ABG lab parameters ({sample}); split into a separate Laboratorio object"
                )
    return issues


def normalize_and_split_exam_reports(
    reports: list[Any] | None,
    *,
    lang: str = "it",
    raw_meta_list: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Deterministically normalize, clean, split cross-exam lab rows, strip incompatible media,
    remove empty reports, and canonically order `esami_effettuati`.

    When `raw_meta_list` is supplied (same length as `reports`), returns an aligned list of
    metadata dicts so callers like `ssm_generator.py` preserve original text strictly on
    eligible Imaging/ECG/Microscopia reports while keeping split-out `Laboratorio` reports
    media-disabled.
    """
    if not isinstance(reports, list) or not reports:
        return [], []
    l = normalize_lang(lang)
    has_meta = raw_meta_list is not None

    normalized: list[dict[str, Any]] = []
    meta_out: list[dict[str, Any]] = []
    extracted_lab_rows: list[dict[str, Any]] = []

    for idx, raw_rep in enumerate(reports):
        if not isinstance(raw_rep, dict):
            continue
        rep = copy.deepcopy(raw_rep)
        meta = copy.deepcopy(raw_meta_list[idx]) if (has_meta and idx < len(raw_meta_list)) else {}

        cat = infer_exam_category(rep)
        rep["categoria"] = cat

        # Clean table rows & split out foreign lab analytes
        raw_vtbl = rep.get("valori_tabella") if isinstance(rep.get("valori_tabella"), list) else []
        kept_rows: list[dict[str, Any]] = []
        split_from_this = False
        for raw_row in raw_vtbl:
            cleaned_row = clean_lab_row(raw_row) if isinstance(raw_row, dict) else None
            if cleaned_row is None:
                continue
            if cat in ("Imaging", "ECG", "Microscopia", "Funzionale"):
                if is_lab_analyte_row(cleaned_row) and not is_native_instrumental_row(cleaned_row, cat):
                    extracted_lab_rows.append(cleaned_row)
                    split_from_this = True
                    continue
            elif cat == "Emogasanalisi":
                if is_non_abg_lab_row(cleaned_row):
                    extracted_lab_rows.append(cleaned_row)
                    split_from_this = True
                    continue
            kept_rows.append(cleaned_row)
        rep["valori_tabella"] = kept_rows

        if split_from_this and rep.get("titolo_esame"):
            orig_tit = str(rep["titolo_esame"]).strip()
            trimmed_tit = _COMBINED_LAB_TITLE_SUFFIX_RE.sub("", orig_tit).strip(" -–—,+/")
            if len(trimmed_tit) >= 3:
                rep["titolo_esame"] = trimmed_tit

        # Clean descriptive text
        rep["referto_descrittivo"] = str(rep.get("referto_descrittivo") or "").strip()

        # Normalize tipo_grafico, media_modality, desired_views, and dati_grafico per category
        tg = str(rep.get("tipo_grafico") or "none").strip().lower()
        mm = str(rep.get("media_modality") or "none").strip().lower()
        dg = rep.get("dati_grafico") if isinstance(rep.get("dati_grafico"), dict) else {}

        if cat == "Laboratorio":
            tg = "none"
            if mm in _NON_LAB_MEDIA_MODALITIES:
                mm = "none"
                rep["media_query_en"] = ""
                rep["desired_views"] = []
                rep["open_access_media"] = None
                rep["open_access_media_list"] = []
                meta["force_no_media"] = True
            dg = {}
        elif cat == "Emogasanalisi":
            mm = "none"
            rep["media_query_en"] = ""
            rep["desired_views"] = []
            rep["open_access_media"] = None
            rep["open_access_media_list"] = []
            meta["force_no_media"] = True
            if is_venous_or_capillary_blood_gas(rep):
                tg = "none"
                if not kept_rows and _has_any_ega_dg_value(dg):
                    def _vbg_numeric_flag(raw_val: Any, lo: float | None, hi: float | None, *, strict_hi: bool = False) -> str:
                        s_v = str(raw_val if raw_val is not None else "").strip().replace("\u2212", "-").replace(",", ".")
                        m_v = re.search(r"[-+]?\d+(?:\.\d+)?", s_v)
                        if not m_v:
                            return "N"
                        try:
                            fv = float(m_v.group(0))
                        except ValueError:
                            return "N"
                        if lo is not None and fv < lo:
                            return "L"
                        if hi is not None and ((fv >= hi) if strict_hi else (fv > hi)):
                            return "H"
                        return "N"

                    vbg_specs: tuple[tuple[str, str, str, str, float | None, float | None, bool], ...] = (
                        ("ega_ph", "pH", "", "7.32-7.42", 7.32, 7.42, False),
                        ("ega_paco2", "PvCO₂", "mmHg", "41-51", 41.0, 51.0, False),
                        ("ega_pao2", "PvO₂", "mmHg", "30-50", 30.0, 50.0, False),
                        ("ega_hco3", "HCO₃⁻", "mEq/L", "22-26", 22.0, 26.0, False),
                        ("ega_be", "Base Excess", "mEq/L", "-2 / +2", -2.0, 2.0, False),
                        (
                            "ega_lattati",
                            tr(l, it="Lattati", en="Lactate", es="Lactato", fr="Lactates", de="Laktat"),
                            "mmol/L",
                            "< 2.0",
                            None,
                            2.0,
                            True,
                        ),
                    )
                    for k_dg, p_lbl, p_unit, p_ref, b_lo, b_hi, b_strict_hi in vbg_specs:
                        v_dg = dg.get(k_dg)
                        if v_dg is not None and str(v_dg).strip() != "":
                            kept_rows.append(
                                {
                                    "parametro": p_lbl,
                                    "valore": str(v_dg).strip(),
                                    "unita": p_unit,
                                    "range_rif": p_ref,
                                    "flag": _vbg_numeric_flag(v_dg, b_lo, b_hi, strict_hi=b_strict_hi),
                                }
                            )
                    rep["valori_tabella"] = kept_rows
            elif tg != "ega":
                if _has_any_ega_dg_value(dg) or any(
                    re.search(
                        r"\b(?:ph|paco2|pco2|paco₂|pco₂|pao2|po2|pao₂|po₂|hco3|hco₃|bicarbonat\w*"
                        r"|be|sbe|base\s*excess|eccesso\s+(?:di\s+)?basi|exceso\s+de\s+bases|exc[èe]s\s+de\s+base|basen[üu]berschuss"
                        r"|lattat\w*|lactat\w*|laktat\w*)\b",
                        r["parametro"],
                        re.IGNORECASE,
                    )
                    for r in kept_rows
                ):
                    tg = "ega"
                else:
                    tg = "none"
        elif cat == "ECG":
            if tg == "ega":
                tg = "ecg"
            if mm in _IMAGING_MEDIA_MODALITIES:
                mm = "none"
                rep["media_query_en"] = ""
                rep["desired_views"] = []
                rep["open_access_media"] = None
                rep["open_access_media_list"] = []
        elif cat == "Imaging":
            if tg in ("ega", "ecg"):
                tg = "imaging_card"
        else:  # Microscopia / Funzionale
            if tg in ("ega", "ecg"):
                tg = "none"

        if mm == "none" or not mm:
            mm = "none"
            rep["desired_views"] = []

        rep["tipo_grafico"] = tg
        rep["media_modality"] = mm
        rep["dati_grafico"] = dg

        # Normalize blank or generic/mismatched department names
        uo = str(rep.get("unita_operativa") or "").strip()
        if uo.lower() in _GENERIC_DEPARTMENTS:
            rep["unita_operativa"] = default_department_for_category(cat, l)

        normalized.append(rep)
        meta_out.append(meta)

    # Merge any split-out lab rows into an existing Laboratorio report (deduped by lowercased parametro)
    # or create a brand-new Laboratorio report so no clinical data is ever lost.
    if extracted_lab_rows:
        lab_idx = next((i for i, r in enumerate(normalized) if r.get("categoria") == "Laboratorio"), None)
        if lab_idx is not None:
            existing_keys = {
                str(r.get("parametro") or "").strip().lower()
                for r in normalized[lab_idx].get("valori_tabella") or []
            }
            target_tbl = normalized[lab_idx].setdefault("valori_tabella", [])
            for er in extracted_lab_rows:
                ek = str(er.get("parametro") or "").strip().lower()
                if ek and ek not in existing_keys:
                    target_tbl.append(er)
                    existing_keys.add(ek)
        else:
            dedup_rows: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            for er in extracted_lab_rows:
                ek = str(er.get("parametro") or "").strip().lower()
                if ek and ek not in seen_keys:
                    dedup_rows.append(er)
                    seen_keys.add(ek)
            lab_title = default_lab_title(l)
            lab_uo = default_department_for_category("Laboratorio", l)
            new_lab_rep: dict[str, Any] = {
                "titolo_esame": lab_title,
                "unita_operativa": lab_uo,
                "categoria": "Laboratorio",
                "valori_tabella": dedup_rows,
                "referto_descrittivo": "",
                "tipo_grafico": "none",
                "media_modality": "none",
                "media_query_en": "",
                "desired_views": [],
                "dati_grafico": {},
                "open_access_media": None,
                "open_access_media_list": [],
            }
            normalized.append(new_lab_rep)
            meta_out.append(
                {
                    "raw_titolo": lab_title,
                    "raw_referto": "",
                    "dg_raw": {},
                    "force_no_media": True,
                }
            )

    # Filter out completely empty reports and stable-sort by canonical clinical order
    paired: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    for order_idx, (rep, meta) in enumerate(zip(normalized, meta_out)):
        if _report_is_empty(rep):
            continue
        paired.append((CATEGORY_ORDER.get(str(rep.get("categoria") or ""), 99), order_idx, rep, meta))
    paired.sort(key=lambda item: (item[0], item[1]))

    return [item[2] for item in paired], [item[3] for item in paired]


def normalize_exam_reports(reports: list[Any] | None, *, lang: str = "it") -> list[dict[str, Any]]:
    """Convenience wrapper returning only the normalized report list."""
    out, _ = normalize_and_split_exam_reports(reports, lang=lang)
    return out
