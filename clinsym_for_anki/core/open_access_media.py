"""
Real Open-Access medical image retrieval and local caching for ClinSym for Anki
(Wikimedia Commons, Wikipedia WikiProject Medicine, NIH/NLM Open-i).
Zero external dependencies; strict anti-spoiler captioning, multi-projection pairing,
reusable canonical pattern cache with LRU bound, and safe base64 data-URI export for AnkiWebView.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any
from urllib.parse import urljoin

from .http_client import HttpConnectionError, HttpSession
from .i18n import tr
from .llm_client import LLMRequestCancelledError
from .logging_utils import log_exception
from .storage import (
    MEDIA_CACHE_DIR,
    atomic_write_bytes,
    atomic_write_text,
    format_bytes_human,
    get_directory_size_bytes,
    path_is_relative_to as _path_is_relative_to,
)


def _parse_retry_after_sec(resp: Any, default_sec: float = 45.0) -> float:
    raw = ""
    if resp is not None and hasattr(resp, "get_header"):
        raw = str(resp.get_header("retry-after", "") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return max(5.0, min(300.0, val))
        except ValueError:
            try:
                dt = parsedate_to_datetime(raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if delta > 0:
                    return max(5.0, min(300.0, delta))
            except Exception:
                pass
    return default_sec


COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
ENWIKI_API_URL = "https://en.wikipedia.org/w/api.php"
OPENI_API_URL = "https://openi.nlm.nih.gov/api/search"
OPENI_BASE_URL = "https://openi.nlm.nih.gov"
MEDIA_ALLOWED_HOSTS: tuple[str, ...] = (
    "upload.wikimedia.org",
    "thumb.wikimedia.org",
    "commons.wikimedia.org",
    "en.wikipedia.org",
    "openi.nlm.nih.gov",
    "cdn.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "www.ncbi.nlm.nih.gov",
)
_CROSS_MODALITY_FORB_TOKENS: set[str] = {
    "ct", "ct scan", "computed tomography", "mri",
    "x-ray", "xray", "radiograph", "chest radiograph",
    "ultrasound", "ecg", "ekg",
}
_MODALITY_FORBIDDEN_DEFAULTS: dict[str, tuple[str, ...]] = {
    "xray": ("ct", "mri", "ultrasound", "ecg", "ekg", "histology", "microscopy", "diagram", "schematic"),
    "ct": ("x-ray", "xray", "radiograph", "mri", "ultrasound", "ecg", "ekg", "histology", "diagram"),
    "mri": ("x-ray", "xray", "radiograph", "ct scan", "ultrasound", "ecg", "ekg", "histology", "diagram"),
    "ecg": ("x-ray", "xray", "ct", "mri", "ultrasound", "histology", "diagram", "schematic"),
    "ultrasound": ("x-ray", "xray", "ct", "mri", "ecg", "ekg", "histology", "diagram"),
    "clinical_photo": ("x-ray", "xray", "ct", "mri", "ecg", "ekg", "diagram", "schematic"),
    "microscopy": ("x-ray", "xray", "ct", "mri", "ecg", "ekg", "diagram", "schematic"),
}

USER_AGENT = "ClinSymForAnki/1.0 (https://github.com/filcristallo/clinsymforanki; Educational Medical Qbank)"

_OPEN_LICENSE_RE = re.compile(
    r"\b(?:cc0|cc[\s\-]*by(?:[\s\-]*sa)?(?:[\s\-]*\d\.\d)?|public\s*domain|pd[\s\-]|gfdl|by-sa|by)\b",
    re.IGNORECASE,
)
_BLOCKED_LICENSE_RE = re.compile(
    r"\b(?:all\s+rights\s+reserved|copyrighted\s+free\s+use\s+false|fair\s*use|non-free|restricted|by[\s\-]*nc|non[\s\-]?commercial)\b",
    re.IGNORECASE,
)
_REJECT_VISUAL_RE = re.compile(
    r"\b(?:diagram|schematic|illustration|cartoon|clipart|drawing|vector|icon|logo|symbol|"
    r"flowchart|algorithm|pathway|kaplan[\s\-]?meier|forest\s+plot|box\s*plot|bar\s+chart|"
    r"scatter\s+plot|histogram|chart|graph|western\s+blot|gel\s+electrophoresis|phylogenetic|"
    r"heatmap|volcano\s+plot|roc\s+curve|portrait|painting|engraving|stamp|statue|"
    r"hospital\s+building|book\s+cover|anatomy\s+of|anatomical\s+diagram|infographic|poster|(?:presentation|lecture|powerpoint)\s+slide|"
    r"chemical\s+structure|molecular\s+structure|table\s+\d|graphical\s+abstract|prisma\s+flow|"
    r"pill\s+bottle|tablets|capsules|syringe|ambulance|stethoscope|blausen|3d\s+medical\s+animation|"
    r"rabbit|canine|feline|equine|bovine|porcine|veterinary|mouse|mice|chromolithograph|lithograph)\b",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:non|nessun[oa]?|né|assenza(?:\s+totale)?\s+di|assent[ei]|senza|negativ[oaie](?:\s+per)?|"
    r"esclus[oaie]|esclude|indenn[ei]|esent[ei]\s+da|priv[oaie]\s+di|liber[oaie]\s+da|nega\b|"
    r"no\s+evidence\s+of|no\s+signs?\s+of|without|absent|free\s+of|clear\s+of|"
    r"negative\s+for|unremarkable|ruled\s+out)\b",
    re.IGNORECASE,
)
_STRONG_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[;:\n]+|\b(?:ma|mentre|tuttavia|però|but|however|while)\b", re.IGNORECASE)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    txt = html.unescape(str(raw))
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(txt.split()).strip()


def _sanitize_spoiler_caption(text: str, diagnosis: str = "", lang: str = "it") -> str:
    if not text:
        return ""
    out = " ".join(str(text).split()).strip()
    if not diagnosis:
        return out
    repl_finding = tr(lang, it="reperto clinico", en="clinical finding", es="hallazgo clínico", fr="signe clinique", de="klinischer Befund")
    repl_cond = tr(lang, it="quadro clinico", en="clinical condition", es="cuadro clínico", fr="tableau clinique", de="Krankheitsbild")
    parts = [p.strip() for p in str(diagnosis).split("||") if p and len(p.strip()) >= 3]
    ci_terms: list[str] = []
    cs_acronyms: list[str] = []
    seen_ci: set[str] = set()
    seen_cs: set[str] = set()
    for d_clean in parts:
        base_d = d_clean.split("(")[0].strip()
        core_no_dose = re.split(
            r"\s+(?:\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|ug|g|ml|u|ui|iu|meq|mmol|%)|(?:ev|iv|im|sc|os|po)\b)",
            base_d,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" ,;:-")
        for tok in (d_clean, base_d, core_no_dose):
            if len(tok) >= 4 and tok.lower() not in seen_ci:
                seen_ci.add(tok.lower())
                ci_terms.append(tok)
        for p_raw in re.findall(r"\(([^()]{2,48})\)", d_clean):
            p = p_raw.strip()
            if not p:
                continue
            if re.fullmatch(r"[A-Z][A-Z0-9\-/]{1,11}", p):
                if len(p) == 2:
                    if p not in seen_cs:
                        seen_cs.add(p)
                        cs_acronyms.append(p)
                elif p.lower() not in seen_ci:
                    seen_ci.add(p.lower())
                    ci_terms.append(p)
            elif len(p) >= 5 and p.lower() not in seen_ci:
                seen_ci.add(p.lower())
                ci_terms.append(p)
    for tok in sorted(ci_terms, key=len, reverse=True):
        out = re.sub(
            rf"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9]){re.escape(tok)}(?![A-Za-zÀ-ÖØ-öø-ÿ0-9])",
            repl_finding,
            out,
            flags=re.IGNORECASE,
        )
    for acr in cs_acronyms:
        out = re.sub(
            rf"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9]){re.escape(acr)}(?![A-Za-zÀ-ÖØ-öø-ÿ0-9])",
            repl_cond,
            out,
        )
    out = re.sub(
        rf"{re.escape(repl_finding)}\s*\(\s*{re.escape(repl_finding)}\s*\)",
        repl_finding,
        out,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[ \t]{2,}", " ", out).strip()


_GENERIC_MEDIA_PATHOLOGY_TOKENS: set[str] = {
    "pulmonary", "cardiac", "hepatic", "renal", "cerebral", "vascular", "arterial",
    "venous", "thoracic", "abdominal", "hematoma", "haematoma", "hemorrhage", "haemorrhage",
    "edema", "oedema", "effusion", "infarction", "infarct", "ischemia", "ischaemia",
    "ischemic", "ischaemic", "syndrome", "disease", "lesion", "lesions", "erythema",
    "rash", "ulcer", "mass", "tumor", "tumour", "fracture", "stenosis", "insufficiency",
    "failure", "hypertrophy", "dilation", "dilatation", "inflammation", "infection",
    "pleural", "pericardial", "ventricular", "myocardial", "coronary", "aortic",
}

_SYNONYM_STEM_GROUPS: dict[str, list[str]] = {
    "edema": ["edema", "oedema"],
    "oedema": ["edema", "oedema"],
    "hematoma": ["hemato", "haemat", "hemorr", "haemor"],
    "haematoma": ["hemato", "haemat", "hemorr", "haemor"],
    "hemorrhage": ["hemorr", "haemor", "hemato", "haemat"],
    "haemorrhage": ["hemorr", "haemor", "hemato", "haemat"],
    "embolism": ["emboli", "thromb"],
    "embolus": ["emboli", "thromb"],
    "thrombosis": ["thromb", "emboli", "clot"],
    "thrombus": ["thromb", "emboli", "clot"],
    "atrial": ["atrial", "afib"],
    "afib": ["afib", "fibril", "atrial"],
    "fibrillation": ["fibril", "afib"],
    "ischemia": ["ischemi", "ischaem"],
    "ischaemia": ["ischemi", "ischaem"],
    "ischemic": ["ischemi", "ischaem"],
    "stemi": ["stemi", "infarc", "mi", "elevation"],
    "nstemi": ["nstemi", "ischemi", "depress", "infarc"],
    "infarction": ["infarc", "stemi", "mi"],
    "infarct": ["infarc", "stemi", "mi"],
    "pneumothorax": ["pneumoth"],
    "effusion": ["effusi", "fluid"],
    "consolidation": ["consol", "pneumo", "infilt"],
    "hypertension": ["hypert", "htn"],
    "hyperkalemia": ["hyperk", "potass"],
    "hyperkalaemia": ["hyperk", "potass"],
    "hypokalemia": ["hypoka", "potass"],
    "schistocytes": ["schist", "fragment"],
    "schistocyte": ["schist", "fragment"],
    "icterus": ["icteru", "jaundi"],
    "jaundice": ["jaundi", "icteru"],
    "shingles": ["shingl", "zoster", "herpes"],
    "zoster": ["zoster", "shingl", "herpes"],
    "goiter": ["goiter", "goitre"],
    "goitre": ["goiter", "goitre"],
}


def _expand_media_stem(tok: str) -> list[str]:
    low = str(tok or "").strip().lower()
    if not low:
        return []
    if low in _SYNONYM_STEM_GROUPS:
        return list(_SYNONYM_STEM_GROUPS[low])
    return [low[:6]]


def _build_required_concept_groups(tokens: list[str]) -> list[list[str]]:
    """Build AND-groups of required stems so generic tokens alone cannot pass mismatched pathologies."""
    clean_tokens: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        tl = str(t or "").strip().lower()
        if tl and tl not in seen:
            seen.add(tl)
            clean_tokens.append(tl)
    if not clean_tokens:
        return []
    specific = [t for t in clean_tokens if t not in _GENERIC_MEDIA_PATHOLOGY_TOKENS]
    generic = [t for t in clean_tokens if t in _GENERIC_MEDIA_PATHOLOGY_TOKENS]
    if len(specific) >= 2:
        return [_expand_media_stem(specific[0]), _expand_media_stem(specific[1])]
    if len(specific) == 1:
        return [_expand_media_stem(specific[0])]
    return [_expand_media_stem(t) for t in generic[:2]]


def _extract_expected_side_and_territory(query_en: str, report_text: str = "") -> tuple[str, str]:
    """Extract explicit laterality ('right' | 'left' | '') and ECG territory ('inferior' | 'anterior' | 'lateral' | '')."""
    blob = f"{query_en or ''} {report_text or ''}".lower()
    side = ""
    if not re.search(r"\b(?:bilateral\w*|beidseit\w*|amb[ie])\b", blob):
        has_r = bool(re.search(r"\b(?:right|destr[oaie]?|derech[oa]|droit[e]?|rechts)\b", blob))
        has_l = bool(re.search(r"\b(?:left|sinistr[oaie]?|izquierd[oa]|gauche|links)\b", blob))
        if has_r and not has_l:
            side = "right"
        elif has_l and not has_r:
            side = "left"
    territory = ""
    has_inf = bool(re.search(r"\b(?:inferior[ei]?)\b", blob))
    has_ant = bool(re.search(r"\b(?:anterior[ei]?|anteroseptal\w*)\b", blob))
    has_lat = bool(re.search(r"\b(?:lateral[ei]?)\b", blob))
    if has_inf and not has_ant and not has_lat:
        territory = "inferior"
    elif has_ant and not has_inf:
        territory = "anterior"
    elif has_lat and not has_inf and not has_ant:
        territory = "lateral"
    return side, territory


def _has_positive_term(text: str, pattern: str) -> bool:
    rx = re.compile(pattern, re.IGNORECASE)
    for clause in _STRONG_SPLIT_RE.split(str(text or "")):
        for seg in clause.split(","):
            seg = seg.strip()
            if not seg:
                continue
            for m in rx.finditer(seg):
                pre = seg[: m.start()][-55:]
                if _NEGATION_RE.search(pre):
                    continue
                return True
    return False


_PHYSICAL_SIGN_RULES: tuple[tuple[str, str, str, str, tuple[tuple[str, ...], ...], str, str], ...] = (
    (r"\beritema\s+nodoso\b|\berythema\s+nodosum\b", "clinical_photo", "erythema nodosum", "Erythema nodosum", (("erythema", "nodosum"), ("nodosum",)), "Reperto cutaneo agli arti inferiori", "Lower-limb cutaneous finding"),
    (r"\beritema\s+migrante\b|\berythema\s+migrans\b", "clinical_photo", "erythema migrans", "Erythema migrans", (("erythema", "migrans"), ("migrans",)), "Lesione eritematosa cutanea anulare", "Annular cutaneous erythematous lesion"),
    (r"\beritema\s+multiforme\b|\blesioni?\s+a\s+bersaglio\b|\btarget\s+lesion", "clinical_photo", "erythema multiforme", "Erythema multiforme", (("erythema", "multiforme", "target"),), "Lesioni cutanee a bersaglio", "Targetoid cutaneous lesions"),
    (r"\berisipel\w*\b|\berysipelas\b", "clinical_photo", "erysipelas", "Erysipelas", (("erysipelas",),), "Placca eritematosa delimitata", "Demarcated erythematous plaque"),
    (r"\bgangren\w*\b|\bpiede\s+diabetico\b|\bdiabetic\s+foot\s+ulcer\b", "clinical_photo", "foot gangrene", "Gangrene", (("gangrene", "necrosis", "diabetic"),), "Lesione ischemico-necrotica acrale", "Acral ischemic-necrotic lesion"),
    (r"\bherpes\s+zoster\b|\bvescicol\w*\s+(?:a\s+grappol|metameric|dermatomeric)", "clinical_photo", "herpes zoster", "Shingles", (("zoster", "herpes", "shingles"),), "Eruzione vescicolosa su base eritematosa", "Clustered vesicular eruption"),
    (r"\brash\s+malare\b|\beritema\s+(?:a\s+farfalla|malare)\b|\bmalar\s+rash\b", "clinical_photo", "malar rash", "Malar rash", (("malar", "butterfly", "lupus"),), "Eritema facciale malare", "Facial malar erythema"),
    (r"\bporpora\s+palpabil\w*\b|\bpalpable\s+purpura\b|\bporpora\s+(?:cutanea|vasculitica|agli\s+arti)\b", "clinical_photo", "palpable purpura", "Purpura", (("purpura", "petechia"),), "Lesioni purpuriche cutanee", "Cutaneous purpuric lesions"),
    (r"\bpsorias\w*\b|\bplacch\w*\s+eritemato[\s\-]?desquamat\w*\b", "clinical_photo", "psoriasis plaque", "Psoriasis", (("psoriasis",),), "Placche eritemato-desquamative", "Erythematous scaly plaques"),
    (r"\borticari\w*\b|\bpomf\w*\b|\burticaria\b", "clinical_photo", "urticaria hives", "Hives", (("urticaria", "wheal", "hive"),), "Eruzione pomfoide cutanea", "Cutaneous wheal eruption"),
    (r"\bippocratismo\s+digitale\b|\bdigital\s+clubbing\b|\bnail\s+clubbing\b", "clinical_photo", "nail clubbing", "Nail clubbing", (("clubbing",),), "Reperto digitale alle estremità", "Digital clubbing finding"),
    (r"\bsclere(?:\s+\w+){0,2}\s+itteric\w*\b|\bscleral\s+icterus\b|\bitter[oi]\b", "clinical_photo", "jaundice eye", "Jaundice", (("icterus", "jaundice", "sclera"),), "Colorazione sclerale oculare", "Ocular scleral discoloration"),
    (r"\bkayser[\s\-]?fleischer\b", "clinical_photo", "Kayser-Fleischer ring", "Kayser-Fleischer ring", (("kayser", "fleischer"),), "Anello corneale periferico", "Peripheral corneal ring"),
    (r"\besoftalm\w*\s+bilateral\w*\b|\bbilateral\s+(?:exophthalmos|proptosis)\b|\boftalmopatia\s+(?:di\s+graves|basedowiana|tiroidea)\b|\bgraves['’]?\s+ophthalmopathy\b", "clinical_photo", "Graves ophthalmopathy", "Graves' ophthalmopathy", (("exophthalmos", "proptosis", "ophthalmopathy", "graves"),), "Reperto orbitario oculare", "Orbital ocular finding"),
    (r"\bxantelasm\w*\b|\bxanthelasma\b", "clinical_photo", "xanthelasma", "Xanthelasma", (("xanthelasma", "xanthoma"),), "Depositi lipidici palpebrali", "Palpebral lipid deposits"),
    (r"\bedem\w*\s+(?:con\s+)?fovea\b|\bpitting\s+edema\b", "clinical_photo", "pitting edema", "Pitting edema", (("pitting", "edema", "oedema"),), "Edema improntabile declive", "Lower-extremity pitting edema"),
    (r"\blingua\s+a\s+fragola\b|\bstrawberry\s+tongue\b", "clinical_photo", "strawberry tongue", "Strawberry tongue", (("strawberry",), ("tongue",)), "Reperto linguale del cavo orale", "Oral cavity tongue finding"),
    (r"\bgozz\w*\b|\bgoiter\b", "clinical_photo", "goiter neck", "Goitre", (("goiter", "goitre", "thyroid"),), "Tumefazione cervicale anteriore", "Anterior neck swelling"),
    (r"\bacanthosis\s+nigricans\b|\bacantosi\s+nigricans\b", "clinical_photo", "acanthosis nigricans", "Acanthosis nigricans", (("acanthosis", "nigricans"),), "Iperpigmentazione delle pieghe cutanee", "Flexural hyperpigmentation"),
    (r"\bpemfig\w*\b|\bpemphig\w*\b|\bbolle\s+tese\b|\btense\s+bullae\b|\bvescicolobollos\w*\b|\bbullous\s+pemphigoid\b", "clinical_photo", "bullous pemphigoid", "Bullous pemphigoid", (("bullous", "pemphig", "blister"),), "Lesioni cutanee vescicolo-bollose", "Vesiculobullous lesions"),
)

_ECG_QUERIES: dict[str, tuple[str, str, tuple[tuple[str, ...], ...]]] = {
    "stemi_inferior": ("inferior myocardial infarction ECG", "Myocardial infarction", (("ecg", "ekg", "electrocardiog", "12 lead"), ("inferior", "stemi", "elevation"))),
    "stemi_anterior": ("anterior myocardial infarction ECG", "Myocardial infarction", (("ecg", "ekg", "electrocardiog", "12 lead"), ("anterior", "v2", "stemi", "elevation"))),
    "stemi_lateral": ("lateral STEMI ECG", "Myocardial infarction", (("ecg", "ekg", "electrocardiog"), ("lateral", "stemi", "elevation"))),
    "afib": ("atrial fibrillation ECG", "Atrial fibrillation", (("ecg", "ekg", "electrocardiog", "afib"), ("fibrillation", "afib"))),
    "aflutter": ("atrial flutter ECG", "Atrial flutter", (("ecg", "ekg", "electrocardiog"), ("flutter",))),
    "hyperk": ("hyperkalemia ECG", "Hyperkalemia", (("ecg", "ekg", "electrocardiog"), ("hyperkalem", "hyperkalaem", "potassium", "peaked"))),
    "pericarditis": ("pericarditis ECG", "Pericarditis", (("ecg", "ekg", "electrocardiog"), ("pericarditis",))),
    "lbbb": ("left bundle branch block ECG", "Left bundle branch block", (("ecg", "ekg", "electrocardiog"), ("lbbb", "left bundle"))),
    "rbbb": ("right bundle branch block ECG", "Right bundle branch block", (("ecg", "ekg", "electrocardiog"), ("rbbb", "right bundle"))),
    "lvh": ("left ventricular hypertrophy ECG", "Left ventricular hypertrophy", (("ecg", "ekg", "electrocardiog"), ("hypertrophy", "lvh"))),
    "ischemia": ("ST depression ECG", "ST depression", (("ecg", "ekg", "electrocardiog"), ("depression", "ischemia", "nstemi"))),
    "vt": ("ventricular tachycardia ECG", "Ventricular tachycardia", (("ecg", "ekg", "electrocardiog"), ("ventricular", "tachycardia"))),
    "av_block": ("complete heart block ECG", "Third-degree atrioventricular block", (("ecg", "ekg", "electrocardiog"), ("block", "bradycardia"))),
    "s1q3t3": ("S1Q3T3 ECG", "Pulmonary embolism", (("ecg", "ekg", "electrocardiog"), ("s1q3t3", "embolism", "strain"))),
    "brady": ("sinus bradycardia ECG", "Sinus bradycardia", (("ecg", "ekg", "electrocardiog"), ("bradycardia",))),
    "sinus_tachy": ("sinus tachycardia ECG", "Sinus tachycardia", (("ecg", "ekg", "electrocardiog"), ("tachycardia",))),
    "normal": ("normal 12 lead ECG", "Electrocardiography", (("ecg", "ekg", "electrocardiog"), ("normal", "sinus", "12"))),
}

_IMAGING_RULES: tuple[tuple[str, str, str, str, tuple[tuple[str, ...], ...]], ...] = (
    ("xray", r"\bpneumotorac\w*\b|\bpneumothorax\b", "pneumothorax chest radiograph", "Pneumothorax", (("xray", "x-ray", "radiograph", "cxr", "chest"), ("pneumothorax",))),
    ("xray", r"\bversamento\s+pleuric\w*\b|\bpleural\s+effusion\b", "pleural effusion chest radiograph", "Pleural effusion", (("xray", "x-ray", "radiograph", "cxr", "chest"), ("pleural", "effusion"))),
    ("xray", r"\bedema\s+polmonar\w*\b|\bpulmonary\s+edema\b|\bkerley\b", "pulmonary edema chest radiograph", "Pulmonary edema", (("xray", "x-ray", "radiograph", "cxr", "chest"), ("edema", "oedema", "congestion"))),
    ("xray", r"\baddensament\w*\b|\bconsolidament\w*\b|\bpolmonit\w*\b|\bpneumonia\b", "pneumonia chest radiograph", "Pneumonia", (("xray", "x-ray", "radiograph", "cxr", "chest"), ("pneumonia", "consolidation", "infiltrate"))),
    ("xray", r"\bcardiomegali\w*\b|\bcardiomegaly\b", "cardiomegaly chest radiograph", "Cardiomegaly", (("xray", "x-ray", "radiograph", "cxr", "chest"), ("cardiomegaly",))),
    ("xray", r"\bpneumoperitone\w*\b|\baria\s+libera\s+sottodiaframmatic", "pneumoperitoneum radiograph", "Pneumoperitoneum", (("xray", "x-ray", "radiograph"), ("pneumoperitoneum", "free air"))),
    ("xray", r"\blivelli\s+idroaerei\b|\bocclusione\s+intestinal", "bowel obstruction radiograph", "Bowel obstruction", (("xray", "x-ray", "radiograph"), ("obstruction", "ileus", "bowel"))),
    ("ct", r"\bdifetto\s+di\s+riempimento\b|\bembolia\s+polmonar\w*\b|\bpulmonary\s+embol", "CT pulmonary embolism", "Pulmonary embolism", (("ct", "ctpa", "tomograph"), ("embol", "thrombus", "pulmonary"))),
    ("ct", r"\bflap\s+intimal\w*\b|\bdissezione\s+aortic\w*\b|\baortic\s+dissection\b", "CT aortic dissection", "Aortic dissection", (("ct", "cta", "tomograph"), ("dissection", "aort", "flap"))),
    ("ct", r"\bematoma\s+subdurale\b|\bsubdural\s+hematoma\b", "subdural hematoma CT", "Subdural hematoma", (("ct", "tomograph", "brain"), ("subdural",))),
    ("ct", r"\bematoma\s+(?:epidurale|extradurale)\b|\bepidural\s+hematoma\b", "epidural hematoma CT", "Epidural hematoma", (("ct", "tomograph", "brain"), ("epidural", "extradural"))),
    ("ct", r"\bemorragia\s+subaracnoide\w*\b|\bsubarachnoid\s+hemorrhage\b", "subarachnoid hemorrhage CT", "Subarachnoid hemorrhage", (("ct", "tomograph", "brain"), ("subarachnoid",))),
    ("ct", r"\bpancreatit\w*\b|\bnecrosi\s+pancreatic\w*\b", "acute pancreatitis CT", "Acute pancreatitis", (("ct", "tomograph"), ("pancreatitis", "pancrea"))),
    ("ct", r"\bappendicit\w*\b", "appendicitis CT", "Appendicitis", (("ct", "tomograph"), ("appendicitis", "appendix"))),
    ("mri", r"\bictus\b|\brestrizione\s+dwi\b|\bischemic\s+stroke\b", "ischemic stroke MRI", "Stroke", (("mri", "magnetic", "dwi", "flair"), ("stroke", "ischemic", "infarct"))),
    ("mri", r"\bsclerosi\s+multipl\w*\b|\bplacch\w*\s+demielinizzant", "multiple sclerosis MRI", "Multiple sclerosis", (("mri", "flair"), ("sclerosis", "demyelinat", "plaque"))),
    ("ultrasound", r"\bversamento\s+pericardic\w*\b|\btamponamento\b", "pericardial effusion ultrasound", "Pericardial effusion", (("echo", "ultrasound", "sonograph"), ("pericardial", "effusion", "tamponade"))),
    ("ultrasound", r"\bcolelitias\w*\b|\bcolecistit\w*\b|\bcalcol\w*\s+(?:colecist|biliar)", "gallstones ultrasound", "Gallstone", (("ultrasound", "sonograph"), ("gallstone", "gallbladder", "cholecystitis"))),
    ("microscopy", r"\bschistocit\w*\b|\bschistocytes?\b", "schistocytes blood smear", "Schistocyte", (("smear", "blood"), ("schistocyte",))),
    ("microscopy", r"\bcorpi\s+di\s+auer\b|\bauer\s+rods?\b", "Auer rod blood smear", "Auer rod", (("smear", "blood", "leukemia"), ("auer",))),
    ("microscopy", r"\bcilindri\s+ematici\b|\bred\s+blood\s+cell\s+cast", "red blood cell cast urine", "Urinary cast", (("urine", "sediment", "cast"), ("cast", "rbc", "red blood cell"))),
)


@dataclass
class OpenAccessMedia:
    source_name: str
    image_url: str
    source_page_url: str
    local_path: str
    license_name: str
    author: str
    modality: str
    query: str
    caption_neutral: str
    alt_text: str
    original_title: str = ""
    score: float = 0.0
    view_tag: str = ""
    view_label: str = ""
    pmcid: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_VIEW_LABELS_IT: dict[str, str] = {
    "frontal": "Proiezione frontale (PA/AP)",
    "lateral": "Proiezione latero-laterale (LL)",
    "decubitus": "Proiezione in decubito / obliqua",
    "axial": "Sezione assiale",
    "coronal": "Sezione coronale",
    "sagittal": "Sezione sagittale",
    "dwi": "Sequenza DWI",
    "flair": "Sequenza FLAIR",
    "t1": "Sequenza T1",
    "t2": "Sequenza T2",
    "longitudinal": "Scansione longitudinale",
    "transverse": "Scansione trasversale",
    "doppler": "Color-Doppler",
    "view_1": "Vista 1",
    "view_2": "Vista 2",
}

_VIEW_LABELS_EN: dict[str, str] = {
    "frontal": "Frontal view (PA/AP)",
    "lateral": "Lateral view",
    "decubitus": "Decubitus / oblique view",
    "axial": "Axial slice",
    "coronal": "Coronal slice",
    "sagittal": "Sagittal slice",
    "dwi": "DWI sequence",
    "flair": "FLAIR sequence",
    "t1": "T1-weighted",
    "t2": "T2-weighted",
    "longitudinal": "Longitudinal view",
    "transverse": "Transverse view",
    "doppler": "Color Doppler",
    "view_1": "View 1",
    "view_2": "View 2",
}

_VIEW_LABELS_ES: dict[str, str] = {
    "frontal": "Proyección frontal (PA/AP)",
    "lateral": "Proyección lateral",
    "decubitus": "Proyección en decúbito / oblicua",
    "axial": "Corte axial",
    "coronal": "Corte coronal",
    "sagittal": "Corte sagital",
    "dwi": "Secuencia DWI",
    "flair": "Secuencia FLAIR",
    "t1": "Ponderada en T1",
    "t2": "Ponderada en T2",
    "longitudinal": "Corte longitudinal",
    "transverse": "Corte transversal",
    "doppler": "Doppler color",
    "view_1": "Vista 1",
    "view_2": "Vista 2",
}

_VIEW_LABELS_FR: dict[str, str] = {
    "frontal": "Incidence de face (PA/AP)",
    "lateral": "Incidence de profil",
    "decubitus": "Incidence en décubitus / oblique",
    "axial": "Coupe axiale",
    "coronal": "Coupe coronale",
    "sagittal": "Coupe sagittale",
    "dwi": "Séquence DWI",
    "flair": "Séquence FLAIR",
    "t1": "Séquence T1",
    "t2": "Séquence T2",
    "longitudinal": "Coupe longitudinale",
    "transverse": "Coupe transversale",
    "doppler": "Doppler couleur",
    "view_1": "Vue 1",
    "view_2": "Vue 2",
}

_VIEW_LABELS_DE: dict[str, str] = {
    "frontal": "Frontale Aufnahme (PA/AP)",
    "lateral": "Seitliche Aufnahme",
    "decubitus": "Dekubitus- / Schrägaufnahme",
    "axial": "Axiale Schicht",
    "coronal": "Koronare Schicht",
    "sagittal": "Sagittale Schicht",
    "dwi": "DWI-Sequenz",
    "flair": "FLAIR-Sequenz",
    "t1": "T1-gewichtet",
    "t2": "T2-gewichtet",
    "longitudinal": "Längsschnitt",
    "transverse": "Querschnitt",
    "doppler": "Farbdoppler",
    "view_1": "Ansicht 1",
    "view_2": "Ansicht 2",
}

_VIEW_LABELS_BY_LANG: dict[str, dict[str, str]] = {
    "it": _VIEW_LABELS_IT,
    "en": _VIEW_LABELS_EN,
    "es": _VIEW_LABELS_ES,
    "fr": _VIEW_LABELS_FR,
    "de": _VIEW_LABELS_DE,
}

_PHYSICAL_SIGN_CAPTIONS_I18N: dict[str, dict[str, str]] = {
    "erythema nodosum": {"es": "Hallazgo cutáneo en extremidades inferiores", "fr": "Signe cutané des membres inférieurs", "de": "Hautbefund an den unteren Extremitäten"},
    "erythema migrans": {"es": "Lesión cutánea eritematosa anular", "fr": "Lésion cutanée érythémateuse annulaire", "de": "Ringförmige erythematöse Hautläsion"},
    "erythema multiforme": {"es": "Lesiones cutáneas en diana", "fr": "Lésions cutanées en cocarde", "de": "Kokardenförmige Hautläsionen"},
    "erysipelas": {"es": "Placa eritematosa delimitada", "fr": "Plaque érythémateuse bien limitée", "de": "Scharf begrenzte erythematöse Plaque"},
    "foot gangrene": {"es": "Lesión isquémico-necrótica acral", "fr": "Lésion ischémique-nécrotique acrale", "de": "Akrale ischämisch-nekrotische Läsion"},
    "herpes zoster": {"es": "Erupción vesicular agrupada", "fr": "Éruption vésiculeuse en bouquet", "de": "Gruppierter vesikulärer Ausschlag"},
    "malar rash": {"es": "Eritema facial malar", "fr": "Érythème facial malaire", "de": "Faziales Malarerythem"},
    "palpable purpura": {"es": "Lesiones purpúricas cutáneas", "fr": "Lésions purpuriques cutanées", "de": "Kutane Purpuraläsionen"},
    "psoriasis plaque": {"es": "Placas eritemato-descamativas", "fr": "Plaques érythémato-squameuses", "de": "Erythematosquamöse Plaques"},
    "urticaria hives": {"es": "Erupción habonosa cutánea", "fr": "Éruption urticarienne cutanée", "de": "Urtikarieller Quaddelausschlag"},
    "nail clubbing": {"es": "Hallazgo digital en extremidades", "fr": "Signe digital des extrémités", "de": "Digitaler Befund der Extremitäten"},
    "jaundice eye": {"es": "Coloración escleral ocular", "fr": "Coloration sclérale oculaire", "de": "Okuläre Skleralverfärbung"},
    "Kayser-Fleischer ring": {"es": "Anillo corneal periférico", "fr": "Anneau cornéen périphérique", "de": "Peripherer Hornhautring"},
    "Graves ophthalmopathy": {"es": "Hallazgo orbitario ocular", "fr": "Signe orbitaire oculaire", "de": "Orbitaler Augenbefund"},
    "xanthelasma": {"es": "Depósitos lipídicos palpebrales", "fr": "Dépôts lipidiques palpébraux", "de": "Lid-Lipidablagerungen"},
    "pitting edema": {"es": "Edema con fóvea en miembros inferiores", "fr": "Œdème déclive prenant le godet", "de": "Eindrückbares Unterschenkelödem"},
    "strawberry tongue": {"es": "Hallazgo lingual en cavidad oral", "fr": "Signe lingual de la cavité buccale", "de": "Zungenbefund der Mundhöhle"},
    "goiter neck": {"es": "Aumento de volumen cervical anterior", "fr": "Tuméfaction cervicale antérieure", "de": "Anteriore Halsschwellung"},
    "acanthosis nigricans": {"es": "Hiperpigmentación en pliegues cutáneos", "fr": "Hyperpigmentation des plis cutanés", "de": "Hyperpigmentierung der Hautfalten"},
    "bullous pemphigoid": {"es": "Lesiones cutáneas vesiculoampollosas", "fr": "Lésions cutanées vésiculo-bulleuses", "de": "Vesikulobullöse Hautläsionen"},
}


def _detect_view_tag(text: str, modality: str) -> str:
    low = str(text or "").lower()
    if modality == "xray":
        has_lat = bool(re.search(r"\b(?:lateral|latero[\s\-]?lateral|ll|side\s+view)\b", low))
        has_front = bool(re.search(r"\b(?:pa|ap|anteroposterior|postero[\s\-]?anterior|frontal|antero[\s\-]?posterior)\b", low))
        if has_lat and not has_front:
            return "lateral"
        if has_front and not has_lat:
            return "frontal"
        if re.search(r"\b(?:decubitus|oblique|obliqua)\b", low):
            return "decubitus"
        return ""
    if modality == "ct":
        has_cor = bool(re.search(r"\bcoronal", low))
        has_sag = bool(re.search(r"\bsagittal", low))
        has_ax = bool(re.search(r"\baxial|assial", low))
        hits = [t for t, f in (("coronal", has_cor), ("sagittal", has_sag), ("axial", has_ax)) if f]
        return hits[0] if len(hits) == 1 else ""
    if modality == "mri":
        hits = [
            t
            for t, rx in (
                ("dwi", r"\bdwi\b|diffusion"),
                ("flair", r"\bflair\b"),
                ("t1", r"\bt1[\s\-]?w|\bt1\b"),
                ("t2", r"\bt2[\s\-]?w|\bt2\b"),
            )
            if re.search(rx, low)
        ]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            return ""
        planes = [t for t, rx in (("sagittal", r"\bsagittal"), ("coronal", r"\bcoronal"), ("axial", r"\baxial|assial")) if re.search(rx, low)]
        return planes[0] if len(planes) == 1 else ""
    if modality == "ultrasound":
        if "doppler" in low:
            return "doppler"
        if re.search(r"\blongitudinal|parasternal", low):
            return "longitudinal"
        if re.search(r"\btransvers|apical|short[\s\-]?axis", low):
            return "transverse"
    return ""


def _detect_cand_view_tag(cand: dict[str, Any], modality: str) -> str:
    """Detect view tag from image title first (avoids cross-mention pollution in shared article descriptions)."""
    vt = _detect_view_tag(str(cand.get("title") or ""), modality)
    if vt:
        return vt
    return _detect_view_tag(str(cand.get("description") or ""), modality)


def _report_requests_multi_view(report: dict[str, Any], modality: str) -> tuple[bool, tuple[str, ...]]:
    """Detect if the clinical exam description implies two complementary views/projections."""
    if modality not in ("xray", "ct", "mri", "ultrasound"):
        return False, ()
    blob = " ".join(
        [
            str(report.get("titolo_esame") or ""),
            str(report.get("referto_descrittivo") or ""),
            " ".join(str(x) for x in ((report.get("dati_grafico") or {}).get("imaging_segni_chiave") or [])),
        ]
    ).lower()
    if modality == "xray":
        if re.search(
            r"\b(?:2|due)\s+proiezion|\b(?:2|two)\s+(?:views|projections)\b|"
            r"\b(?:pa|ap)\s*(?:e|and|/|\+)\s*(?:ll|lat\w*)|"
            r"antero[\s\-]?posteriore\s+e\s+latero[\s\-]?laterale|"
            r"postero[\s\-]?anteriore\s+e\s+latero[\s\-]?laterale|"
            r"frontal\s+(?:and|/|\+)\s*lateral|lateral\s+view|proiezione\s+later",
            blob,
        ):
            return True, ("frontal", "lateral")
    elif modality == "ct":
        if re.search(r"(?:assial\w*|axial)\s*(?:e|and|/|\+)\s*coronal\w*|multiplanar", blob):
            return True, ("axial", "coronal")
        if re.search(r"(?:assial\w*|axial)\s*(?:e|and|/|\+)\s*sagittal\w*", blob):
            return True, ("axial", "sagittal")
    elif modality == "mri":
        if re.search(r"\bflair\b.*\bdwi\b|\bdwi\b.*\bflair\b", blob):
            return True, ("flair", "dwi")
        if re.search(r"\bt1\b.*\bt2\b|\bt2\b.*\bt1\b", blob):
            return True, ("t1", "t2")
    elif modality == "ultrasound":
        if "doppler" in blob and re.search(r"\blongitudinal|transvers|b[\s\-]?mode", blob):
            return True, ("longitudinal", "doppler")
    return False, ()


def _format_view_label(view_tag: str, lang: str = "it") -> str:
    if not view_tag:
        return ""
    norm_l = str(lang or "en").strip().lower()[:2]
    tbl = _VIEW_LABELS_BY_LANG.get(norm_l, _VIEW_LABELS_EN)
    return tbl.get(view_tag, "")


def _is_complementary_pair(v1: str, v2: str, modality: str) -> bool:
    if not v1 or not v2 or v1 == v2:
        return False
    pairs = {
        "xray": {("frontal", "lateral"), ("frontal", "decubitus")},
        "ct": {("axial", "coronal"), ("axial", "sagittal"), ("coronal", "sagittal")},
        "mri": {("flair", "dwi"), ("t1", "t2"), ("axial", "sagittal"), ("axial", "coronal"), ("t1", "flair"), ("t2", "dwi")},
        "ultrasound": {("longitudinal", "transverse"), ("longitudinal", "doppler"), ("transverse", "doppler")},
    }
    allowed = pairs.get(modality, set())
    return (v1, v2) in allowed or (v2, v1) in allowed


def _stem_prefix(title: str) -> str:
    clean = re.sub(r"\.(?:jpg|jpeg|png|webp)$", "", str(title or "").lower())
    clean = re.sub(r"\b(?:pa|ap|ll|lateral|frontal|axial|coronal|sagittal|flair|dwi|t1|t2|view|projection|\d+)\b", " ", clean)
    toks = [t for t in re.findall(r"[a-z]{3,}", clean) if t not in ("chest", "xray", "image", "file")]
    return " ".join(toks[:3])


def _is_media_forbidden_for_report(report: dict[str, Any], modality: str) -> bool:
    """Block incompatible Open-Access media modalities on Laboratorio and Emogasanalisi reports."""
    if not modality or modality == "none":
        return False
    cat = str(report.get("categoria", "")).lower()
    tit = str(report.get("titolo_esame", "")).lower()
    blob = f"{cat} {tit}"
    # Never attach any image to a blood gas report
    if re.search(
        r"\b(?:ega|abg|vbg|cbg|egv|gsv|vbga|cbga|bga)\b|emogas|blood\s+gas|gasometr[ií]a|gaz\s+du\s+sang|blutgas",
        blob,
    ):
        return True
    # On Laboratorio reports, forbid imaging/ECG/clinical_photo modalities while preserving microscopy (smears/biopsies/histology)
    is_lab_cat = any(k in cat for k in ("lab", "ematochim", "biochim", "ematolog", "urin", "microbiolog", "sierolog"))
    if is_lab_cat and modality in ("xray", "ct", "mri", "ultrasound", "ecg", "clinical_photo"):
        return True
    return False


def _detect_report_modality(report: dict[str, Any]) -> str:
    cat = str(report.get("categoria", "")).lower()
    t_graf = str(report.get("tipo_grafico", "")).lower()
    tit = str(report.get("titolo_esame", "")).lower()
    desc = str(report.get("referto_descrittivo", "")).lower()
    if re.search(
        r"\b(?:ega|abg|vbg|cbg|egv|gsv|vbga|cbga|bga)\b|emogas|blood\s+gas|gasometr[ií]a|gaz\s+du\s+sang|blutgas",
        f"{tit} {cat}",
    ):
        return "none"
    if t_graf == "ecg" or cat == "ecg" or re.search(r"\b(?:ecg|ekg)\b|elettrocardio|[eé]lectrocardio|elektrokardio", tit):
        return "ecg"
    if re.search(r"\b(?:rm|rmn|mri|irm|mrt|mrcp|cprm)\b|risonanza|resonancia|magnetresonan", tit):
        return "mri"
    if re.search(r"\b(?:angio[\s\-]?tc|uro[\s\-]?tc|hrct|tc|tac|ct|ctpa|cta|tdm)\b|tomograf|tomograph|computertomograph", tit):
        return "ct"
    if re.search(r"\b(?:pocus|eco[\s\-]?fast|tte|tee)\b|ecograf|ecocardio|echocardio|[eé]chograph|doppler|ultrasound|sonograf|sonograph", tit):
        return "ultrasound"
    if re.search(r"\b(?:rx|cxr|x-ray|xray)\b|radiograf|radiograph|r[öo]ntgen|roentgen|ortopantomograf", tit):
        return "xray"
    if re.search(
        r"\b(?:striscio|blood\s+smear|peripheral\s+smear|biopsia|biopsy|istologic\w*|histolog\w*|citolog\w*|cytolog\w*"
        r"|sedimento\s+urinario|urine\s+sediment|bone\s+marrow|midollo\s+osseo|gram\s+stain|schistocit\w*|corpi\s+di\s+auer|cilindri\s+ematici)\b",
        tit,
    ):
        return "microscopy"
    if re.search(
        r"\b(?:coronarograf\w*|coronary\s+angiograph\w*|angiograf\w*|angiograph\w*|egds|gastroscop\w*|colonscop\w*|colonoscop\w*"
        r"|broncoscop\w*|bronchoscop\w*|endoscop\w*|ercp|pet|scintigraf\w*|scintigraph\w*|mammograf\w*|mammograph\w*"
        r"|spirometr\w*|pulmonary\s+function|elettromiograf\w*|electromyograph\w*|emg|eeg|elettroencefalograf\w*|electroencephalograph\w*"
        r"|polisonnograf\w*|polysomnograph\w*|holter|dexa|bone\s+densitometr\w*)\b",
        tit,
    ):
        return "none"
    if _has_positive_term(
        desc,
        r"\b(?:striscio|blood\s+smear|peripheral\s+smear|sedimento\s+urinario|urine\s+sediment|schistocit\w*|corpi\s+di\s+auer|cilindri\s+ematici|esame\s+istologico)\b",
    ):
        return "microscopy"
    if "imaging" in cat or t_graf == "imaging_card":
        return "xray"
    return "none"


def _deterministic_ecg_plan(report: dict[str, Any], lang: str = "it") -> dict[str, Any] | None:
    dati = report.get("dati_grafico") or {}
    exp = str(dati.get("ecg_pattern") or "").strip().lower()
    desc = str(report.get("referto_descrittivo") or "").lower()
    pat = ""
    if exp == "stemi" or any(k in desc for k in ("sopraslivellamento", "st elevation", "stemi")):
        pat = "stemi_anterior" if any(k in desc for k in ("anteriore", "anterosettale", "v1-v4", "v2-v4")) else (
            "stemi_lateral" if any(k in desc for k in ("laterale", "v5-v6")) else "stemi_inferior"
        )
    elif exp == "afib" or any(k in desc for k in ("fibrillazione atriale", "atrial fibrillation")):
        pat = "afib"
    elif any(k in desc for k in ("flutter atriale", "atrial flutter")):
        pat = "aflutter"
    elif exp == "hyperk" or any(k in desc for k in ("iperkaliemia", "t a tenda", "peaked t")):
        pat = "hyperk"
    elif "pericardit" in desc or "sottoslivellamento del pr" in desc:
        pat = "pericarditis"
    elif "blocco di branca sinistra" in desc or "lbbb" in desc:
        pat = "lbbb"
    elif "blocco di branca destra" in desc or "rbbb" in desc:
        pat = "rbbb"
    elif "tachicardia ventricolare" in desc:
        pat = "vt"
    elif "blocco atrioventricolare" in desc or "heart block" in desc:
        pat = "av_block"
    elif "s1q3t3" in desc:
        pat = "s1q3t3"
    elif exp == "lvh" or "ipertrofia ventricolare" in desc:
        pat = "lvh"
    elif exp == "ischemia" or any(k in desc for k in ("sottoslivellamento", "st depression", "t invertit")):
        pat = "ischemia"
    elif exp == "brady" or "bradicardia" in desc:
        pat = "brady"
    elif exp == "sinus_tachy" or "tachicardia sinusale" in desc:
        pat = "sinus_tachy"
    elif exp == "normal" or "ritmo sinusale" in desc:
        pat = "normal"

    if not pat or pat not in _ECG_QUERIES:
        return None
    q, wiki_hint, req = _ECG_QUERIES[pat]
    forb = ["diagram", "schematic", "cartoon", "placement", "electrode", "machine", "monitor", "anatomy", "biopsy"]
    return {
        "should_show_image": True,
        "modality": "ecg",
        "search_query_en": q,
        "wiki_hint": wiki_hint,
        "required_concepts": [list(g) for g in req],
        "forbidden_terms": forb,
        "clinical_subject_neutral": tr(
            lang,
            it="Tracciato ECG a 12 derivazioni",
            en="12-lead ECG tracing",
            es="Trazado ECG de 12 derivaciones",
            fr="Tracé ECG 12 dérivations",
            de="12-Kanal-EKG-Ableitung",
        ),
    }


def _deterministic_imaging_plan(report: dict[str, Any], modality: str, lang: str = "it") -> dict[str, Any] | None:
    tit = str(report.get("titolo_esame") or "")
    segni = " ".join(str(x) for x in ((report.get("dati_grafico") or {}).get("imaging_segni_chiave") or []))
    desc = str(report.get("referto_descrittivo") or "")
    full_txt = f"{segni}. {desc}"
    for r_mod, rx_pat, q_en, wiki_hint, req in _IMAGING_RULES:
        if r_mod != modality:
            continue
        if _has_positive_term(full_txt, rx_pat):
            forb = ["diagram", "schematic", "cartoon", "illustration", "biopsy", "histology"]
            if modality == "xray":
                forb.extend(["ct scan", "computed tomography", "mri", "ultrasound"])
            elif modality == "ct":
                forb.extend(["x-ray", "chest radiograph", "ultrasound"])
            return {
                "should_show_image": True,
                "modality": modality,
                "search_query_en": q_en,
                "wiki_hint": wiki_hint,
                "required_concepts": [list(g) for g in req],
                "forbidden_terms": forb,
                "clinical_subject_neutral": tit or tr(
                    lang,
                    it="Immagine diagnostica",
                    en="Diagnostic image",
                    es="Imagen diagnóstica",
                    fr="Image diagnostique",
                    de="Diagnostisches Bild",
                ),
            }
    return None


def _deterministic_eo_plan(text: str, lang: str = "it") -> dict[str, Any] | None:
    if not text or len(text.strip()) < 8:
        return None
    norm_l = str(lang or "en").strip().lower()[:2]
    for rx_pat, mod, q_en, wiki_hint, req, lbl_it, lbl_en in _PHYSICAL_SIGN_RULES:
        if _has_positive_term(text, rx_pat):
            if norm_l == "it":
                neutral_cap = lbl_it
            elif norm_l in ("es", "fr", "de"):
                neutral_cap = _PHYSICAL_SIGN_CAPTIONS_I18N.get(q_en, {}).get(norm_l, lbl_en)
            else:
                neutral_cap = lbl_en
            return {
                "should_show_image": True,
                "modality": mod,
                "search_query_en": q_en,
                "wiki_hint": wiki_hint,
                "required_concepts": [list(g) for g in req],
                "forbidden_terms": ["diagram", "schematic", "cartoon", "histology", "biopsy", "micrograph", "x-ray", "ct scan", "mri"],
                "clinical_subject_neutral": neutral_cap,
            }
    return None


class OpenAccessMediaProvider:
    MAX_CACHED_IMAGES = 80
    PATTERN_CACHE_TTL_SEC = 30 * 86400
    NEG_MEM_TTL_SEC = 1800

    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else MEDIA_CACHE_DIR
        self.images_dir = self.cache_dir / "images"
        self.queries_dir = self.cache_dir / "queries"
        self._lock = threading.RLock()
        self._commons_cooldown_until = 0.0
        self._commons_search_cooldown_until = 0.0
        self._thumb_cooldown_until = 0.0
        self._openi_cooldown_until = 0.0
        self._tls = threading.local()
        self._neg_mem_cache: dict[str, float] = {}
        self._session = HttpSession(default_headers={"User-Agent": USER_AGENT, "Accept": "application/json"})

    def close(self) -> None:
        self._session.close()

    def _reset_transient_error(self) -> None:
        self._tls.transient_error = False

    def _mark_transient_error(self) -> None:
        self._tls.transient_error = True

    def _had_transient_error(self) -> bool:
        return bool(getattr(self._tls, "transient_error", False))

    def _handle_http_error_status(self, resp: Any, source: str) -> None:
        status = int(getattr(resp, "status_code", 0) or 0)
        if status in (429, 503):
            cooldown = _parse_retry_after_sec(resp, default_sec=45.0)
            until = time.time() + cooldown
            with self._lock:
                if source == "openi":
                    self._openi_cooldown_until = max(self._openi_cooldown_until, until)
                elif source == "thumb":
                    self._thumb_cooldown_until = max(self._thumb_cooldown_until, until)
                elif source == "commons_search":
                    self._commons_search_cooldown_until = max(self._commons_search_cooldown_until, until)
                else:
                    self._commons_cooldown_until = max(self._commons_cooldown_until, until)
            self._mark_transient_error()
        elif status >= 500:
            self._mark_transient_error()

    def _save_image_bytes(self, image_url: str, data: bytes, *, min_bytes: int = 500) -> str | None:
        clean_url = str(image_url or "").strip()
        if not clean_url.startswith("https://"):
            return None
        if not data or len(data) < min_bytes or len(data) > _MAX_MEDIA_URI_BYTES:
            return None
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            ext = ".png"
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            ext = ".webp"
        elif data[:2] == b"\xff\xd8":
            ext = ".jpg"
        else:
            return None
        url_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:24]
        out_path = self.images_dir / f"{url_hash}{ext}"
        try:
            with self._lock:
                self._ensure_dirs()
                atomic_write_bytes(out_path, data)
            return str(out_path)
        except Exception:
            return None

    def _ensure_dirs(self) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.queries_dir.mkdir(parents=True, exist_ok=True)

    def get_cache_stats(self) -> dict[str, Any]:
        with self._lock:
            img_cnt = 0
            pat_cnt = 0
            try:
                if self.images_dir.is_dir():
                    img_cnt = sum(1 for p in self.images_dir.iterdir() if p.is_file())
            except OSError:
                img_cnt = 0
            try:
                if self.queries_dir.is_dir():
                    pat_cnt = sum(1 for p in self.queries_dir.glob("*.json") if p.is_file())
            except OSError:
                pat_cnt = 0
            sz = get_directory_size_bytes(self.cache_dir)
        return {
            "cached_images": img_cnt,
            "cached_patterns": pat_cnt,
            "cached_queries": pat_cnt,
            "size_bytes": sz,
            "size_human": format_bytes_human(sz),
        }

    def clear_local_cache(self) -> None:
        with self._lock:
            self._neg_mem_cache.clear()
            clear_data_uri_mem_cache()
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir, ignore_errors=True)

    def _resolve_local_image_path(self, raw_lp: str) -> Path | None:
        """Resolve a cached image path safely inside `self.images_dir`, supporting moved profiles."""
        if not raw_lp:
            return None
        try:
            base = self.images_dir.resolve()
            p = Path(raw_lp).resolve()
            if _path_is_relative_to(p, base) and p.is_file():
                return p
            # Portable fallback if user moved Anki profile / add-on folder
            alt = (self.images_dir / Path(raw_lp).name).resolve()
            if _path_is_relative_to(alt, base) and alt.is_file():
                return alt
        except Exception:
            pass
        return None

    def _prune_lru_images(self) -> None:
        """Keep disk cache bounded (LRU eviction above MAX_CACHED_IMAGES) and prune corrupt/expired/partial pattern JSONs."""
        with self._lock:
            now = time.time()
            try:
                if self.images_dir.is_dir():
                    files = [p for p in self.images_dir.iterdir() if p.is_file()]
                    if len(files) > self.MAX_CACHED_IMAGES:
                        files.sort(key=lambda p: p.stat().st_mtime)
                        for old_f in files[: len(files) - self.MAX_CACHED_IMAGES]:
                            try:
                                old_f.unlink(missing_ok=True)
                            except OSError:
                                pass
                if self.queries_dir.is_dir():
                    for qf in self.queries_dir.glob("*.json"):
                        try:
                            raw = json.loads(qf.read_text(encoding="utf-8"))
                            ts = float(raw.get("cached_at", 0.0)) if isinstance(raw, dict) else 0.0
                            items = raw.get("media_list") if isinstance(raw, dict) else None
                            if (
                                not isinstance(items, list)
                                or not items
                                or (now - ts) > self.PATTERN_CACHE_TTL_SEC
                                or not all(
                                    isinstance(m, dict) and self._resolve_local_image_path(str(m.get("local_path") or "")) is not None
                                    for m in items
                                )
                            ):
                                qf.unlink(missing_ok=True)
                        except Exception:
                            try:
                                qf.unlink(missing_ok=True)
                            except OSError:
                                pass
            except Exception as exc:
                log_exception("open_access_media._prune_lru_images", exc)

    def _cache_key(self, ns: str, text: str) -> str:
        norm = " ".join(str(text or "").lower().split())
        return hashlib.sha256(f"{ns}::{norm}".encode("utf-8")).hexdigest()[:24]

    def _load_cached_pattern(self, key: str) -> tuple[bool, list[dict[str, Any]]]:
        """Load reusable canonical pattern bundle (never caches empty misses on disk)."""
        with self._lock:
            neg_ts = self._neg_mem_cache.get(key)
            if neg_ts is not None and (time.time() - neg_ts) < self.NEG_MEM_TTL_SEC:
                return True, []
            p = self.queries_dir / f"{key}.json"
            if not p.is_file():
                return False, []
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                ts = float(raw.get("cached_at", 0.0))
                if (time.time() - ts) > self.PATTERN_CACHE_TTL_SEC:
                    p.unlink(missing_ok=True)
                    return False, []
                items = raw.get("media_list")
                if not isinstance(items, list):
                    single = raw.get("media")
                    items = [single] if isinstance(single, dict) else []
                if not items:
                    return False, []
                valid: list[dict[str, Any]] = []
                for m in items:
                    if not isinstance(m, dict):
                        return False, []
                    resolved_p = self._resolve_local_image_path(str(m.get("local_path") or ""))
                    if resolved_p is None:
                        # Any missing image in a multi-view pattern invalidates the stale bundle
                        p.unlink(missing_ok=True)
                        return False, []
                    try:
                        os.utime(resolved_p, None)
                    except OSError:
                        pass
                    m_copy = dict(m)
                    m_copy["local_path"] = str(resolved_p)
                    valid.append(m_copy)
                return True, valid
            except Exception:
                return False, []

    def _save_cached_pattern(self, key: str, media_list: list[dict[str, Any]]) -> None:
        """Persist ONLY positive reusable bundles to disk; keep bounded empty misses in memory only."""
        with self._lock:
            if not media_list:
                if len(self._neg_mem_cache) >= 256:
                    oldest_k = min(self._neg_mem_cache, key=lambda k: self._neg_mem_cache[k])
                    self._neg_mem_cache.pop(oldest_k, None)
                self._neg_mem_cache[key] = time.time()
                return
            try:
                self._ensure_dirs()
                p = self.queries_dir / f"{key}.json"
                atomic_write_text(
                    p,
                    json.dumps(
                        {"cached_at": time.time(), "media_list": media_list},
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
                self._prune_lru_images()
            except Exception as exc:
                log_exception("open_access_media._save_cached_pattern", exc)

    def _is_download_in_cooldown(self, url: str) -> bool:
        now = time.time()
        with self._lock:
            if "openi.nlm.nih.gov" in url:
                return now < self._openi_cooldown_until
            return now < self._thumb_cooldown_until

    def _download_image(self, image_url: str, timeout: float = 7.0, stop_event: Any = None) -> str | None:
        clean_url = str(image_url or "").strip()
        if not clean_url.startswith("https://"):
            return None
        if stop_event is not None and stop_event.is_set():
            return None
        url_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:24]
        with self._lock:
            self._ensure_dirs()
            for existing in self.images_dir.glob(f"{url_hash}.*"):
                if existing.is_file():
                    sz = existing.stat().st_size
                    if 1500 < sz <= _MAX_MEDIA_URI_BYTES:
                        try:
                            os.utime(existing, None)
                        except OSError:
                            pass
                        return str(existing)
        if self._is_download_in_cooldown(clean_url):
            self._mark_transient_error()
            return None
        try:
            get_kw: dict[str, Any] = {
                "timeout": timeout,
                "max_bytes": _MAX_MEDIA_URI_BYTES,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
                "headers": {"User-Agent": USER_AGENT, "Accept": "image/webp,image/png,image/jpeg,image/*,*/*;q=0.8"},
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            resp = self._session.get(clean_url, **get_kw)
            if resp.status_code != 200:
                self._handle_http_error_status(resp, "openi" if "openi.nlm.nih.gov" in clean_url else "thumb")
                return None
            return self._save_image_bytes(clean_url, resp.content, min_bytes=1500)
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._download_image", exc)
            self._mark_transient_error()
            return None

    def _parse_commons_pages(self, pages: list[dict[str, Any]], leads: set[str] | None = None) -> list[dict[str, Any]]:
        lead_set = {f.lower() for f in (leads or set())}
        results: list[dict[str, Any]] = []
        for pg in pages:
            infos = pg.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            if str(info.get("mediatype", "")).upper() != "BITMAP":
                continue
            if str(info.get("mime", "")).lower() not in ("image/jpeg", "image/png", "image/webp"):
                continue
            w, h = int(info.get("width") or 0), int(info.get("height") or 0)
            if w < 260 or h < 180 or not (0.35 <= w / max(h, 1) <= 4.2):
                continue
            ext = info.get("extmetadata") or {}
            lic = _strip_html((ext.get("LicenseShortName") or {}).get("value", ""))
            if not lic or _BLOCKED_LICENSE_RE.search(lic) or not _OPEN_LICENSE_RE.search(lic):
                continue
            raw_title = str(pg.get("title") or "").strip()
            title = raw_title.replace("File:", "").strip()
            obj_name = _strip_html((ext.get("ObjectName") or {}).get("value", ""))
            desc = _strip_html((ext.get("ImageDescription") or {}).get("value", ""))
            cats = _strip_html((ext.get("Categories") or {}).get("value", ""))
            author = _strip_html((ext.get("Artist") or {}).get("value", "")) or "Wikimedia Commons"
            img_url = str(info.get("thumburl") or info.get("url") or "").strip()
            if not img_url or _REJECT_VISUAL_RE.search(f"{title} {obj_name} {desc[:260]}"):
                continue
            results.append(
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": img_url,
                    "source_page_url": str(info.get("descriptionurl") or "").strip(),
                    "license_name": lic,
                    "author": author[:80],
                    "title": obj_name or title,
                    "description": desc[:380],
                    "meta_blob": f"{title} {obj_name} {desc} {cats}".lower(),
                    "width": w,
                    "height": h,
                    "is_wiki_lead": raw_title.lower() in lead_set or title.lower() in lead_set,
                }
            )
        return results

    def _fetch_commons_by_titles(
        self,
        titles: list[str],
        leads: set[str] | None = None,
        timeout: float = 5.5,
        stop_event: Any = None,
    ) -> list[dict[str, Any]]:
        clean = []
        for t in titles:
            s = str(t or "").strip()
            if s:
                s = s if s.startswith("File:") else f"File:{s}"
                if s not in clean:
                    clean.append(s)
        if not clean or (stop_event is not None and stop_event.is_set()):
            return []
        with self._lock:
            if time.time() < self._commons_cooldown_until:
                self._mark_transient_error()
                return []
        try:
            get_kw: dict[str, Any] = {
                "params": {
                    "action": "query", "format": "json", "formatversion": "2",
                    "titles": "|".join(clean[:14]), "prop": "imageinfo",
                    "iiprop": "url|size|mime|mediatype|extmetadata", "iiurlwidth": "860",
                },
                "timeout": timeout,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            r = self._session.get(COMMONS_API_URL, **get_kw)
            if r.status_code != 200:
                self._handle_http_error_status(r, "commons")
                return []
            return self._parse_commons_pages((r.json().get("query") or {}).get("pages") or [], leads=leads)
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._fetch_commons_by_titles", exc)
            self._mark_transient_error()
            return []

    def _resolve_wikipedia_title(
        self,
        query: str,
        timeout: float = 3.5,
        stop_event: Any = None,
    ) -> str:
        noise = {
            "chest", "x-ray", "xray", "ray", "radiograph", "radiography", "12", "lead", "leads",
            "ecg", "ekg", "electrocardiogram", "electrocardiography", "ct", "cta", "ctpa",
            "angiography", "angiogram", "mri", "dwi", "flair", "ultrasound", "echocardiogram",
            "echocardiography", "doppler", "clinical", "photo", "photograph", "photography",
            "blood", "smear", "peripheral", "microscopy", "view", "views", "frontal", "lateral",
            "axial", "coronal", "sagittal", "right", "left", "lower", "upper", "lobe",
        }
        toks = [t for t in re.findall(r"[A-Za-z0-9\-]{2,}", str(query or "")) if t.lower() not in noise]
        cleaned = " ".join(toks[:6]).strip()
        if len(cleaned) < 3 or (stop_event is not None and stop_event.is_set()):
            return ""
        try:
            get_kw: dict[str, Any] = {
                "params": {
                    "action": "query", "format": "json", "formatversion": "2",
                    "list": "search", "srsearch": cleaned, "srlimit": "3",
                },
                "timeout": timeout,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            r = self._session.get(ENWIKI_API_URL, **get_kw)
            if r.status_code != 200:
                self._handle_http_error_status(r, "wiki")
                return ""
            hits = ((r.json().get("query") or {}).get("search") or [])
            for hit in hits:
                title = str((hit or {}).get("title") or "").strip()
                if title and not title.startswith("List of ") and "(disambiguation)" not in title.lower():
                    return title
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._resolve_wikipedia_title", exc)
            self._mark_transient_error()
        return ""

    def _search_wikipedia_images(
        self,
        wiki_title: str,
        modality: str = "",
        timeout: float = 5.0,
        stop_event: Any = None,
        *,
        fallback_query: str = "",
    ) -> list[dict[str, Any]]:
        clean_t = " ".join(str(wiki_title or "").split()).strip()
        if stop_event is not None and stop_event.is_set():
            return []
        with self._lock:
            if time.time() < self._commons_cooldown_until:
                self._mark_transient_error()
                return []
        if not clean_t and fallback_query:
            clean_t = self._resolve_wikipedia_title(fallback_query, timeout=min(timeout, 3.0), stop_event=stop_event)
        if not clean_t or (stop_event is not None and stop_event.is_set()):
            return []
        try:
            get_kw: dict[str, Any] = {
                "params": {
                    "action": "query", "format": "json", "formatversion": "2",
                    "titles": clean_t, "redirects": "1",
                    "prop": "pageimages|images", "piprop": "name", "imlimit": "80",
                },
                "timeout": timeout,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            r = self._session.get(ENWIKI_API_URL, **get_kw)
            if r.status_code != 200:
                self._handle_http_error_status(r, "wiki")
                return []
            pages = [pg for pg in ((r.json().get("query") or {}).get("pages") or []) if not pg.get("missing")]
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._search_wikipedia_images", exc)
            self._mark_transient_error()
            return []

        files: list[str] = []
        leads: set[str] = set()
        for pg in pages:
            pi = str(pg.get("pageimage") or "").strip()
            if pi and pi.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and not _REJECT_VISUAL_RE.search(pi):
                f_lead = f"File:{pi}"
                leads.update({f_lead, pi})
                if f_lead not in files:
                    files.append(f_lead)
            for im in pg.get("images") or []:
                t = str(im.get("title") or "").strip()
                tl = t.lower()
                if tl.endswith((".jpg", ".jpeg", ".png", ".webp")) and not any(b in tl for b in ("commons-logo", "wiki", "symbol", "ambox")) and not _REJECT_VISUAL_RE.search(t):
                    if t not in files:
                        files.append(t)
        return self._fetch_commons_by_titles(files[:14], leads=leads, timeout=timeout, stop_event=stop_event)

    def _search_commons(
        self,
        query: str,
        limit: int = 8,
        timeout: float = 5.0,
        stop_event: Any = None,
    ) -> list[dict[str, Any]]:
        if not query.strip() or (stop_event is not None and stop_event.is_set()):
            return []
        with self._lock:
            if time.time() < max(self._commons_cooldown_until, self._commons_search_cooldown_until):
                self._mark_transient_error()
                return []
        try:
            get_kw: dict[str, Any] = {
                "params": {
                    "action": "query", "format": "json", "formatversion": "2",
                    "generator": "search", "gsrnamespace": "6", "gsrsearch": query.strip(),
                    "gsrlimit": str(limit), "prop": "imageinfo",
                    "iiprop": "url|size|mime|mediatype|extmetadata", "iiurlwidth": "860",
                },
                "timeout": timeout,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            r = self._session.get(COMMONS_API_URL, **get_kw)
            if r.status_code != 200:
                self._handle_http_error_status(r, "commons")
                return []
            payload = r.json()
            err_code = str((payload.get("error") or {}).get("code") or "").lower()
            if any(k in err_code for k in ("too-busy", "maxlag", "ratelimit")):
                with self._lock:
                    self._commons_search_cooldown_until = max(self._commons_search_cooldown_until, time.time() + 45.0)
                self._mark_transient_error()
                return []
            return self._parse_commons_pages((payload.get("query") or {}).get("pages") or [])
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._search_commons", exc)
            self._mark_transient_error()
            return []

    def _search_openi(
        self,
        query: str,
        modality: str = "",
        limit: int = 5,
        timeout: float = 6.0,
        stop_event: Any = None,
    ) -> list[dict[str, Any]]:
        if not query.strip() or (stop_event is not None and stop_event.is_set()):
            return []
        with self._lock:
            if time.time() < self._openi_cooldown_until:
                self._mark_transient_error()
                return []
        it_map = {"xray": "x", "ct": "c", "mri": "m", "ultrasound": "u", "clinical_photo": "ph", "microscopy": "mc"}
        params: dict[str, Any] = {"query": query.strip(), "m": 1, "n": limit, "coll": "pmc"}
        if modality in it_map:
            params["it"] = it_map[modality]
        try:
            get_kw: dict[str, Any] = {
                "params": params,
                "timeout": timeout,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            r = self._session.get(OPENI_API_URL, **get_kw)
            if r.status_code != 200:
                self._handle_http_error_status(r, "openi")
                return []
            if hasattr(r, "get_header"):
                ct = str(r.get_header("content-type", "") or "").lower()
            else:
                hdrs = getattr(r, "headers", None) or {}
                ct = next((str(v).lower() for k, v in hdrs.items() if str(k).lower() == "content-type"), "")
            raw_prefix = (getattr(r, "content", b"") or b"").lstrip()[:16]
            if "html" in ct or raw_prefix.startswith(b"<"):
                with self._lock:
                    self._openi_cooldown_until = max(self._openi_cooldown_until, time.time() + 180.0)
                self._mark_transient_error()
                return []
            try:
                payload = r.json()
            except (json.JSONDecodeError, ValueError):
                with self._lock:
                    self._openi_cooldown_until = max(self._openi_cooldown_until, time.time() + 120.0)
                self._mark_transient_error()
                return []
            items = (payload or {}).get("list") or [] if isinstance(payload, dict) else []
        except Exception as exc:
            if not (isinstance(exc, HttpConnectionError) and stop_event is not None and stop_event.is_set()):
                log_exception("open_access_media._search_openi", exc)
            self._mark_transient_error()
            return []

        results: list[dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            raw_img = str(it.get("imgLarge") or it.get("image_url") or it.get("imgThumbLarge") or "").strip()
            if not raw_img or raw_img.startswith("//"):
                continue
            img_url = urljoin(OPENI_BASE_URL, raw_img) if raw_img.startswith("/") else raw_img
            if not img_url.startswith("https://"):
                continue
            lic_raw = str(it.get("licenseText") or it.get("ccLicense") or "CC BY (PMC Open Access)").strip()
            if _BLOCKED_LICENSE_RE.search(lic_raw):
                continue
            title = _strip_html(str(it.get("title") or ""))
            img_obj = it.get("img") if isinstance(it.get("img"), dict) else (it.get("image") if isinstance(it.get("image"), dict) else {})
            caption = _strip_html(str(img_obj.get("caption") or it.get("caption") or ""))
            if _REJECT_VISUAL_RE.search(f"{title} {caption[:320]}"):
                continue
            raw_pmc = str(it.get("pmcid") or "").strip()
            pmcid = (raw_pmc if raw_pmc.upper().startswith("PMC") else f"PMC{raw_pmc}") if raw_pmc else ""
            pmc_url = str(it.get("pmc_url") or "").strip()
            source_page_url = (
                pmc_url
                if pmc_url.startswith("https://")
                else (f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else OPENI_BASE_URL)
            )
            results.append(
                {
                    "source_name": "NIH Open-i (PMC)",
                    "image_url": img_url,
                    "source_page_url": source_page_url,
                    "license_name": lic_raw[:40] or "CC BY",
                    "author": "PMC Open Access",
                    "title": title[:160],
                    "description": caption[:380],
                    "meta_blob": f"{title} {caption}".lower(),
                    "width": 512,
                    "height": 512,
                    "is_wiki_lead": False,
                    "pmcid": pmcid,
                }
            )
        return results

    @staticmethod
    def score_candidate(
        cand: dict[str, Any],
        req_concepts: list[list[str]],
        forb: list[str],
        modality: str,
        *,
        expected_side: str = "",
        expected_territory: str = "",
    ) -> float:
        blob = str(cand.get("meta_blob") or "").lower().replace("_", " ")
        title_low = str(cand.get("title") or "").lower().replace("_", " ")
        head = f"{title_low} {str(cand.get('description') or '').lower()[:180].replace('_', ' ')}"
        if not blob:
            return -1.0
        for fb in forb:
            fl = str(fb or "").strip().lower()
            target_txt = title_low if fl in _CROSS_MODALITY_FORB_TOKENS else head
            if fl and re.search(rf"\b{re.escape(fl)}\b", target_txt):
                return -1.0
        if modality != "microscopy" and re.search(r"\bslide\b", head) and not re.search(r"\b(?:microscop\w*|histolog\w*|smear\w*|stain\w*|biops\w*|glass)\b", head):
            return -1.0
        if modality == "ecg" and not any(k in blob for k in ("ecg", "ekg", "electrocardiog", "12 lead", "12-lead")):
            return -1.0
        if modality == "xray" and not any(k in blob for k in ("x-ray", "xray", "radiograph", "cxr")):
            return -1.0
        if modality == "ct" and not (re.search(r"\b(?:ct|ctpa|cta)\b", blob) or "tomograph" in blob):
            return -1.0
        if modality == "mri" and not any(k in blob for k in ("mri", "magnetic resonance", "flair", "dwi")):
            return -1.0
        if modality == "ultrasound" and not (
            any(k in blob for k in ("ultrasound", "sonograph", "echocardiog", "doppler", "ecograf"))
            or re.search(r"\b(?:us|echo|pocus|tte|tee)\b", blob)
        ):
            return -1.0
        if modality == "microscopy" and not any(
            k in blob
            for k in (
                "microscop", "histolog", "smear", "stain", "biops", "cytolog",
                "hematoxylin", "h&e", "giemsa", "gram", "sediment", "blood film",
                "peripheral blood", "patholog",
            )
        ):
            return -1.0

        # Reject explicit contralateral or contradictory ECG territory images
        if expected_side == "right" and re.search(r"\bleft\b", head) and not re.search(r"\b(?:right|bilateral)\b", head):
            return -1.0
        if expected_side == "left" and re.search(r"\bright\b", head) and not re.search(r"\b(?:left|bilateral)\b", head):
            return -1.0
        if modality == "ecg" and expected_territory:
            if expected_territory == "inferior" and re.search(r"\banterior\b", head) and not re.search(r"\binferior\b", head):
                return -1.0
            if expected_territory == "anterior" and re.search(r"\binferior\b", head) and not re.search(r"\banterior\b", head):
                return -1.0

        bonus = 0.0

        def _stem_matches(stem: str, text: str) -> bool:
            if len(stem) <= 3:
                return bool(re.search(rf"\b{re.escape(stem)}\b", text))
            return stem in text

        for grp in req_concepts:
            stems = [s.strip().lower() for s in grp if str(s).strip()]
            if stems:
                if any(_stem_matches(st, blob) for st in stems):
                    if any(_stem_matches(st, title_low) for st in stems):
                        bonus += 12.0
                else:
                    return -1.0
        score = 50.0 + bonus
        if cand.get("is_wiki_lead"):
            score += 14.0
        if "heilman" in str(cand.get("author") or "").lower():
            score += 8.0
        return score

    def _download_image_bytes_for_vision(
        self,
        url: str,
        timeout: float = 5.0,
        stop_event: Any = None,
    ) -> tuple[str, bytes, str] | None:
        """Fetch image bytes in-memory for Vision reranking (does not pollute 80-image disk LRU with rejected spoilers)."""
        clean_url = str(url or "").strip()
        if not clean_url.startswith("https://"):
            return None
        if stop_event is not None and stop_event.is_set():
            return None
        if self._is_download_in_cooldown(clean_url):
            self._mark_transient_error()
            return None
        try:
            get_kw: dict[str, Any] = {
                "timeout": max(1.0, float(timeout)),
                "max_bytes": 1_500_000,
                "require_https": True,
                "allowed_hosts": MEDIA_ALLOWED_HOSTS,
                "headers": {"User-Agent": USER_AGENT, "Accept": "image/webp,image/png,image/jpeg,image/*,*/*;q=0.8"},
            }
            if stop_event is not None:
                get_kw["stop_event"] = stop_event
            resp = self._session.get(clean_url, **get_kw)
            if resp.status_code != 200:
                self._handle_http_error_status(resp, "openi" if "openi.nlm.nih.gov" in clean_url else "thumb")
                return None
            data = resp.content
            if not data or len(data) < 500 or len(data) > 1_500_000:
                return None
            if data[:8] == b"\x89PNG\r\n\x1a\n":
                mime = "image/png"
            elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
                mime = "image/webp"
            elif data[:2] == b"\xff\xd8":
                mime = "image/jpeg"
            else:
                return None
            return mime, data, ""
        except Exception as exc:
            if not (stop_event is not None and stop_event.is_set()):
                self._mark_transient_error()
                log_exception("open_access_media._download_image_bytes_for_vision", exc)
            return None
        finally:
            self._session.close_current_thread_session()

    def _vision_rerank_candidates(
        self,
        llm_client: Any,
        llm_model: str,
        scored: list[tuple[float, dict[str, Any]]],
        modality: str,
        exam_title: str,
        pathology_hint: str,
        wants_multi: bool,
        desired_views: tuple[str, ...],
        lang: str = "it",
        stop_event: Any = None,
        deadline: float | None = None,
        prefetched_bytes: dict[str, bytes] | None = None,
        report_context: str = "",
        secret_diagnosis: str = "",
        expected_side: str = "",
        expected_territory: str = "",
    ) -> tuple[bool, list[tuple[float, dict[str, Any], str]], set[str]]:
        """
        Multimodal Vision Reranking via Gemini Flash-Lite on up to 4 stratified thumbnails:
        - Rejects images with diagnostic text spoilers, arrows/circles, schematics, low quality, or wrong pathology.
        - Enforces complementary views on multi-projection pairs and honors `stop_event` / `deadline`.
        Returns `(vision_used, picked_list, rejected_urls)`.
        """
        if llm_client is None or not hasattr(llm_client, "chat_vision_json") or not scored:
            return False, [], set()
        if not getattr(llm_client, "has_gemini_key", False):
            return False, [], set()
        if stop_event is not None and stop_event.is_set():
            return False, [], set()
        if deadline is not None and (deadline - time.monotonic()) < 4.5:
            return False, [], set()

        # Stratify pool by desired_views so a 2nd projection is never starved out by 4 top-scoring frontal views
        pool: list[tuple[float, dict[str, Any]]] = []
        pool_urls: set[str] = set()
        if wants_multi and desired_views:
            for dv in desired_views[:2]:
                added_dv = 0
                for sc, cand in scored[:12]:
                    u = str(cand.get("image_url") or "")
                    if u in pool_urls:
                        continue
                    if _detect_cand_view_tag(cand, modality) == dv:
                        pool.append((sc, cand))
                        pool_urls.add(u)
                        added_dv += 1
                        if added_dv >= 2 or len(pool) >= 4:
                            break
        for sc, cand in scored[:8]:
            if len(pool) >= 4:
                break
            u = str(cand.get("image_url") or "")
            if u not in pool_urls:
                pool.append((sc, cand))
                pool_urls.add(u)

        dl_timeout = 4.0 if deadline is None else min(4.0, max(1.2, (deadline - time.monotonic()) * 0.35))
        dl_deadline = time.monotonic() + dl_timeout + 0.5
        if deadline is not None:
            dl_deadline = min(dl_deadline, deadline)
        def _dl_worker(url: str) -> tuple[tuple[str, bytes, str] | None, bool]:
            self._reset_transient_error()
            res = self._download_image_bytes_for_vision(url, dl_timeout, stop_event)
            return res, self._had_transient_error()

        downloaded: list[tuple[int, float, dict[str, Any], str, bytes]] = []
        ex = ThreadPoolExecutor(max_workers=min(4, len(pool)))
        try:
            futs = {
                ex.submit(_dl_worker, str(cand.get("image_url") or "")): (idx, sc, cand)
                for idx, (sc, cand) in enumerate(pool)
            }
            pending = set(futs.keys())
            while pending:
                if stop_event is not None and stop_event.is_set():
                    break
                if time.monotonic() > dl_deadline:
                    if not (stop_event is not None and stop_event.is_set()):
                        self._mark_transient_error()
                    break
                done, pending = futures_wait(pending, timeout=0.15)
                for fut in done:
                    idx, sc, cand = futs[fut]
                    try:
                        res_dl, worker_err = fut.result()
                    except Exception:
                        res_dl, worker_err = None, True
                    if worker_err:
                        self._mark_transient_error()
                    if res_dl is not None:
                        mime, raw_b, _lp = res_dl
                        downloaded.append((idx, sc, cand, mime, raw_b))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if not downloaded or (stop_event is not None and stop_event.is_set()):
            return False, [], set()
        if deadline is not None and (deadline - time.monotonic()) < 3.0:
            return False, [], set()
        downloaded.sort(key=lambda x: x[0])

        vision_model = (
            llm_client.resolve_fast_vision_model(llm_model)
            if hasattr(llm_client, "resolve_fast_vision_model")
            else llm_model
        )
        schema = {
            "type": "OBJECT",
            "properties": {
                "selected": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "index": {"type": "INTEGER"},
                            "view_tag": {"type": "STRING"},
                            "matches_pathology": {"type": "BOOLEAN"},
                            "has_spoiler_or_arrows": {"type": "BOOLEAN"},
                        },
                        "required": ["index", "view_tag", "matches_pathology", "has_spoiler_or_arrows"],
                    },
                }
            },
            "required": ["selected"],
        }
        cand_meta_lines = []
        vision_images: list[tuple[str, bytes]] = []
        for local_i, (_orig_i, _sc, cand, mime, raw_b) in enumerate(downloaded):
            vt_hint = _detect_cand_view_tag(cand, modality)
            cand_meta_lines.append(
                f"#{local_i}: title={str(cand.get('title') or '')[:80]} | hint={vt_hint or 'unknown'}"
            )
            vision_images.append((mime, raw_b))

        max_pick = 2 if (wants_multi or modality in ("xray", "ct", "mri", "ultrasound")) else 1
        views_hint = ", ".join(desired_views) if desired_views else "best complementary views if available"
        vision_timeout = 12 if deadline is None else max(3, min(12, int(deadline - time.monotonic() - 1.0)))
        sys_p = (
            "You are a strict board-exam medical imaging curator evaluating candidate thumbnails for a clinical MCQ. "
            "Inspect EACH candidate image visually:\n"
            "1. REJECT (do not include, or set has_spoiler_or_arrows=true / matches_pathology=false) any image containing "
            "arrows, circled findings, text diagnosis labels/spoilers (especially any label naming the answer/diagnosis), "
            "cartoon diagrams/schematics, blurry/unusable crops, contradictory laterality/anatomical territory, "
            "or an unrelated pathology/modality.\n"
            "2. Pick at most 1 clean diagnostic image, OR 2 clean images ONLY if they clearly show genuinely complementary "
            "projections/views of the SAME condition (e.g., frontal PA/AP + lateral X-ray, axial + coronal CT, FLAIR + DWI MRI). "
            "Never pick two redundant identical views.\n"
            "3. Set view_tag to one of: frontal, lateral, decubitus, axial, coronal, sagittal, flair, dwi, t1, t2, longitudinal, transverse, doppler, or empty string."
        )
        ctx_extra: list[str] = []
        if report_context and str(report_context).strip():
            ctx_extra.append(f"Clinical report context: {' '.join(str(report_context).split())[:260]}")
        if expected_side:
            ctx_extra.append(f"Expected laterality: {expected_side} (REJECT contradictory contralateral images)")
        if expected_territory:
            ctx_extra.append(f"Expected anatomical/ECG territory: {expected_territory} (REJECT contradictory territory)")
        if secret_diagnosis and str(secret_diagnosis).strip():
            ctx_extra.append(f"Forbidden spoiler label(s) to reject if printed on image: {str(secret_diagnosis)[:160]}")
        ctx_block = ("\n" + "\n".join(ctx_extra)) if ctx_extra else ""
        usr_p = (
            f"Target exam: {exam_title} (modality: {modality})\n"
            f"Target pathology/finding: {pathology_hint or exam_title}\n"
            f"Desired views (max {max_pick}): {views_hint}{ctx_block}\n"
            "Candidates:\n" + "\n".join(cand_meta_lines)
        )
        try:
            vision_kw: dict[str, Any] = {
                "model": vision_model,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "images": vision_images,
                "response_schema": schema,
                "temperature": 0.0,
                "timeout": vision_timeout,
            }
            if stop_event is not None:
                vision_kw["stop_event"] = stop_event
            try:
                res = llm_client.chat_vision_json(**vision_kw)
            except LLMRequestCancelledError:
                raise
            except Exception as first_exc:
                can_retry_404 = (
                    "404" in str(first_exc)
                    and llm_model
                    and vision_model != llm_model
                    and (stop_event is None or not stop_event.is_set())
                    and (deadline is None or (deadline - time.monotonic()) >= 3.0)
                )
                if not can_retry_404:
                    raise
                rem_t = 12 if deadline is None else max(3, min(12, int(deadline - time.monotonic() - 1.0)))
                retry_kw = dict(vision_kw)
                retry_kw["model"] = llm_model
                retry_kw["timeout"] = rem_t
                res = llm_client.chat_vision_json(**retry_kw)
            if not isinstance(res, dict) or "selected" not in res or not isinstance(res["selected"], list):
                return False, [], set()
            picked: list[tuple[float, dict[str, Any], str]] = []
            used_idx: set[int] = set()
            for item in res["selected"]:
                if not isinstance(item, dict):
                    continue
                if item.get("has_spoiler_or_arrows") is True or item.get("matches_pathology") is False:
                    continue
                try:
                    li = int(item.get("index", -1))
                except (ValueError, TypeError):
                    continue
                if 0 <= li < len(downloaded) and li not in used_idx:
                    used_idx.add(li)
                    _oi, sc, cand, _m, raw_b = downloaded[li]
                    raw_vt = str(item.get("view_tag") or "").strip().lower()
                    if raw_vt in ("pa", "ap", "front", "anteroposterior", "posteroanterior"):
                        raw_vt = "frontal"
                    elif raw_vt in ("ll", "lat", "side"):
                        raw_vt = "lateral"
                    vt = raw_vt if raw_vt in _VIEW_LABELS_EN else _detect_cand_view_tag(cand, modality)
                    if picked:
                        first_c, first_vt = picked[0][1], picked[0][2]
                        same_pmc = bool(first_c.get("pmcid") and first_c.get("pmcid") == cand.get("pmcid") and (not first_vt or not vt or first_vt != vt))
                        if not same_pmc and not _is_complementary_pair(first_vt, vt, modality):
                            continue
                    picked.append((sc, cand, vt))
                    if prefetched_bytes is not None:
                        u_cand = str(cand.get("image_url") or "")
                        if u_cand:
                            prefetched_bytes[u_cand] = raw_b
                if len(picked) >= max_pick:
                    break
            inspected_urls = {str(d[2].get("image_url") or "") for d in downloaded}
            approved_urls = {str(p[1].get("image_url") or "") for p in picked}
            rejected_urls = inspected_urls - approved_urls
            return True, picked, rejected_urls
        except LLMRequestCancelledError:
            raise
        except Exception as exc:
            log_exception("open_access_media._vision_rerank_candidates", exc)
            return False, [], set()

    def _select_candidates_for_exam(
        self,
        scored: list[tuple[float, dict[str, Any]]],
        modality: str,
        wants_multi: bool,
        desired_views: tuple[str, ...],
        lang: str,
        llm_client: Any = None,
        llm_model: str = "",
        exam_title: str = "",
        pathology_hint: str = "",
        stop_event: Any = None,
        deadline: float | None = None,
        prefetched_bytes: dict[str, bytes] | None = None,
        vision_used_out: list[bool] | None = None,
        report_context: str = "",
        secret_diagnosis: str = "",
        expected_side: str = "",
        expected_territory: str = "",
    ) -> tuple[list[tuple[float, dict[str, Any], str]], set[str]]:
        """
        Select 1 primary image OR 2 complementary projections/views of the same exam:
        1. Prefer Gemini Flash-Lite Multimodal Vision Reranking on up to 4 stratified thumbnails.
        2. When Vision was requested (live LLM client with Gemini key) and failed/timed out, fail closed
           (return empty + mark transient error) so unverified spoiler/arrow images are NEVER emitted or cached for 30 days.
        3. When Vision is not configured (`llm_client is None`), fall back deterministically to PMC same-case pairing or complementary view tags.
        Returns `(chosen, vision_rejected_urls)`.
        """
        if not scored:
            return [], set()

        vision_requested = bool(
            llm_client is not None
            and llm_model
            and hasattr(llm_client, "chat_vision_json")
            and getattr(llm_client, "has_gemini_key", False)
        )
        if vision_requested:
            vision_used, vision_picked, vision_rejected = self._vision_rerank_candidates(
                llm_client=llm_client,
                llm_model=llm_model,
                scored=scored,
                modality=modality,
                exam_title=exam_title,
                pathology_hint=pathology_hint,
                wants_multi=wants_multi,
                desired_views=desired_views,
                lang=lang,
                stop_event=stop_event,
                deadline=deadline,
                prefetched_bytes=prefetched_bytes,
                report_context=report_context,
                secret_diagnosis=secret_diagnosis,
                expected_side=expected_side,
                expected_territory=expected_territory,
            )
            if vision_used:
                if vision_used_out is not None:
                    vision_used_out.append(True)
                return vision_picked, vision_rejected
            # Fail closed: do not emit or cache unverified metadata-only fallback images when Vision verification failed/timed out
            self._mark_transient_error()
            return [], set()

        if modality not in ("xray", "ct", "mri", "ultrasound") or len(scored) == 1:
            sc0, c0 = scored[0]
            vt0 = _detect_cand_view_tag(c0, modality)
            return [(sc0, c0, vt0)], set()

        annotated: list[tuple[float, dict[str, Any], str]] = []
        for sc, cand in scored[:10]:
            vt = _detect_cand_view_tag(cand, modality)
            annotated.append((sc, cand, vt))

        sc1, c1, v1 = annotated[0]

        # 1. Highest-confidence pair: same PMC article (same real patient!) with distinct/complementary view
        pmc1 = str(c1.get("pmcid") or "").strip()
        if pmc1:
            for sc2, c2, v2 in annotated[1:]:
                if str(c2.get("pmcid") or "").strip() == pmc1 and c2.get("image_url") != c1.get("image_url"):
                    if not v1 or not v2 or v1 != v2:
                        return [(sc1, c1, v1 or "view_1"), (sc2, c2, v2 or "view_2")], set()

        # 2. Deterministic complementary projection pair (e.g., frontal + lateral RX, axial + coronal CT, FLAIR + DWI MRI)
        best_pair: tuple[tuple[float, dict[str, Any], str], tuple[float, dict[str, Any], str]] | None = None
        if desired_views and len(desired_views) >= 2:
            d1, d2 = desired_views[0], desired_views[1]
            m1 = next((x for x in annotated if x[2] == d1), None)
            m2 = next((x for x in annotated if x[2] == d2 and (m1 is None or x[1]["image_url"] != m1[1]["image_url"])), None)
            if m1 and m2:
                best_pair = (m1, m2)

        if best_pair is None:
            stem1 = _stem_prefix(str(c1.get("title") or ""))
            for sc2, c2, v2 in annotated[1:]:
                if c2.get("image_url") == c1.get("image_url"):
                    continue
                same_case_hint = bool(stem1 and stem1 == _stem_prefix(str(c2.get("title") or "")))
                if _is_complementary_pair(v1, v2, modality) and (wants_multi or same_case_hint or sc2 >= sc1 - 12.0):
                    best_pair = ((sc1, c1, v1), (sc2, c2, v2))
                    break

        if best_pair is not None:
            (a_sc, a_c, a_v), (b_sc, b_c, b_v) = best_pair
            return [(a_sc, a_c, a_v), (b_sc, b_c, b_v)], set()

        return [(sc1, c1, v1)], set()

    def _resolve_plan_multi(
        self,
        plan: dict[str, Any],
        *,
        secret_diagnosis: str = "",
        lang: str = "it",
        wants_multi: bool = False,
        desired_views: tuple[str, ...] = (),
        llm_client: Any = None,
        llm_model: str = "",
        exam_title: str = "",
        report_context: str = "",
        stop_event: Any = None,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        if not plan or not plan.get("should_show_image"):
            return []

        def _timed_out() -> bool:
            if stop_event is not None and stop_event.is_set():
                return True
            if deadline is not None and time.monotonic() > deadline:
                return True
            return False

        if _timed_out():
            return []

        modality = str(plan.get("modality") or "clinical_photo")
        q_main = str(plan.get("search_query_en") or "").strip()
        wiki_hint = str(plan.get("wiki_hint") or "").strip()
        req = list(plan.get("required_concepts") or [])
        forb = list(plan.get("forbidden_terms") or [])
        expected_side = str(plan.get("expected_side") or "").strip().lower()
        expected_territory = str(plan.get("expected_territory") or "").strip().lower()
        if not expected_side and not expected_territory:
            expected_side, expected_territory = _extract_expected_side_and_territory(q_main, report_context)
        base_neutral = _sanitize_spoiler_caption(str(plan.get("clinical_subject_neutral") or "Immagine clinica"), secret_diagnosis, lang=lang)

        def _rem(base: float) -> float:
            if deadline is None:
                return base
            return max(1.0, min(base, deadline - time.monotonic()))

        def _score_c(cand_obj: dict[str, Any]) -> float:
            return self.score_candidate(
                cand_obj,
                req,
                forb,
                modality,
                expected_side=expected_side,
                expected_territory=expected_territory,
            )

        cands: list[dict[str, Any]] = []
        if (wiki_hint or q_main) and not _timed_out():
            cands.extend(
                self._search_wikipedia_images(
                    wiki_hint,
                    modality=modality,
                    timeout=_rem(5.0),
                    stop_event=stop_event,
                    fallback_query=q_main,
                )
            )
        if not _timed_out() and (not any(_score_c(c) > 0 for c in cands) or wants_multi):
            c_timeout = _rem(5.0)
            o_timeout = _rem(6.0)

            def _run_commons() -> tuple[list[dict[str, Any]], bool]:
                self._reset_transient_error()
                try:
                    res = self._search_commons(q_main, limit=8, timeout=c_timeout, stop_event=stop_event)
                    return res, self._had_transient_error()
                finally:
                    self._session.close_current_thread_session()

            def _run_openi() -> tuple[list[dict[str, Any]], bool]:
                self._reset_transient_error()
                try:
                    res = self._search_openi(q_main, modality=modality, limit=6, timeout=o_timeout, stop_event=stop_event)
                    return res, self._had_transient_error()
                finally:
                    self._session.close_current_thread_session()

            pool = ThreadPoolExecutor(max_workers=2)
            try:
                f_commons = pool.submit(_run_commons)
                f_openi = pool.submit(_run_openi)
                pending = {f_commons, f_openi}
                while pending:
                    if _timed_out():
                        break
                    done, pending = futures_wait(pending, timeout=0.15)
                    for fut in done:
                        try:
                            res_list, worker_err = fut.result()
                            if res_list:
                                cands.extend(res_list)
                            if worker_err:
                                self._mark_transient_error()
                        except Exception as exc:
                            log_exception("open_access_media._resolve_plan_multi.parallel", exc)
                            self._mark_transient_error()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        # Targeted missing-view follow-up search across xray, ct, and mri when multi-view is requested
        if wants_multi and modality in ("xray", "ct", "mri") and desired_views and not _timed_out():
            present_tags = {
                _detect_cand_view_tag(c, modality)
                for c in cands
                if _score_c(c) > 0
            }
            for dv in desired_views:
                if _timed_out():
                    break
                if dv and dv not in present_tags:
                    kw_q = "PA" if dv == "frontal" else dv
                    cands.extend(self._search_commons(f"{q_main} {kw_q}", limit=5, timeout=_rem(4.5), stop_event=stop_event))
                    if not _timed_out():
                        cands.extend(self._search_openi(f"{q_main} {kw_q}", modality=modality, limit=4, timeout=_rem(4.0), stop_event=stop_event))

        if _timed_out():
            return []

        seen: set[str] = set()
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in cands:
            u = str(c.get("image_url") or "")
            if not u or u in seen:
                continue
            seen.add(u)
            sc = _score_c(c)
            if sc > 0:
                scored.append((sc, c))
        if not scored:
            primary_req = list(plan.get("primary_required_concepts") or [])
            vision_ok = bool(
                llm_client is not None
                and hasattr(llm_client, "chat_vision_json")
                and getattr(llm_client, "has_gemini_key", False)
            )
            if cands and primary_req and vision_ok:
                seen_rel: set[str] = set()
                for c in cands:
                    u = str(c.get("image_url") or "")
                    if not u or u in seen_rel:
                        continue
                    seen_rel.add(u)
                    sc = self.score_candidate(
                        c,
                        primary_req,
                        forb,
                        modality,
                        expected_side=expected_side,
                        expected_territory=expected_territory,
                    )
                    if sc > 0:
                        scored.append((max(1.0, sc - 15.0), c))
        if not scored:
            return []

        if _timed_out():
            return []
        scored.sort(key=lambda x: x[0], reverse=True)
        prefetched_bytes: dict[str, bytes] = {}
        vision_used_out: list[bool] = []
        chosen, vision_rejected_urls = self._select_candidates_for_exam(
            scored=scored,
            modality=modality,
            wants_multi=wants_multi,
            desired_views=desired_views,
            lang=lang,
            llm_client=llm_client,
            llm_model=llm_model,
            exam_title=exam_title or base_neutral,
            pathology_hint=q_main or secret_diagnosis,
            stop_event=stop_event,
            deadline=deadline,
            prefetched_bytes=prefetched_bytes,
            vision_used_out=vision_used_out,
            report_context=report_context,
            secret_diagnosis=secret_diagnosis,
            expected_side=expected_side,
            expected_territory=expected_territory,
        )
        vision_was_used = bool(vision_used_out)

        out: list[dict[str, Any]] = []
        tried_urls: set[str] = set(vision_rejected_urls) | {str(c.get("image_url") or "") for _, c, _ in chosen}
        emitted_urls: set[str] = set()
        for sc, cand, view_tag_or_lbl in chosen:
            if _timed_out():
                break
            cand_u = str(cand["image_url"])
            if cand_u in emitted_urls:
                continue
            tried_urls.add(cand_u)
            if cand_u in prefetched_bytes:
                lp = self._save_image_bytes(cand_u, prefetched_bytes[cand_u], min_bytes=500)
            else:
                lp = self._download_image(cand_u, timeout=_rem(6.0), stop_event=stop_event)
            chosen_sc, chosen_cand = sc, cand
            substituted = False
            # Fallback to next scored candidate ONLY when Vision reranking did not filter candidates
            if not lp and not vision_was_used:
                for alt_sc, alt_c in scored:
                    if _timed_out():
                        break
                    alt_u = str(alt_c.get("image_url") or "")
                    if not alt_u or alt_u in tried_urls or alt_u in emitted_urls:
                        continue
                    alt_vt = _detect_cand_view_tag(alt_c, modality)
                    if view_tag_or_lbl in _VIEW_LABELS_EN and alt_vt != view_tag_or_lbl:
                        continue
                    if out and not _is_complementary_pair(str(out[0].get("view_tag") or ""), alt_vt, modality):
                        continue
                    tried_urls.add(alt_u)
                    lp = self._download_image(alt_u, timeout=_rem(5.0), stop_event=stop_event)
                    if lp:
                        chosen_sc, chosen_cand = alt_sc, alt_c
                        substituted = True
                        break
            if not lp:
                continue
            emitted_urls.add(str(chosen_cand["image_url"]))
            v_tag = (
                _detect_cand_view_tag(chosen_cand, modality)
                if substituted
                else (view_tag_or_lbl if view_tag_or_lbl in _VIEW_LABELS_EN else _detect_cand_view_tag(chosen_cand, modality))
            )
            v_lbl_raw = _format_view_label(v_tag, lang) if v_tag else (view_tag_or_lbl if view_tag_or_lbl not in _VIEW_LABELS_EN else "")
            clean_vl = _sanitize_spoiler_caption(v_lbl_raw, secret_diagnosis, lang=lang)
            full_cap = f"{base_neutral} — {clean_vl}" if clean_vl and clean_vl.lower() not in base_neutral.lower() else base_neutral
            out.append(
                OpenAccessMedia(
                    source_name=str(chosen_cand["source_name"]),
                    image_url=str(chosen_cand["image_url"]),
                    source_page_url=str(chosen_cand["source_page_url"]),
                    local_path=lp,
                    license_name=str(chosen_cand["license_name"]),
                    author=str(chosen_cand["author"]),
                    modality=modality,
                    query=q_main,
                    caption_neutral=full_cap,
                    alt_text=f"{full_cap} ({chosen_cand['source_name']}, {chosen_cand['license_name']})",
                    original_title=str(chosen_cand.get("title") or ""),
                    score=round(float(chosen_sc), 1),
                    view_tag=v_tag,
                    view_label=clean_vl,
                    pmcid=str(chosen_cand.get("pmcid") or ""),
                ).to_dict()
            )
        return out

    @staticmethod
    def _personalize_cached_items(
        items: list[dict[str, Any]],
        base_caption: str,
        secret_diagnosis: str,
        lang: str = "it",
    ) -> list[dict[str, Any]]:
        """Re-apply anti-spoiler caption & language-aware view labels via canonical `view_tag`."""
        out: list[dict[str, Any]] = []
        base_clean = _sanitize_spoiler_caption(base_caption, secret_diagnosis, lang=lang)
        for m in items:
            copy_m = dict(m)
            mod = str(copy_m.get("modality") or "")
            stored_tag = str(copy_m.get("view_tag") or "").strip().lower()
            if not stored_tag:
                stored_tag = _detect_view_tag(str(copy_m.get("original_title") or ""), mod) or _detect_view_tag(str(copy_m.get("view_label") or ""), mod)
            localized_vl = _format_view_label(stored_tag, lang) if stored_tag else str(copy_m.get("view_label") or "")
            vl = _sanitize_spoiler_caption(localized_vl, secret_diagnosis, lang=lang)
            cap = (
                f"{base_clean} — {vl}"
                if (vl and base_clean and vl.lower() not in base_clean.lower())
                else (base_clean or _sanitize_spoiler_caption(str(copy_m.get("caption_neutral") or "Clinical image"), secret_diagnosis, lang=lang))
            )
            copy_m["view_tag"] = stored_tag
            copy_m["view_label"] = vl
            copy_m["caption_neutral"] = cap
            copy_m["alt_text"] = f"{cap} ({copy_m.get('source_name', 'Open Access')}, {copy_m.get('license_name', 'CC')})"
            out.append(copy_m)
        return out

    @staticmethod
    def _build_plan_from_ai_media_hint(
        report: dict[str, Any],
        fallback_modality: str,
        lang: str = "it",
    ) -> tuple[dict[str, Any] | None, str, tuple[str, ...]]:
        """Build a search plan directly from Gemini's structured `media_query_en` + `desired_views`."""
        raw_mod = str(report.get("media_modality") or "").strip().lower()
        if raw_mod == "none":
            return None, "none", ()
        q_en = " ".join(str(report.get("media_query_en") or "").split()).strip()
        if len(q_en) < 4:
            return None, fallback_modality, ()
        mod_map = {
            "ecg": "ecg", "ekg": "ecg",
            "xray": "xray", "x-ray": "xray", "rx": "xray", "radiograph": "xray",
            "ct": "ct", "tc": "ct",
            "mri": "mri", "rm": "mri", "rmn": "mri",
            "ultrasound": "ultrasound", "us": "ultrasound", "echo": "ultrasound",
            "clinical_photo": "clinical_photo", "dermatology": "clinical_photo", "photo": "clinical_photo",
            "microscopy": "microscopy", "histology": "microscopy", "smear": "microscopy",
        }
        modality = mod_map.get(raw_mod, fallback_modality)
        if not modality or modality == "none" or _is_media_forbidden_for_report(report, modality):
            return None, "none", ()

        raw_views = report.get("desired_views") if isinstance(report.get("desired_views"), list) else []
        valid_views: list[str] = []
        for rv in raw_views[:2]:
            vt = str(rv or "").strip().lower()
            if vt in ("pa", "ap", "front", "anteroposterior", "posteroanterior"):
                vt = "frontal"
            elif vt in ("ll", "lat", "side"):
                vt = "lateral"
            if vt in _VIEW_LABELS_EN and vt not in valid_views:
                valid_views.append(vt)

        # Exclude anatomical/laterality/severity/modality modifiers while keeping short medical acronyms (PE, MI, VT, AF, SAH, DVT, TB, LVH)
        stop_en = {
            "the", "and", "with", "for", "from", "view", "views", "two", "chest", "scan",
            "image", "xray", "ray", "radiograph", "radiography", "ct", "mri", "ecg", "ekg", "ultrasound",
            "angiography", "angiogram", "ctpa", "cta", "hrct", "tomography",
            "echocardiogram", "echocardiography", "echo", "tte", "tee", "sonography", "sonogram",
            "doppler", "pocus", "electrocardiogram", "electrocardiography", "tracing", "strip",
            "microscopy", "micrograph", "histology", "histopathology", "smear", "film", "stain",
            "giemsa", "gram", "biopsy", "blood", "peripheral", "serum", "urine", "sediment",
            "dwi", "flair", "t1", "t2", "weighted", "sequence", "mrcp", "cprm",
            "photograph", "photography", "photo", "picture", "appearance", "finding", "findings",
            "sign", "signs", "feature", "features", "pattern", "wave", "waves", "peaked",
            "deep", "vein", "artery", "vessel", "segment", "wall", "cavity", "space", "tract",
            "limb", "leg", "arm", "hand", "foot", "face", "eye", "neck", "skin", "cutis",
            "massive", "large", "small", "minimal", "early", "late",
            "classic", "typical", "characteristic", "distinctive", "multiple", "single",
            "axial", "coronal", "sagittal", "frontal", "lateral", "normal", "clinical", "showing",
            "right", "left", "upper", "lower", "middle", "lobe", "bilateral", "unilateral",
            "acute", "chronic", "mild", "moderate", "severe", "diffuse", "focal", "lead", "leads",
            "anterior", "posterior", "inferior", "superior", "basal", "apical", "contrast",
            "noncontrast", "non", "brain", "head", "abdomen", "pelvis", "lung", "heart", "patient",
            "of", "in", "on", "to", "pa", "ap", "ll", "us", "rx", "tc", "rm", "rmn", "12",
        }
        tokens = [w for w in re.findall(r"[a-z0-9]{2,}", q_en.lower()) if w not in stop_en and not w.isdigit()]
        # Build AND-groups of discriminating pathology stems (never one loose OR-group!)
        req_concepts = _build_required_concept_groups(tokens)
        pure_qualifiers = {
            "atrial", "aortic", "bullous", "primary", "secondary",
            "idiopathic", "congenital", "essential", "benign", "malignant",
        }
        specific_tokens = [t for t in tokens if t not in _GENERIC_MEDIA_PATHOLOGY_TOKENS]
        primary_req = (
            [req_concepts[0]]
            if len(req_concepts) >= 2 and len(specific_tokens) >= 2 and specific_tokens[0] not in pure_qualifiers
            else []
        )
        expected_side, expected_territory = _extract_expected_side_and_territory(
            q_en, str(report.get("referto_descrittivo") or "")
        )

        # Inherit curated wiki_hint & forbidden_terms from deterministic plan when matched
        det_plan = _deterministic_ecg_plan(report, lang=lang) if modality == "ecg" else _deterministic_imaging_plan(report, modality=modality, lang=lang)
        wiki_hint = str((det_plan or {}).get("wiki_hint") or "")
        forb = list(_MODALITY_FORBIDDEN_DEFAULTS.get(modality, ()))
        for fb in (det_plan or {}).get("forbidden_terms") or []:
            if fb not in forb:
                forb.append(fb)
        if "pneumonia" in tokens and "pneumothorax" not in tokens and "pneumothorax" not in forb:
            forb.append("pneumothorax")
        if "pneumothorax" in tokens and "pneumonia" not in tokens and "pneumonia" not in forb:
            forb.append("pneumonia")

        plan = {
            "should_show_image": True,
            "modality": modality,
            "search_query_en": q_en,
            "wiki_hint": wiki_hint,
            "required_concepts": req_concepts,
            "primary_required_concepts": primary_req,
            "forbidden_terms": forb,
            "expected_side": expected_side,
            "expected_territory": expected_territory,
            "clinical_subject_neutral": str(
                report.get("titolo_esame")
                or tr(
                    lang,
                    it="Immagine diagnostica",
                    en="Diagnostic image",
                    es="Imagen diagnóstica",
                    fr="Image diagnostique",
                    de="Diagnostisches Bild",
                )
            ),
        }
        return plan, modality, tuple(valid_views)

    def fetch_all_for_report(
        self,
        report: dict[str, Any],
        secret_diagnosis: str = "",
        lang: str = "it",
        llm_client: Any = None,
        llm_model: str = "",
        stop_event: Any = None,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve 0, 1, or 2 complementary Open-Access images for a clinical exam report.
        Prefers Gemini's structured English `media_query_en` + `desired_views` directly, with
        automatic fallback to deterministic curation if the AI query returns 0 images.
        """
        det_modality = _detect_report_modality(report)
        ai_plan, modality, ai_views = self._build_plan_from_ai_media_hint(report, det_modality, lang=lang)
        if _is_media_forbidden_for_report(report, modality):
            return []
        det_plan = None
        if modality != "none":
            det_plan = _deterministic_ecg_plan(report, lang=lang) if modality == "ecg" else _deterministic_imaging_plan(report, modality=modality, lang=lang)

        if ai_plan is not None and modality != "none":
            plan = ai_plan
            det_multi, det_views = _report_requests_multi_view(report, modality)
            desired_views = ai_views or det_views
            wants_multi = bool(len(desired_views) >= 2 or det_multi)
        else:
            if modality == "none":
                return []
            plan = det_plan
            if not plan:
                return []
            wants_multi, desired_views = _report_requests_multi_view(report, modality)

        views_sig = "+".join(desired_views) if desired_views else ("multi" if wants_multi else "auto")
        rep_ctx = str(report.get("referto_descrittivo") or "")
        exp_side = str(plan.get("expected_side") or "").strip().lower()
        exp_terr = str(plan.get("expected_territory") or "").strip().lower()
        if not exp_side and not exp_terr:
            exp_side, exp_terr = _extract_expected_side_and_territory(
                str(plan.get("search_query_en") or ""), rep_ctx
            )
        exp_terr_sig = exp_terr if modality == "ecg" else ""
        pattern_sig = f"{plan.get('search_query_en', '')}::{plan.get('wiki_hint', '')}::{views_sig}::{exp_side}::{exp_terr_sig}"
        ckey = self._cache_key(f"pat_rep_{modality}", pattern_sig)
        base_cap = str(plan.get("clinical_subject_neutral") or report.get("titolo_esame") or "Immagine diagnostica")

        hit, cached = self._load_cached_pattern(ckey)
        if hit:
            return self._personalize_cached_items(cached, base_cap, secret_diagnosis, lang=lang)

        self._reset_transient_error()
        items = self._resolve_plan_multi(
            plan,
            secret_diagnosis=secret_diagnosis,
            lang=lang,
            wants_multi=wants_multi,
            desired_views=desired_views,
            llm_client=llm_client,
            llm_model=llm_model,
            exam_title=str(report.get("titolo_esame") or ""),
            report_context=rep_ctx,
            stop_event=stop_event,
            deadline=deadline,
        )
        # Fallback to deterministic plan if AI query yielded 0 results and we still have time
        if not items and not self._had_transient_error() and ai_plan is not None and det_plan is not None and det_plan.get("search_query_en") != ai_plan.get("search_query_en"):
            if (stop_event is None or not stop_event.is_set()) and (deadline is None or time.monotonic() <= deadline):
                items = self._resolve_plan_multi(
                    det_plan,
                    secret_diagnosis=secret_diagnosis,
                    lang=lang,
                    wants_multi=wants_multi,
                    desired_views=desired_views,
                    llm_client=llm_client,
                    llm_model=llm_model,
                    exam_title=str(report.get("titolo_esame") or ""),
                    report_context=rep_ctx,
                    stop_event=stop_event,
                    deadline=deadline,
                )
        aborted = bool(
            (stop_event is not None and stop_event.is_set())
            or (deadline is not None and time.monotonic() > deadline)
        )
        if items or (not aborted and not self._had_transient_error()):
            self._save_cached_pattern(ckey, items)
        return items

    def fetch_for_report(self, report: dict[str, Any], secret_diagnosis: str = "", lang: str = "it") -> dict[str, Any] | None:
        items = self.fetch_all_for_report(report, secret_diagnosis=secret_diagnosis, lang=lang)
        return items[0] if items else None

    def fetch_for_physical_exam(
        self,
        finding_text: str,
        secret_diagnosis: str = "",
        lang: str = "it",
        *,
        ai_query_en: str = "",
        llm_client: Any = None,
        llm_model: str = "",
        stop_event: Any = None,
        deadline: float | None = None,
    ) -> list[dict[str, Any]]:
        clean_ai_q = " ".join(str(ai_query_en or "").split()).strip()
        det_plan = _deterministic_eo_plan(finding_text, lang=lang) if finding_text else None
        ai_plan = None
        if len(clean_ai_q) >= 4:
            stop_pe = {
                "clinical", "photo", "photograph", "photography", "image", "picture", "appearance",
                "sign", "signs", "skin", "rash", "finding", "findings", "cutaneous",
                "dermatologic", "dermatology", "lesion", "lesions", "exam", "examination",
                "physical", "visible", "right", "left", "bilateral", "unilateral",
                "acute", "chronic", "mild", "moderate", "severe", "patient",
                "lower", "upper", "anterior", "posterior", "medial", "lateral", "distal", "proximal",
                "extremity", "extremities", "limb", "limbs", "leg", "legs", "shin", "shins",
                "arm", "arms", "hand", "hands", "foot", "feet", "face", "facial", "eye", "eyes",
                "neck", "trunk", "back", "chest", "abdomen", "oral", "mouth", "nail", "nails",
                "finger", "fingers", "showing", "with",
            }
            tokens = [w for w in re.findall(r"[a-z]{4,}", clean_ai_q.lower()) if w not in stop_pe]
            pe_side, _ = _extract_expected_side_and_territory(clean_ai_q, finding_text)
            ai_plan = {
                "should_show_image": True,
                "modality": "clinical_photo",
                "search_query_en": clean_ai_q,
                "wiki_hint": str((det_plan or {}).get("wiki_hint") or ""),
                "required_concepts": _build_required_concept_groups(tokens),
                "forbidden_terms": list(_MODALITY_FORBIDDEN_DEFAULTS["clinical_photo"]),
                "expected_side": pe_side,
                "expected_territory": "",
                "clinical_subject_neutral": tr(
                    lang,
                    it="Reperto obiettivo clinico",
                    en="Clinical physical exam finding",
                    es="Hallazgo de exploración física",
                    fr="Signe d'examen clinique",
                    de="Klinischer Untersuchungsbefund",
                ),
            }
        plan = ai_plan or det_plan
        if not plan:
            return []
        # Canonical reusable pattern key (independent of unique case prose, but preserving laterality!)
        exp_side = str(plan.get("expected_side") or "").strip().lower()
        if not exp_side:
            exp_side, _ = _extract_expected_side_and_territory(str(plan.get("search_query_en") or ""), finding_text)
        ckey = self._cache_key("pat_eo", f"{plan['search_query_en']}::{plan.get('wiki_hint', '')}::{exp_side}")
        base_cap = str(
            plan.get("clinical_subject_neutral")
            or tr(
                lang,
                it="Reperto obiettivo",
                en="Physical exam finding",
                es="Hallazgo físico",
                fr="Signe clinique",
                de="Untersuchungsbefund",
            )
        )

        hit, cached = self._load_cached_pattern(ckey)
        if hit:
            return self._personalize_cached_items(cached, base_cap, secret_diagnosis, lang=lang)

        self._reset_transient_error()
        items = self._resolve_plan_multi(
            plan,
            secret_diagnosis=secret_diagnosis,
            lang=lang,
            llm_client=llm_client,
            llm_model=llm_model,
            exam_title=base_cap,
            report_context=finding_text,
            stop_event=stop_event,
            deadline=deadline,
        )
        if not items and not self._had_transient_error() and ai_plan is not None and det_plan is not None and det_plan.get("search_query_en") != ai_plan.get("search_query_en"):
            if (stop_event is None or not stop_event.is_set()) and (deadline is None or time.monotonic() <= deadline):
                items = self._resolve_plan_multi(
                    det_plan,
                    secret_diagnosis=secret_diagnosis,
                    lang=lang,
                    llm_client=llm_client,
                    llm_model=llm_model,
                    exam_title=base_cap,
                    report_context=finding_text,
                    stop_event=stop_event,
                    deadline=deadline,
                )
        aborted_pe = bool(
            (stop_event is not None and stop_event.is_set())
            or (deadline is not None and time.monotonic() > deadline)
        )
        if items or (not aborted_pe and not self._had_transient_error()):
            self._save_cached_pattern(ckey, items)
        return items


_DATA_URI_LOCK = threading.Lock()
_DATA_URI_MEM_CACHE: "OrderedDict[tuple[str, int], str]" = OrderedDict()
_DATA_URI_CACHE_BYTES: int = 0
_DATA_URI_MAX_CACHE_BYTES: int = 24 * 1024 * 1024
_MAX_MEDIA_URI_BYTES = int(2.5 * 1024 * 1024)


def clear_data_uri_mem_cache() -> None:
    global _DATA_URI_CACHE_BYTES
    with _DATA_URI_LOCK:
        _DATA_URI_MEM_CACHE.clear()
        _DATA_URI_CACHE_BYTES = 0


def media_to_data_uri(media: dict[str, Any] | None, *, allowed_dir: Path | None = None) -> str:
    """
    Convert a verified cached image file inside `open_media_cache/images/` to a base64 data URI.
    Confines path strictly inside the cache directory (with portable basename fallback), checks size, and verifies magic bytes.
    """
    global _DATA_URI_CACHE_BYTES
    if not isinstance(media, dict):
        return ""
    lp = str(media.get("local_path") or "").strip()
    if not lp:
        return ""
    try:
        base_dir = (allowed_dir or (MEDIA_CACHE_DIR / "images")).resolve()
        p = Path(lp).resolve()
        if not _path_is_relative_to(p, base_dir) or not p.is_file():
            alt = (base_dir / Path(lp).name).resolve()
            if _path_is_relative_to(alt, base_dir) and alt.is_file():
                p = alt
            else:
                return ""
        st = p.stat()
        if st.st_size < 500 or st.st_size > _MAX_MEDIA_URI_BYTES:
            return ""
        cache_key = (str(p), int(st.st_mtime_ns))
        with _DATA_URI_LOCK:
            cached = _DATA_URI_MEM_CACHE.get(cache_key)
            if cached is not None:
                _DATA_URI_MEM_CACHE.move_to_end(cache_key)
                return cached
        data = p.read_bytes()
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            mime = "image/png"
        elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            mime = "image/webp"
        elif data[:2] == b"\xff\xd8":
            mime = "image/jpeg"
        else:
            return ""
        b64 = base64.b64encode(data).decode("ascii")
        uri = f"data:{mime};base64,{b64}"
        uri_len = len(uri)
        with _DATA_URI_LOCK:
            if uri_len <= _DATA_URI_MAX_CACHE_BYTES:
                if cache_key in _DATA_URI_MEM_CACHE:
                    _DATA_URI_CACHE_BYTES -= len(_DATA_URI_MEM_CACHE.pop(cache_key))
                while _DATA_URI_MEM_CACHE and (
                    _DATA_URI_CACHE_BYTES + uri_len > _DATA_URI_MAX_CACHE_BYTES
                    or len(_DATA_URI_MEM_CACHE) >= 64
                ):
                    _, evicted = _DATA_URI_MEM_CACHE.popitem(last=False)
                    _DATA_URI_CACHE_BYTES = max(0, _DATA_URI_CACHE_BYTES - len(evicted))
                _DATA_URI_MEM_CACHE[cache_key] = uri
                _DATA_URI_CACHE_BYTES += uri_len
        return uri
    except Exception:
        return ""
