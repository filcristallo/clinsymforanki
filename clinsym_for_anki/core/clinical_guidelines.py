"""
Regional clinical guidelines profiles and conflict-resolution prompt directives for ClinSym for Anki.
Used directly by Google Gemini's native Google Search grounding (zero HTML/API web scraping).
"""

from __future__ import annotations

from typing import Any

from .i18n import tr


GUIDELINE_PROFILES: dict[str, dict[str, Any]] = {
    "it_eu": {
        "key": "it_eu",
        "flag": "🇮🇹🇪🇺",
        "societies_short": "SNLG-ISS, AIFA, ESC, ERS, EASL, ESMO, ESCMID, EMA, AIOM, SID/AMD, SIAARTI",
        "search_focus": (
            "Italian and European official clinical guidelines (SNLG-ISS, AIFA, ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA) "
            "and MSD Manual Professional"
        ),
        "authority_directive_it": (
            "Applica gli standard clinici ufficiali ITALIA / EUROPA: SNLG-ISS, Note AIFA, Società Scientifiche Italiane "
            "(AIOM, SID/AMD, SIAARTI) e Società Europee (ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA)."
        ),
        "authority_directive_en": (
            "Apply official ITALY / EUROPE clinical standards: SNLG-ISS, AIFA notes, Italian societies, "
            "and European societies (ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA)."
        ),
    },
    "us_msd": {
        "key": "us_msd",
        "flag": "🇺🇸",
        "societies_short": "CDC, FDA, AHA/ACC, ADA, IDSA — Standard USA",
        "search_focus": "US official clinical guidelines (AHA/ACC, CDC, FDA, IDSA, ADA, ATS, ASCO, KDIGO) and MSD Manual Professional",
        "authority_directive_it": (
            "Applica gli standard clinici STATI UNITI: CDC, FDA, AHA/ACC, ADA, IDSA e Manuale MSD Professionisti."
        ),
        "authority_directive_en": (
            "Apply UNITED STATES clinical standards: CDC, FDA, AHA/ACC, ADA, IDSA, and MSD Manual Professional."
        ),
    },
    "uk_nice": {
        "key": "uk_nice",
        "flag": "🇬🇧",
        "societies_short": "NICE Guidance / SIGN (UK)",
        "search_focus": "UK official clinical guidelines (NICE Guidance, SIGN, BTS, Royal Colleges) and MSD Manual Professional",
        "authority_directive_it": "Applica i percorsi diagnostico-terapeutici ufficiali del REGNO UNITO: NICE Guidance e SIGN.",
        "authority_directive_en": "Apply official UNITED KINGDOM clinical pathways: NICE Guidance and SIGN.",
    },
    "intl_who": {
        "key": "intl_who",
        "flag": "🌐",
        "societies_short": "WHO / OMS + ESC + NICE + AHA/CDC/IDSA",
        "search_focus": "WHO international clinical guidelines, ESC, NICE, AHA/CDC/IDSA, and MSD Manual Professional",
        "authority_directive_it": "Integra le linee guida globali OMS/WHO con i principali standard internazionali (ESC, NICE, AHA/CDC/IDSA).",
        "authority_directive_en": "Integrate global WHO guidelines with major international standards (ESC, NICE, AHA/CDC/IDSA).",
    },
}


def get_guideline_profile_label(profile_key: str, lang: str = "it") -> str:
    key = profile_key if profile_key in GUIDELINE_PROFILES else "it_eu"
    labels = {
        "it_eu": tr(
            lang,
            it="IT/EU — Italia / Europa (SNLG-ISS, AIFA, ESC/ERS)",
            en="IT/EU — Italy / Europe (SNLG-ISS, AIFA, ESC/ERS)",
            es="IT/EU — Italia / Europa (SNLG-ISS, AIFA, ESC/ERS)",
            fr="IT/EU — Italie / Europe (SNLG-ISS, AIFA, ESC/ERS)",
            de="IT/EU — Italien / Europa (SNLG-ISS, AIFA, ESC/ERS)",
        ),
        "us_msd": tr(
            lang,
            it="US — Stati Uniti (CDC, FDA, AHA/IDSA)",
            en="US — United States (CDC, FDA, AHA/IDSA)",
            es="US — Estados Unidos (CDC, FDA, AHA/IDSA)",
            fr="US — États-Unis (CDC, FDA, AHA/IDSA)",
            de="US — Vereinigte Staaten (CDC, FDA, AHA/IDSA)",
        ),
        "uk_nice": tr(
            lang,
            it="UK — Regno Unito (NICE)",
            en="UK — United Kingdom (NICE)",
            es="UK — Reino Unido (NICE)",
            fr="UK — Royaume-Uni (NICE)",
            de="UK — Vereinigtes Königreich (NICE)",
        ),
        "intl_who": tr(
            lang,
            it="INT — Internazionale / Misto (OMS + tutte le fonti)",
            en="INT — International / Mixed (WHO + all sources)",
            es="INT — Internacional / Mixto (OMS + todas las fuentes)",
            fr="INT — International / Mixte (OMS + toutes les sources)",
            de="INT — International / Gemischt (WHO + alle Quellen)",
        ),
    }
    return labels[key]


def get_conflict_mode_label(mode_key: str, lang: str = "it") -> str:
    """Concise dropdown label (never clips in Qt QComboBox at any UI scale)."""
    if mode_key == "active_comparison":
        return tr(
            lang,
            it="Confronto didattico attivo",
            en="Active didactic comparison",
            es="Comparación didáctica activa",
            fr="Comparaison didactique active",
            de="Aktiver didaktischer Vergleich",
        )
    return tr(
        lang,
        it="Priorità linee guida regionali (consigliato)",
        en="Regional guidelines priority (recommended)",
        es="Prioridad a guías regionales (recomendado)",
        fr="Priorité recommandations régionales (recommandé)",
        de="Priorität regionale Leitlinien (empfohlen)",
    )


def get_conflict_mode_tooltip(mode_key: str, lang: str = "it") -> str:
    if mode_key == "active_comparison":
        return tr(
            lang,
            it="Evidenzia esplicitamente le differenze tra linee guida regionali, fonti web e flashcard.",
            en="Explicitly highlights differences across regional guidelines, web sources, and flashcards.",
            es="Resalta explícitamente las diferencias entre guías regionales, fuentes web y tarjetas.",
            fr="Met en évidence les écarts entre recommandations régionales, sources web et cartes.",
            de="Hebt Unterschiede zwischen regionalen Leitlinien, Webquellen und Karten hervor.",
        )
    return tr(
        lang,
        it="Le linee guida del profilo selezionato prevalgono su fonti di altre giurisdizioni, segnalando eventuali differenze.",
        en="Guidelines from the selected regional profile prevail over foreign references, flagging notable differences.",
        es="Las guías regionales seleccionadas prevalecen señalando diferencias relevantes.",
        fr="Les recommandations régionales choisies prévalent en signalant les écarts.",
        de="Die gewählten regionalen Leitlinien haben Vorrang und weisen auf Abweichungen hin.",
    )


def build_guideline_policy_prompt_block(
    profile_key: str,
    conflict_mode: str,
    lang: str = "it",
    source_mode: str = "hybrid",
) -> str:
    prof = GUIDELINE_PROFILES.get(profile_key, GUIDELINE_PROFILES["it_eu"])
    is_it = str(lang or "it").lower().startswith("it")
    mode = str(source_mode or "hybrid").strip().lower()

    if mode == "cards_rag":
        return (
            "I documenti clinici locali (RAG) forniti nel prompt e la flashcard Anki hanno priorità primaria per "
            "criteri diagnostici, soglie e terapia; usa il profilo regionale selezionato solo come cornice secondaria "
            "senza sovrascrivere le dispense locali con memoria non verificata."
            if is_it
            else "The local RAG clinical documents provided above and the selected Anki flashcard take primary precedence "
            "for diagnostic criteria, thresholds, and therapy; use the selected regional profile only as secondary framing "
            "without overriding the provided local documents from unverified memory."
        )

    if mode == "cards_only":
        return (
            "Ancora rigorosamente la vignetta clinica, le soglie e la risposta corretta alla flashcard Anki selezionata "
            "senza introdurre aggiornamenti di linee guida non verificati da memoria."
            if is_it
            else "Anchor the clinical vignette, thresholds, and correct answer strictly to the selected Anki flashcard "
            "without asserting unverified guideline updates from memory."
        )

    directive = prof["authority_directive_it"] if is_it else prof["authority_directive_en"]

    if conflict_mode == "active_comparison":
        conflict_rule = (
            "In caso di divergenze tra linee guida regionali, fonti web e flashcard, applica lo standard del profilo "
            "selezionato come risposta corretta ed evidenzia esplicitamente il confronto nel commento finale."
            if is_it
            else "When differences exist between regional guidelines, web references, and flashcards, use the selected "
            "regional profile as the correct answer and explicitly explain the comparison in the debrief."
        )
    else:
        conflict_rule = (
            "Le linee guida ufficiali del profilo selezionato prevalgono su riferimenti più datati o di altre giurisdizioni; "
            "segnala brevemente eventuali discrepanze clinicamente rilevanti."
            if is_it
            else "Official guidelines from the selected regional profile take precedence over older or foreign references; "
            "briefly note any clinically relevant discrepancy."
        )
    return f"{directive}\n{conflict_rule}"
