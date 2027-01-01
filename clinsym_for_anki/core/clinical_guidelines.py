"""
Regional clinical guidelines profiles and conflict-resolution prompt directives for ClinSym for Anki.
Used directly by Google Gemini's native Google Search grounding (zero HTML/API web scraping).
"""

from __future__ import annotations

from typing import Any

from .i18n import normalize_lang, tr


def resolve_guideline_profile(profile_key: str, lang: str = "it") -> str:
    """Resolve `guideline_profile` (mapping `"auto"` or unknown values from the active question language)."""
    key = str(profile_key or "").strip()
    if key in GUIDELINE_PROFILES:
        return key
    return "it_eu" if normalize_lang(lang) == "it" else "intl_who"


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
        "authority_directive_es": (
            "Aplica los estándares clínicos oficiales de ITALIA / EUROPA: SNLG-ISS, notas AIFA y sociedades europeas "
            "(ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA)."
        ),
        "authority_directive_fr": (
            "Applique les recommandations cliniques officielles ITALIE / EUROPE : SNLG-ISS, notes AIFA et sociétés européennes "
            "(ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA)."
        ),
        "authority_directive_de": (
            "Wende die offiziellen klinischen Leitlinien ITALIEN / EUROPA an: SNLG-ISS, AIFA-Hinweise und europäische Fachgesellschaften "
            "(ESC, ERS, EASL, ESMO, ESCMID, KDIGO, EMA)."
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
        "authority_directive_es": (
            "Aplica los estándares clínicos de ESTADOS UNIDOS: CDC, FDA, AHA/ACC, ADA, IDSA y Manual MSD para profesionales."
        ),
        "authority_directive_fr": (
            "Applique les recommandations cliniques des ÉTATS-UNIS : CDC, FDA, AHA/ACC, ADA, IDSA et Manuel MSD Professionnel."
        ),
        "authority_directive_de": (
            "Wende die klinischen US-Standards an: CDC, FDA, AHA/ACC, ADA, IDSA und MSD Manual für Fachkreise."
        ),
    },
    "uk_nice": {
        "key": "uk_nice",
        "flag": "🇬🇧",
        "societies_short": "NICE Guidance / SIGN (UK)",
        "search_focus": "UK official clinical guidelines (NICE Guidance, SIGN, BTS, Royal Colleges) and MSD Manual Professional",
        "authority_directive_it": "Applica i percorsi diagnostico-terapeutici ufficiali del REGNO UNITO: NICE Guidance e SIGN.",
        "authority_directive_en": "Apply official UNITED KINGDOM clinical pathways: NICE Guidance and SIGN.",
        "authority_directive_es": "Aplica las rutas clínicas oficiales del REINO UNIDO: NICE Guidance y SIGN.",
        "authority_directive_fr": "Applique les recommandations cliniques officielles du ROYAUME-UNI : NICE Guidance et SIGN.",
        "authority_directive_de": "Wende die offiziellen klinischen Leitlinien des VEREINIGTEN KÖNIGREICHS an: NICE Guidance und SIGN.",
    },
    "intl_who": {
        "key": "intl_who",
        "flag": "🌐",
        "societies_short": "WHO / OMS + ESC + NICE + AHA/CDC/IDSA",
        "search_focus": "WHO international clinical guidelines, ESC, NICE, AHA/CDC/IDSA, and MSD Manual Professional",
        "authority_directive_it": "Integra le linee guida globali OMS/WHO con i principali standard internazionali (ESC, NICE, AHA/CDC/IDSA).",
        "authority_directive_en": "Integrate global WHO guidelines with major international standards (ESC, NICE, AHA/CDC/IDSA).",
        "authority_directive_es": "Integra las guías globales de la OMS/WHO con los principales estándares internacionales (ESC, NICE, AHA/CDC/IDSA).",
        "authority_directive_fr": "Intègre les recommandations mondiales de l'OMS/WHO avec les principaux standards internationaux (ESC, NICE, AHA/CDC/IDSA).",
        "authority_directive_de": "Integriere globale WHO-Leitlinien mit führenden internationalen Standards (ESC, NICE, AHA/CDC/IDSA).",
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
    *,
    has_rag: bool = False,
    has_web: bool = False,
) -> str:
    norm_l = normalize_lang(lang)
    resolved_key = resolve_guideline_profile(profile_key, norm_l)
    prof = GUIDELINE_PROFILES.get(resolved_key, GUIDELINE_PROFILES["it_eu"])
    mode = str(source_mode or "hybrid").strip().lower()

    if mode == "cards_rag":
        return tr(
            norm_l,
            it=(
                "I documenti clinici locali (RAG) forniti nel prompt e la flashcard Anki hanno priorità primaria per "
                "criteri diagnostici, soglie e terapia; usa il profilo regionale selezionato solo come cornice secondaria "
                "senza sovrascrivere le dispense locali con memoria non verificata."
            ),
            en=(
                "The local RAG clinical documents provided above and the selected Anki flashcard take primary precedence "
                "for diagnostic criteria, thresholds, and therapy; use the selected regional profile only as secondary framing "
                "without overriding the provided local documents from unverified memory."
            ),
            es=(
                "Los documentos clínicos locales (RAG) proporcionados arriba y la tarjeta Anki seleccionada tienen prioridad primaria "
                "para criterios diagnósticos, umbrales y tratamiento; usa el perfil regional solo como marco secundario "
                "sin sobrescribir las fuentes locales con memoria no verificada."
            ),
            fr=(
                "Les documents cliniques locaux (RAG) fournis ci-dessus et la flashcard Anki sélectionnée ont la priorité primaire "
                "pour les critères diagnostiques, seuils et traitements ; utilise le profil régional uniquement comme cadre secondaire "
                "sans remplacer les documents locaux par des souvenirs non vérifiés."
            ),
            de=(
                "Die oben bereitgestellten lokalen RAG-Dokumente und die ausgewählte Anki-Karte haben oberste Priorität "
                "für Diagnosekriterien, Grenzwerte und Therapie; nutze das gewählte regionale Profil nur als sekundären Rahmen, "
                "ohne die lokalen Dokumente aus ungeprüftem Gedächtnis zu überschreiben."
            ),
        )

    if mode == "cards_only":
        return tr(
            norm_l,
            it=(
                "Ancora rigorosamente la vignetta clinica, le soglie e la risposta corretta alla flashcard Anki selezionata "
                "senza introdurre aggiornamenti di linee guida non verificati da memoria."
            ),
            en=(
                "Anchor the clinical vignette, thresholds, and correct answer strictly to the selected Anki flashcard "
                "without asserting unverified guideline updates from memory."
            ),
            es=(
                "Ancla estrictamente la viñeta clínica, los umbrales y la respuesta correcta a la tarjeta Anki seleccionada "
                "sin afirmar actualizaciones de guías no verificadas desde la memoria."
            ),
            fr=(
                "Ancre rigoureusement la vignette clinique, les seuils et la bonne réponse sur la flashcard Anki sélectionnée "
                "sans affirmer de mises à jour de recommandations non vérifiées de mémoire."
            ),
            de=(
                "Verankere die klinische Fallvignette, Grenzwerte und korrekte Antwort strikt an der ausgewählten Anki-Karte, "
                "ohne ungeprüfte Leitlinien-Updates aus dem Gedächtnis zu behaupten."
            ),
        )

    directive = str(prof.get(f"authority_directive_{norm_l}") or prof["authority_directive_en"])

    if conflict_mode == "active_comparison":
        conflict_rule = tr(
            norm_l,
            it=(
                "In caso di divergenze tra linee guida regionali, fonti web, documenti locali e flashcard, applica lo standard "
                "del profilo selezionato come risposta corretta ed evidenzia esplicitamente il confronto nel commento finale."
            ),
            en=(
                "When differences exist between regional guidelines, web references, local documents, and flashcards, use the selected "
                "regional profile as the correct answer and explicitly explain the comparison in the debrief."
            ),
            es=(
                "Cuando existan diferencias entre guías regionales, fuentes web, documentos locales y tarjetas, utiliza el perfil "
                "regional seleccionado como respuesta correcta y explica explícitamente la comparación en el comentario final."
            ),
            fr=(
                "En cas de divergence entre recommandations régionales, sources web, documents locaux et flashcards, applique le standard "
                "du profil sélectionné comme bonne réponse et explique explicitement la comparaison dans la synthèse."
            ),
            de=(
                "Bei Abweichungen zwischen regionalen Leitlinien, Webquellen, lokalen Dokumenten und Karten wende den gewählten "
                "regionalen Standard als richtige Antwort an und erläutere den Vergleich ausdrücklich in der Auswertung."
            ),
        )
    else:
        conflict_rule = tr(
            norm_l,
            it=(
                "Le linee guida ufficiali del profilo selezionato prevalgono su riferimenti più datati o di altre giurisdizioni; "
                "segnala brevemente eventuali discrepanze clinicamente rilevanti."
            ),
            en=(
                "Official guidelines from the selected regional profile take precedence over older or foreign references; "
                "briefly note any clinically relevant discrepancy."
            ),
            es=(
                "Las guías oficiales del perfil regional seleccionado prevalecen sobre referencias más antiguas o de otras jurisdicciones; "
                "señala brevemente cualquier discrepancia clínicamente relevante."
            ),
            fr=(
                "Les recommandations officielles du profil régional sélectionné prévalent sur les références plus anciennes ou étrangères ; "
                "signale brièvement toute divergence cliniquement pertinente."
            ),
            de=(
                "Offizielle Leitlinien des gewählten regionalen Profils haben Vorrang vor älteren oder ausländischen Quellen; "
                "weise kurz auf klinisch relevante Abweichungen hin."
            ),
        )

    hierarchy_rule = ""
    if has_web and has_rag:
        hierarchy_rule = "\n" + tr(
            norm_l,
            it=(
                "Gerarchia fonti ibride (Web + RAG locale): in caso di conflitto tra ricerca Web verificata (linee guida ufficiali "
                "aggiornate) e dispense locali (RAG), dai precedenza alle linee guida ufficiali verificate del profilo selezionato "
                "segnalando in modo esplicito la differenza rispetto al documento locale."
            ),
            en=(
                "Hybrid source hierarchy (Web + Local RAG): when verified Web Search official guidelines conflict with local RAG "
                "notes, prioritize the verified official guidelines for the selected regional profile and explicitly note how the local document differs."
            ),
            es=(
                "Jerarquía de fuentes híbridas (Web + RAG local): ante conflicto entre guías oficiales verificadas por Web Search y apuntes locales (RAG), "
                "prioriza las guías oficiales verificadas del perfil seleccionado indicando explícitamente la diferencia con el documento local."
            ),
            fr=(
                "Hiérarchie des sources hybrides (Web + RAG local) : en cas de conflit entre recommandations officielles vérifiées par recherche Web "
                "et documents locaux (RAG), privilégie les recommandations officielles vérifiées du profil choisi en précisant l'écart avec le document local."
            ),
            de=(
                "Hybride Quellenhierarchie (Web + lokales RAG): Bei Konflikten zwischen per Websuche verifizierten offiziellen Leitlinien und lokalen "
                "RAG-Unterlagen haben die verifizierten offiziellen Leitlinien des gewählten Profils Vorrang; benenne den Unterschied zum lokalen Dokument ausdrücklich."
            ),
        )
    return f"{directive}\n{conflict_rule}{hierarchy_rule}"
