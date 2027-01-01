"""
Localization utilities for ClinSym for Anki.

Maintains two independent language preferences:
- `ui_language`: interface language (menus, dialogs, QBank controls).
- `question_language`: language of generated vignettes, options, rationales, and tutor replies
  (`"auto"` follows `ui_language`, or explicitly `"it"`, `"en"`, `"es"`, `"fr"`, `"de"`).
"""

from __future__ import annotations

from typing import Any


DEFAULT_LANGUAGE = "en"

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "it": {"code": "it", "label": "Italiano", "prompt_language": "Italian (Italiano)"},
    "en": {"code": "en", "label": "English", "prompt_language": "English"},
    "es": {"code": "es", "label": "Español", "prompt_language": "Spanish (Español)"},
    "fr": {"code": "fr", "label": "Français", "prompt_language": "French (Français)"},
    "de": {"code": "de", "label": "Deutsch", "prompt_language": "German (Deutsch)"},
}


def normalize_lang(lang: Any) -> str:
    code = str(lang or "").strip().lower()[:2]
    return code if code in SUPPORTED_LANGUAGES else DEFAULT_LANGUAGE


def normalize_question_lang(lang: Any) -> str:
    raw = str(lang or "auto").strip().lower()
    if raw == "auto":
        return "auto"
    code = raw[:2]
    return code if code in SUPPORTED_LANGUAGES else "auto"


def resolve_question_language(question_lang: Any, ui_lang: Any) -> str:
    ql = normalize_question_lang(question_lang)
    if ql == "auto":
        return normalize_lang(ui_lang)
    return ql


def get_lang_config(lang: Any) -> dict[str, str]:
    return SUPPORTED_LANGUAGES[normalize_lang(lang)]


def get_prompt_language_instruction(lang: Any) -> str:
    code = normalize_lang(lang)
    cfg = SUPPORTED_LANGUAGES[code]
    if code == "it":
        return "Scrivi tutti i testi clinici in italiano medico rigoroso, con lo stile e la precisione di un concorso di specializzazione."
    return (
        f"Write all clinical text values, patient history, physical exam findings, "
        f"lab and imaging reports, question stems, options, rationales, and tutor replies in {cfg['prompt_language']} "
        "(keeping all JSON field keys unchanged)."
    )


def is_singular(lang: Any, count: int) -> bool:
    """CLDR cardinal `one` check for the 5 supported languages (`fr`: 0 and 1; `it/en/es/de`: 1)."""
    n = abs(int(count))
    return n in (0, 1) if normalize_lang(lang) == "fr" else n == 1


def tr(
    lang: Any,
    it: str,
    en: str = "",
    es: str = "",
    fr: str = "",
    de: str = "",
) -> str:
    code = normalize_lang(lang)
    if code == "it":
        return it
    if code == "en":
        return en or it
    if code == "es":
        return es or en or it
    if code == "fr":
        return fr or en or it
    if code == "de":
        return de or en or it
    return en or it


def localize_difficulty(val: Any, lang: Any) -> str:
    low = str(val or "Intermedio").strip().lower()
    if "principiant" in low or "beginner" in low:
        return tr(lang, it="Principiante", en="Beginner", es="Principiante", fr="Débutant", de="Einsteiger")
    if "espert" in low or "expert" in low:
        return tr(lang, it="Esperto", en="Expert", es="Experto", fr="Expert", de="Experte")
    return tr(lang, it="Intermedio", en="Intermediate", es="Intermedio", fr="Intermédiaire", de="Mittel")


def get_qbank_ui_strings(lang: Any) -> dict[str, str]:
    """Localized interface strings injected into the QBank WebView."""
    l = normalize_lang(lang)
    return {
        "card_in_filter_one": tr(l, it="carta nel filtro", en="card in filter", es="tarjeta en el filtro", fr="carte dans le filtre", de="Karte im Filter"),
        "cards_in_filter": tr(l, it="carte nel filtro", en="cards in filter", es="tarjetas en el filtro", fr="cartes dans le filtre", de="Karten im Filter"),
        "correct_short": tr(l, it="corrette", en="correct", es="correctas", fr="correctes", de="richtig"),
        "btn_params": tr(l, it="Parametri", en="Parameters", es="Parámetros", fr="Paramètres", de="Parameter"),
        "btn_params_tip": tr(l, it="Apri o chiudi i parametri della sessione (P)", en="Toggle session parameters (P)", es="Mostrar u ocultar parámetros (P)", fr="Afficher ou masquer les paramètres (P)", de="Parameter ein-/ausblenden (P)"),
        "btn_summary": tr(l, it="Riepilogo", en="Summary", es="Resumen", fr="Résumé", de="Übersicht"),
        "btn_zero_cards": tr(l, it="0 carte — Modifica filtro", en="0 cards — Edit filter", es="0 tarjetas — Cambiar filtro", fr="0 carte — Modifier filtre", de="0 Karten — Filter ändern"),
        "btn_next_q": tr(l, it="Prossimo quesito", en="Next question", es="Siguiente pregunta", fr="Question suivante", de="Nächste Frage"),
        "btn_new_pill": tr(l, it="Nuovo", en="New", es="Nueva", fr="Nouvelle", de="Neu"),
        "ai_offline_tip": tr(l, it="API Gemini non raggiungibile: verifica la chiave in Impostazioni", en="Gemini API unreachable: check your API key in Settings", es="API Gemini no disponible: revisa tu clave en Ajustes", fr="API Gemini indisponible : vérifiez votre clé dans Réglages", de="Gemini API nicht erreichbar: Schlüssel in Einstellungen prüfen"),
        "no_cards_tip": tr(l, it="Nessuna flashcard corrisponde al filtro attivo", en="No flashcards match the active filter", es="Ninguna tarjeta coincide con el filtro", fr="Aucune carte ne correspond au filtre", de="Keine Karte entspricht dem Filter"),
        "gen_next_tip": tr(l, it="Genera il quesito successivo", en="Generate the next clinical question", es="Generar la siguiente pregunta", fr="Générer la question suivante", de="Nächste Frage erstellen"),
        "params_title": tr(l, it="Parametri della sessione", en="Session parameters", es="Parámetros de la sesión", fr="Paramètres de session", de="Sitzungsparameter"),
        "remaining_lbl_one": tr(l, it="non ancora vista", en="unseen", es="pendiente", fr="non vue", de="offen"),
        "remaining_lbl": tr(l, it="non ancora viste", en="unseen", es="pendientes", fr="non vues", de="offen"),
        "ai_checking": tr(l, it="Verifica connessione Gemini...", en="Checking Gemini connection...", es="Verificando conexión Gemini...", fr="Vérification de Gemini...", de="Verbindung wird geprüft..."),
        "ai_active": tr(l, it="Modello:", en="Model:", es="Modelo:", fr="Modèle :", de="Modell:"),
        "ai_unreachable": tr(l, it="Gemini non raggiungibile", en="Gemini API unreachable", es="API Gemini no disponible", fr="API Gemini indisponible", de="Gemini API nicht erreichbar"),
        "btn_local_docs": tr(l, it="Documenti", en="Documents", es="Documentos", fr="Documents", de="Dokumente"),
        "btn_local_docs_tip": tr(l, it="Gestisci dispense, libri e linee guida locali (PDF, DOCX, MD, TXT)", en="Manage local notes, textbooks, and guidelines (PDF, DOCX, MD, TXT)", es="Gestionar apuntes y libros locales (PDF, DOCX, MD, TXT)", fr="Gérer vos documents locaux (PDF, DOCX, MD, TXT)", de="Lokale Dokumente verwalten (PDF, DOCX, MD, TXT)"),
        "btn_settings": tr(l, it="Impostazioni", en="Settings", es="Ajustes", fr="Réglages", de="Einstellungen"),
        "lbl_filter": tr(l, it="Filtro flashcard", en="Flashcard filter", es="Filtro de tarjetas", fr="Filtre des cartes", de="Kartenfilter"),
        "flt_all": tr(l, it="Tutte le selezionate", en="All selected", es="Todas las seleccionadas", fr="Toutes sélectionnées", de="Alle ausgewählten"),
        "flt_lapsed": tr(l, it="Solo con errori di ripasso", en="Lapsed cards only", es="Solo con fallos", fr="Cartes avec oublis uniquement", de="Nur Karten mit Fehlern"),
        "flt_new": tr(l, it="Nuove e in apprendimento", en="New & learning", es="Nuevas y en aprendizaje", fr="Nouvelles et en cours", de="Neu & im Lernen"),
        "flt_mature": tr(l, it="In ripasso / mature", en="Review / mature", es="En repaso / maduras", fr="Révision / matures", de="Wiederholung / reif"),
        "lbl_diff": tr(l, it="Complessità", en="Difficulty", es="Dificultad", fr="Difficulté", de="Schwierigkeit"),
        "diff_beg": tr(l, it="Principiante — quadro tipico", en="Beginner — classic presentation", es="Principiante — cuadro típico", fr="Débutant — tableau typique", de="Einsteiger — typisches Bild"),
        "diff_int": tr(l, it="Intermedio — standard clinico", en="Intermediate — clinical standard", es="Intermedio — estándar clínico", fr="Intermédiaire — standard clinique", de="Mittel — klinischer Standard"),
        "diff_exp": tr(l, it="Esperto — quadro atipico", en="Expert — atypical / complex", es="Experto — atípico / complejo", fr="Expert — atypique / complexe", de="Experte — atypisch / komplex"),
        "lbl_qtype": tr(l, it="Tipologia quesito", en="Question focus", es="Tipo de pregunta", fr="Type de question", de="Fragentyp"),
        "qt_mixed": tr(l, it="Misto (automatico)", en="Mixed (automatic)", es="Mixto (automático)", fr="Mixte (automatique)", de="Gemischt (automatisch)"),
        "qt_diag": tr(l, it="Diagnosi più probabile", en="Most likely diagnosis", es="Diagnóstico más probable", fr="Diagnostic le plus probable", de="Wahrscheinlichste Diagnose"),
        "qt_workup": tr(l, it="Iter diagnostico", en="Next diagnostic step", es="Siguiente paso diagnóstico", fr="Étape diagnostique suivante", de="Nächster diagnostischer Schritt"),
        "qt_therapy": tr(l, it="Terapia e gestione", en="First-line management", es="Tratamiento de primera línea", fr="Prise en charge", de="Therapie & Management"),
        "qt_mech": tr(l, it="Fisiopatologia e farmacologia", en="Pathophysiology & pharmacology", es="Fisiopatología y farmacología", fr="Physiopathologie et pharmacologie", de="Pathophysiologie & Pharmakologie"),
        "lbl_strat": tr(l, it="Campionamento", en="Sampling", es="Muestreo", fr="Échantillonnage", de="Auswahl"),
        "st_spread": tr(l, it="Distribuito tra argomenti", en="Spread across topics", es="Distribuido por temas", fr="Réparti par sujets", de="Über Themen verteilt"),
        "st_lapses": tr(l, it="Priorità agli errori", en="Most lapsed first", es="Prioridad a fallos", fr="Plus oubliées d'abord", de="Meiste Fehler zuerst"),
        "st_random": tr(l, it="Casuale", en="Random", es="Aleatorio", fr="Aléatoire", de="Zufällig"),
        "st_order": tr(l, it="Ordine di selezione", en="Selection order", es="Orden de selección", fr="Ordre de sélection", de="Auswahlreihenfolge"),
        "lbl_sources": tr(l, it="Fonti cliniche", en="Clinical sources", es="Fuentes clínicas", fr="Sources cliniques", de="Klinische Quellen"),
        "src_hybrid_base": tr(l, it="Flashcard + Ricerca clinica web", en="Flashcards + Clinical web search", es="Tarjetas + Búsqueda clínica web", fr="Cartes + Recherche clinique web", de="Karten + Klinische Websuche"),
        "src_cards_only": tr(l, it="Solo flashcard selezionate", en="Selected flashcards only", es="Solo tarjetas seleccionadas", fr="Cartes sélectionnées uniquement", de="Nur ausgewählte Karten"),
        "src_cards_rag": tr(l, it="Flashcard + Documenti locali", en="Flashcards + Local documents", es="Tarjetas + Documentos locales", fr="Cartes + Documents locaux", de="Karten + Lokale Dokumente"),
        "lbl_qlang": tr(l, it="Lingua quesiti", en="Question language", es="Idioma de preguntas", fr="Langue des questions", de="Fragensprache"),
        "qlang_auto": tr(l, it="Come interfaccia", en="Match interface", es="Igual que la interfaz", fr="Comme l'interface", de="Wie Oberfläche"),
        "chk_exclude_susp": tr(l, it="Escludi carte sospese", en="Exclude suspended cards", es="Excluir tarjetas suspendidas", fr="Exclure les cartes suspendues", de="Ausgesetzte Karten ausschließen"),
        "suspended_word_one": tr(l, it="sospesa", en="suspended", es="suspendida", fr="suspendue", de="ausgesetzt"),
        "suspended_word": tr(l, it="sospese", en="suspended", es="suspendidas", fr="suspendues", de="ausgesetzt"),
        "chk_open_media": tr(l, it="Immagini diagnostiche Open Access", en="Open-Access diagnostic imaging", es="Imágenes diagnósticas Open Access", fr="Imagerie diagnostique Open Access", de="Open-Access Bildgebung"),
        "zero_filter_warn": tr(l, it="Nessuna flashcard corrisponde al filtro attivo. Modifica il filtro o includi le carte sospese.", en="No flashcards match the active filter. Adjust the filter or include suspended cards.", es="Ninguna tarjeta coincide con el filtro activo. Modifica el filtro o incluye las suspendidas.", fr="Aucune carte ne correspond au filtre. Modifiez le filtre ou incluez les cartes suspendues.", de="Keine Karte entspricht dem Filter. Bitte Filter oder Ausgesetzte anpassen."),
        "welcome_title": tr(l, it="Sessione clinica pronta", en="Clinical session ready", es="Sesión clínica lista", fr="Session clinique prête", de="Klinische Sitzung bereit"),
        "welcome_body_1": tr(l, it="Generazione progressiva", en="On-demand clinical cases", es="Generación progresiva", fr="Génération progressive", de="Schrittweise Fallerstellung"),
        "welcome_body_strong": tr(l, it="un caso alla volta", en="one case at a time", es="un caso a la vez", fr="un cas à la fois", de="ein Fall nach dem anderen"),
        "welcome_body_2_one": tr(l, it="da", en="from", es="a partir de", fr="à partir de", de="aus"),
        "welcome_body_2": tr(l, it="dalle", en="from", es="a partir de", fr="à partir des", de="aus"),
        "welcome_body_3_one": tr(l, it="flashcard selezionata", en="selected flashcard", es="tarjeta seleccionada", fr="carte sélectionnée", de="ausgewählten Karte"),
        "welcome_body_3": tr(l, it="flashcard selezionate", en="selected flashcards", es="tarjetas seleccionadas", fr="cartes sélectionnées", de="ausgewählten Karten"),
        "welcome_body_4": tr(l, it="Puoi modificare complessità, filtri, fonti e lingua tra un quesito e il successivo.", en="Adjust difficulty, filters, sources, and language at any point between cases.", es="Puedes modificar dificultad, filtros, fuentes e idioma entre casos.", fr="Modifiez difficulté, filtres, sources et langue entre chaque cas.", de="Schwierigkeit, Filter, Quellen und Sprache sind jederzeit anpassbar."),
        "ai_offline_msg": tr(l, it="Configura una chiave API Google Gemini in Impostazioni per avviare la generazione.", en="Configure a Google Gemini API key in Settings to start generating cases.", es="Configura una clave API de Google Gemini en Ajustes para comenzar.", fr="Configurez une clé API Google Gemini dans Réglages pour commencer.", de="Bitte einen Google Gemini API-Schlüssel in den Einstellungen hinterlegen."),
        "btn_reprobe": tr(l, it="Verifica connessione", en="Check connection", es="Comprobar conexión", fr="Vérifier la connexion", de="Verbindung prüfen"),
        "btn_gen_first": tr(l, it="Genera primo quesito", en="Generate first question", es="Generar primera pregunta", fr="Générer la première question", de="Erste Frage erstellen"),
        "generating_q": tr(l, it="Preparazione caso clinico", en="Preparing clinical case", es="Preparando caso clínico", fr="Préparation du cas clinique", de="Klinischer Fall wird erstellt"),
        "btn_cancel_gen": tr(l, it="Annulla", en="Cancel", es="Cancelar", fr="Annuler", de="Abbrechen"),
        "error_q": tr(l, it="Generazione non completata", en="Generation failed", es="Error de generación", fr="Échec de la génération", de="Erstellung fehlgeschlagen"),
        "btn_retry": tr(l, it="Riprova", en="Retry", es="Reintentar", fr="Réessayer", de="Erneut versuchen"),
        "btn_discard": tr(l, it="Rimuovi", en="Remove", es="Eliminar", fr="Supprimer", de="Entfernen"),
        "q_upper": tr(l, it="CASO", en="CASE", es="CASO", fr="CAS", de="FALL"),
        "chief_complaint": tr(l, it="Motivo dell'accesso:", en="Chief complaint:", es="Motivo de consulta:", fr="Motif de consultation :", de="Vorstellungsgrund:"),
        "card_patient_obs": tr(l, it="Quadro obiettivo al letto", en="Bedside visual assessment", es="Valoración visual", fr="Aspect clinique", de="Klinisches Erscheinungsbild"),
        "card_vignette": tr(l, it="Anamnesi e presentazione", en="History & presentation", es="Anamnesis y presentación", fr="Anamnèse et présentation", de="Anamnese & Vorstellung"),
        "btn_key_clues": tr(l, it="Indizi chiave", en="Key clues", es="Pistas clave", fr="Indices clés", de="Schlüsselhinweise"),
        "key_clues_empty": tr(
            l,
            it="Nessun indizio chiave disponibile per questo caso",
            en="No key clues available for this case",
            es="No hay pistas clave disponibles para este caso",
            fr="Aucun indice clé disponible pour ce cas",
            de="Keine Schlüsselhinweise für diesen Fall verfügbar",
        ),
        "btn_highlight": tr(l, it="Evidenzia", en="Highlight", es="Resaltar", fr="Surligner", de="Markieren"),
        "btn_clear_hl": tr(l, it="Pulisci", en="Clear", es="Limpiar", fr="Effacer", de="Löschen"),
        "hl_hint_msg": tr(l, it="Seleziona almeno 3 caratteri nel testo clinico prima di premere Evidenzia.", en="Select at least 3 characters in the clinical text before clicking Highlight.", es="Selecciona al menos 3 caracteres en el texto clínico antes de pulsar Resaltar.", fr="Sélectionnez au moins 3 caractères dans le texte clinique puis cliquez sur Surligner.", de="Markiere zuerst mindestens 3 Zeichen im klinischen Text."),
        "general_inspect": tr(l, it="Ispezione generale:", en="General appearance:", es="Aspecto general:", fr="Aspect général :", de="Allgemeinzustand:"),
        "card_eo": tr(l, it="Esame obiettivo", en="Physical examination", es="Exploración física", fr="Examen clinique", de="Körperliche Untersuchung"),
        "lbl_posture": tr(l, it="Decubito", en="Posture", es="Decúbito", fr="Décubitus", de="Lagerung"),
        "lbl_skin": tr(l, it="Cute e mucose", en="Skin & mucosa", es="Piel y mucosas", fr="Peau et muqueuses", de="Haut & Schleimhäute"),
        "lbl_consc": tr(l, it="Coscienza", en="Consciousness", es="Conciencia", fr="Conscience", de="Bewusstsein"),
        "card_reports": tr(l, it="Accertamenti eseguiti", en="Diagnostic workup", es="Pruebas complementarias", fr="Examens complémentaires", de="Befunde & Diagnostik"),
        "report_lbl": tr(l, it="Referto:", en="Report:", es="Informe:", fr="Compte rendu :", de="Befund:"),
        "report_lbl_lab": tr(l, it="Note di laboratorio:", en="Lab notes:", es="Notas de laboratorio:", fr="Notes de laboratoire :", de="Laborhinweis:"),
        "report_lbl_ega": tr(l, it="Interpretazione:", en="Interpretation:", es="Interpretación:", fr="Interprétation :", de="Beurteilung:"),
        "report_lbl_ecg": tr(l, it="Interpretazione tracciato:", en="ECG interpretation:", es="Interpretación del trazado:", fr="Interprétation du tracé :", de="EKG-Beurteilung:"),
        "report_lbl_imaging": tr(l, it="Referto radiologico:", en="Imaging report:", es="Informe radiológico:", fr="Compte rendu d'imagerie :", de="Bildgebungsbefund:"),
        "report_lbl_microscopy": tr(l, it="Referto anatomo-patologico:", en="Pathology report:", es="Informe anatomopatológico:", fr="Compte rendu anatomopathologique :", de="Pathologiebefund:"),
        "report_lbl_functional": tr(l, it="Referto funzionale:", en="Functional report:", es="Informe funcional:", fr="Compte rendu fonctionnel :", de="Funktionsbefund:"),
        "cat_lab": tr(l, it="Laboratorio", en="Laboratory", es="Laboratorio", fr="Laboratoire", de="Labor"),
        "cat_ega": tr(l, it="Emogasanalisi", en="Blood Gas", es="Gasometría", fr="Gaz du Sang", de="Blutgasanalyse"),
        "cat_ecg": tr(l, it="ECG", en="ECG", es="ECG", fr="ECG", de="EKG"),
        "cat_imaging": tr(l, it="Imaging", en="Imaging", es="Imagen", fr="Imagerie", de="Bildgebung"),
        "cat_microscopy": tr(l, it="Microscopia", en="Microscopy", es="Microscopía", fr="Microscopie", de="Mikroskopie"),
        "cat_functional": tr(l, it="Funzionale", en="Functional", es="Funcional", fr="Fonctionnel", de="Funktion"),
        "ega_extra_params_lbl": tr(l, it="Parametri aggiuntivi (Point-of-Care)", en="Additional Point-of-Care parameters", es="Parámetros adicionales (Point-of-Care)", fr="Paramètres supplémentaires (biologie délocalisée)", de="Zusätzliche Point-of-Care-Parameter"),
        "imaging_findings_lbl": tr(l, it="Segni chiave", en="Key findings", es="Hallazgos clave", fr="Signes clés", de="Leitbefunde"),
        "validated_badge": tr(l, it="VALIDATO", en="VALIDATED", es="VALIDADO", fr="VALIDÉ", de="VALIDIERT"),
        "click_zoom": tr(l, it="clicca per ingrandire", en="click to enlarge", es="clic para ampliar", fr="cliquer pour agrandir", de="zum Vergrößern klicken"),
        "multi_view_note": tr(l, it="proiezioni dello stesso esame", en="complementary views of the same exam", es="proyecciones del mismo estudio", fr="incidences du même examen", de="Ansichten derselben Untersuchung"),
        "card_mcq": tr(l, it="Quesito clinico", en="Clinical question", es="Pregunta clínica", fr="Question clinique", de="Klinische Frage"),
        "mcq_shortcuts": tr(l, it="Tasto destro: escludi opzione • A–E / 1–5 • Invio: conferma • V: soluzione • K: indizi • H: suggerimento", en="Right-click: strike out • A–E / 1–5 • Enter: submit • V: solution • K: clues • H: tip", es="Clic derecho: tachar • A–E / 1–5 • Enter: confirmar • V: solución • K: pistas • H: sugerencia", fr="Clic droit : barrer • A–E / 1–5 • Entrée : valider • V : solution • K : indices • H : conseil", de="Rechtsklick: streichen • A–E / 1–5 • Enter: bestätigen • V: Lösung • K: Hinweise • H: Tipp"),
        "btn_tip": tr(l, it="Suggerimento", en="Clinical hint", es="Sugerencia", fr="Indice clinique", de="Klinischer Hinweis"),
        "btn_reveal": tr(l, it="Mostra soluzione", en="Show solution", es="Ver solución", fr="Voir la solution", de="Lösung anzeigen"),
        "btn_reveal_tip": tr(l, it="Visualizza subito la risposta corretta e il commento differenziale senza rispondere (V)", en="View the correct answer and differential rationale directly (V)", es="Ver la respuesta correcta y explicación sin responder (V)", fr="Afficher la solution et les explications directement (V)", de="Lösung und Begründung direkt anzeigen (V)"),
        "reveal_confirm_hint": tr(
            l,
            it="Premi di nuovo V entro 3 s per mostrare la soluzione.",
            en="Press V again within 3s to reveal the solution.",
            es="Pulsa V de nuevo en 3 s para ver la solución.",
            fr="Appuyez à nouveau sur V dans les 3 s pour afficher la solution.",
            de="V innerhalb von 3 s erneut drücken, um die Lösung anzuzeigen.",
        ),
        "btn_submit": tr(l, it="Conferma risposta", en="Submit answer", es="Confirmar respuesta", fr="Valider la réponse", de="Antwort bestätigen"),
        "badge_correct": tr(l, it="Corretta", en="Correct", es="Correcta", fr="Correcte", de="Richtig"),
        "badge_yours": tr(l, it="Tua scelta", en="Your choice", es="Tu elección", fr="Votre choix", de="Deine Wahl"),
        "res_direct": tr(l, it="Soluzione consultata — Risposta corretta:", en="Solution viewed — Correct answer:", es="Solución consultada — Respuesta correcta:", fr="Solution consultée — Bonne réponse :", de="Lösung angesehen — Richtige Antwort:"),
        "res_ok": tr(l, it="Risposta corretta", en="Correct answer", es="Respuesta correcta", fr="Bonne réponse", de="Richtige Antwort"),
        "res_wrong": tr(l, it="Risposta errata", en="Incorrect answer", es="Respuesta incorrecta", fr="Réponse incorrecte", de="Falsche Antwort"),
        "res_corr_is": tr(l, it="— Risposta corretta:", en="— Correct answer:", es="— Respuesta correcta:", fr="— Bonne réponse :", de="— Richtige Antwort:"),
        "card_pearl": tr(l, it="Discussione clinica", en="Clinical discussion", es="Discusión clínica", fr="Discussion clinique", de="Klinische Diskussion"),
        "pearl_lbl": tr(l, it="Punto chiave:", en="Key takeaway:", es="Punto clave:", fr="Point clé :", de="Kernaussage:"),
        "synth_lbl": tr(l, it="Inquadramento diagnostico-terapeutico", en="Diagnostic & therapeutic synthesis", es="Síntesis diagnóstico-terapéutica", fr="Synthèse diagnostique et thérapeutique", de="Diagnostisch-therapeutische Übersicht"),
        "card_link_lbl": tr(l, it="Riferimento alla flashcard:", en="Flashcard concept:", es="Concepto de la tarjeta:", fr="Notion de la flashcard :", de="Kartenbezug:"),
        "card_origin": tr(l, it="Flashcard di origine", en="Source flashcards", es="Tarjetas de origen", fr="Flashcards d'origine", de="Quellkarten"),
        "btn_open_browse": tr(l, it="Apri in Sfoglia", en="Open in Browse", es="Abrir en Explorar", fr="Ouvrir dans Parcourir", de="In Verwaltung öffnen"),
        "card_sources": tr(l, it="Fonti cliniche di riferimento", en="Clinical references", es="Fuentes clínicas de referencia", fr="Références cliniques", de="Klinische Quellen"),
        "web_grounding_unavailable": tr(l, it="Verifica Web non disponibile per questo quesito (generato da flashcard/fonti locali).", en="Web verification unavailable for this question (generated from flashcards/local sources).", es="Verificación web no disponible para esta pregunta (generada desde tarjetas/fuentes locales).", fr="Vérification web indisponible pour cette question (générée à partir des cartes/sources locales).", de="Web-Prüfung für diese Frage nicht verfügbar (aus Karten/lokalen Quellen erstellt)."),
        "rag_grounding_unavailable": tr(l, it="Nessun estratto pertinente trovato nei documenti locali (RAG) per questo quesito (generato dalla sola flashcard).", en="No matching excerpt found in local RAG documents for this question (generated from the flashcard alone).", es="No se encontraron extractos relevantes en los documentos locales (RAG) para esta pregunta (generada solo desde la tarjeta).", fr="Aucun extrait pertinent trouvé dans les documents locaux (RAG) pour cette question (générée à partir de la flashcard seule).", de="Kein passender Auszug in den lokalen RAG-Dokumenten für diese Frage gefunden (nur aus der Karteikarte erstellt)."),
        "btn_open_src": tr(l, it="Apri fonte", en="Open source", es="Abrir fuente", fr="Ouvrir la source", de="Quelle öffnen"),
        "show_web_brief": tr(l, it="Mostra sintesi delle evidenze", en="Show evidence summary", es="Mostrar resumen de evidencia", fr="Afficher la synthèse", de="Evidenzübersicht anzeigen"),
        "show_excerpt": tr(l, it="Mostra estratto", en="Show excerpt", es="Mostrar extracto", fr="Afficher l'extrait", de="Auszug anzeigen"),
        "card_tutor": tr(l, it="Approfondimento con Tutor clinico", en="Clinical Tutor discussion", es="Consulta con Tutor clínico", fr="Discussion avec le Tuteur clinique", de="Klinischer Tutor"),
        "tutor_chip_1": tr(l, it="Perché le altre opzioni sono escluse?", en="Why are the other options ruled out?", es="¿Por qué se descartan las demás opciones?", fr="Pourquoi les autres options sont-elles exclues ?", de="Warum scheiden die anderen Optionen aus?"),
        "tutor_chip_2": tr(l, it="Gold standard diagnostico e terapeutico", en="Diagnostic & therapeutic gold standard", es="Estándar diagnóstico y terapéutico", fr="Gold standard diagnostique et thérapeutique", de="Diagnostischer & therapeutischer Goldstandard"),
        "tutor_chip_3": tr(l, it="Meccanismo fisiopatologico chiave", en="Key pathophysiological mechanism", es="Mecanismo fisiopatológico clave", fr="Mécanisme physiopathologique clé", de="Zentraler Pathomechanismus"),
        "tutor_thinking": tr(l, it="Elaborazione risposta in corso...", en="Preparing clinical response...", es="Preparando respuesta...", fr="Rédaction de la réponse...", de="Antwort wird erstellt..."),
        "tutor_placeholder": tr(l, it="Poni una domanda su diagnosi differenziale, soglie o linee guida...", en="Ask about differential diagnosis, cutoffs, or guidelines...", es="Pregunta sobre diagnóstico diferencial, umbrales o guías...", fr="Posez une question sur les diagnostics différentiels ou recommandations...", de="Frage zu Differenzialdiagnosen, Grenzwerten oder Leitlinien..."),
        "btn_ask": tr(l, it="Invia", en="Send", es="Enviar", fr="Envoyer", de="Senden"),
        "btn_prev": tr(l, it="Precedente", en="Previous", es="Anterior", fr="Précédent", de="Zurück"),
        "btn_edit_params": tr(l, it="Parametri", en="Parameters", es="Parámetros", fr="Paramètres", de="Parameter"),
        "btn_finish": tr(l, it="Termina sessione", en="End session", es="Finalizar sesión", fr="Terminer la session", de="Sitzung beenden"),
        "sum_title": tr(l, it="Riepilogo della sessione", en="Session summary", es="Resumen de la sesión", fr="Résumé de la session", de="Sitzungsübersicht"),
        "sum_continue": tr(l, it="Nuovo quesito", en="New question", es="Nueva pregunta", fr="Nouvelle question", de="Neue Frage"),
        "sum_back": tr(l, it="Torna ai quesiti", en="Back to questions", es="Volver a preguntas", fr="Retour aux questions", de="Zurück zu den Fragen"),
        "kpi_acc": tr(l, it="Accuratezza", en="Accuracy", es="Precisión", fr="Précision", de="Genauigkeit"),
        "kpi_corr": tr(l, it="Corrette", en="Correct", es="Correctas", fr="Correctes", de="Richtig"),
        "kpi_wrong": tr(l, it="Errate", en="Incorrect", es="Incorrectas", fr="Incorrectes", de="Falsch"),
        "kpi_rev": tr(l, it="Soluzioni consultate", en="Solutions viewed", es="Soluciones consultadas", fr="Solutions consultées", de="Angesehene Lösungen"),
        "kpi_rev_sub": tr(l, it="consultate senza risposta", en="viewed without answering", es="vistas sin responder", fr="vues sans répondre", de="ohne Antwort angesehen"),
        "kpi_unans": tr(l, it="In sospeso", en="Unfinished", es="Pendientes", fr="En suspens", de="Offen"),
        "sum_by_spec": tr(l, it="Rendimento per area clinica", en="Performance by specialty", es="Rendimiento por especialidad", fr="Performance par spécialité", de="Leistung nach Fachgebiet"),
        "sum_missed": tr(l, it="Quesiti da rivedere", en="Questions to review", es="Preguntas para revisar", fr="Questions à revoir", de="Fragen zur Wiederholung"),
        "sum_show_browse": tr(l, it="Apri carte in Sfoglia", en="Open cards in Browse", es="Abrir tarjetas en Explorar", fr="Ouvrir dans Parcourir", de="Karten in Verwaltung öffnen"),
        "sum_no_errors": tr(l, it="Nessun errore nei quesiti completati.", en="No errors in answered questions.", es="Sin errores en las preguntas respondidas.", fr="Aucune erreur sur les questions complétées.", de="Keine Fehler in den beantworteten Fragen."),
        "sum_unans_title": tr(l, it="Quesiti non ancora completati", en="Unfinished questions", es="Preguntas pendientes", fr="Questions non terminées", de="Offene Fragen"),
        "btn_review": tr(l, it="Rivedi", en="Review", es="Revisar", fr="Revoir", de="Ansehen"),
        "close_image": tr(l, it="Chiudi immagine", en="Close image", es="Cerrar imagen", fr="Fermer l'image", de="Bild schließen"),
        "diff_beg_short": tr(l, it="Principiante", en="Beginner", es="Principiante", fr="Débutant", de="Einsteiger"),
        "diff_int_short": tr(l, it="Intermedio", en="Intermediate", es="Intermedio", fr="Intermédiaire", de="Mittel"),
        "diff_exp_short": tr(l, it="Esperto", en="Expert", es="Experto", fr="Expert", de="Experte"),
        "vit_bp": tr(l, it="PA", en="BP", es="TA", fr="PA", de="RR"),
        "vit_map": tr(l, it="PAM", en="MAP", es="PAM", fr="PAM", de="MAD"),
        "vit_hr": tr(l, it="FC", en="HR", es="FC", fr="FC", de="HF"),
        "vit_rr": tr(l, it="FR", en="RR", es="FR", fr="FR", de="AF"),
        "vit_rr_unit": tr(l, it="atti/min", en="breaths/min", es="resp/min", fr="cycles/min", de="/min"),
        "vit_temp": tr(l, it="TC", en="Temp", es="Tª", fr="T°", de="Temp"),
        "vit_reg": tr(l, it="Regolare", en="Regular", es="Regular", fr="Régulier", de="Regelmäßig"),
        "vit_ra": tr(l, it="aria ambiente", en="room air", es="aire ambiente", fr="air ambiant", de="Raumluft"),
        "vit_nd": tr(l, it="N/D", en="N/A", es="N/D", fr="N/D", de="k.A."),
        "vit_crit": tr(l, it="CRITICO", en="CRITICAL", es="CRÍTICO", fr="CRITIQUE", de="KRITISCH"),
        "vit_alt": tr(l, it="ALTERATO", en="ABNORMAL", es="ALTERADO", fr="ALTÉRÉ", de="AUFFÄLLIG"),
        "vit_norm": tr(l, it="NORMALE", en="NORMAL", es="NORMAL", fr="NORMAL", de="NORMAL"),
        "vit_hypox": tr(l, it="IPOSSIEMIA", en="HYPOXEMIA", es="HIPOXEMIA", fr="HYPOXÉMIE", de="HYPOXÄMIE"),
        "vit_low_o2": tr(l, it="RIDOTTA", en="REDUCED", es="REDUCIDA", fr="RÉDUITE", de="VERMINDERT"),
        "vit_feb": tr(l, it="FEBBRILE", en="FEBRILE", es="FEBRIL", fr="FÉBRILE", de="FIEBERHAFT"),
        "vit_hypo": tr(l, it="IPOTERMIA", en="HYPOTHERMIA", es="HIPOTERMIA", fr="HYPOTHERMIE", de="HYPOTHERMIE"),
        "vit_subfeb": tr(l, it="SUBFEBBRILE", en="SUBFEBRILE", es="SUBFEBRIL", fr="SUBFÉBRILE", de="SUBFEBRIL"),
        "vit_afeb": tr(l, it="APIRETICO", en="AFEBRILE", es="AFEBRIL", fr="APYRÉTIQUE", de="FIEBERFREI"),
        "vit_drowsy": tr(l, it="SOPORE", en="DROWSY", es="SOMNOLIENTO", fr="SOMNOLENT", de="SOMNOLENT"),
        "vit_intact": tr(l, it="INTEGRO", en="INTACT", es="ÍNTEGRO", fr="INTACT", de="INTAKT"),
        "th_param": tr(l, it="Parametro", en="Parameter", es="Parámetro", fr="Paramètre", de="Parameter"),
        "th_value": tr(l, it="Valore", en="Value", es="Valor", fr="Valeur", de="Wert"),
        "th_unit": tr(l, it="Unità", en="Unit", es="Unidad", fr="Unité", de="Einheit"),
        "th_ref": tr(l, it="Riferimento", en="Reference", es="Referencia", fr="Référence", de="Referenz"),
        "th_flag": tr(l, it="Esito", en="Flag", es="Estado", fr="Statut", de="Bewertung"),
        "flag_norm": tr(l, it="Normale", en="Normal", es="Normal", fr="Normal", de="Normal"),
        "flag_crit": tr(l, it="‼ CRITICO", en="‼ CRITICAL", es="‼ CRÍTICO", fr="‼ CRITIQUE", de="‼ KRITISCH"),
        "flag_pos": tr(l, it="+ POSITIVO", en="+ POSITIVE", es="+ POSITIVO", fr="+ POSITIF", de="+ POSITIV"),
        "flag_neg": tr(l, it="Negativo", en="Negative", es="Negativo", fr="Négatif", de="Negativ"),
        "flag_high": tr(l, it="↑ ALTO", en="↑ HIGH", es="↑ ALTO", fr="↑ ÉLEVÉ", de="↑ HOCH"),
        "flag_low": tr(l, it="↓ BASSO", en="↓ LOW", es="↓ BAJO", fr="↓ BAS", de="↓ NIEDRIG"),
        "age_years": tr(l, it="anni", en="years", es="años", fr="ans", de="Jahre"),
        "age_month": tr(l, it="mese", en="month", es="mes", fr="mois", de="Monat"),
        "age_months": tr(l, it="mesi", en="months", es="meses", fr="mois", de="Monate"),
        "age_week": tr(l, it="settimana", en="week", es="semana", fr="semaine", de="Woche"),
        "age_weeks": tr(l, it="settimane", en="weeks", es="semanas", fr="semaines", de="Wochen"),
        "age_day": tr(l, it="giorno", en="day", es="día", fr="jour", de="Tag"),
        "age_days": tr(l, it="giorni", en="days", es="días", fr="jours", de="Tage"),
        "patient_fallback": tr(l, it="Paziente", en="Patient", es="Paciente", fr="Patient", de="Patient"),
        "dept_fallback": tr(l, it="Area Clinica", en="Clinical Care", es="Área Clínica", fr="Service Clinique", de="Klinik"),
        "spec_fallback": tr(l, it="Medicina Clinica", en="Clinical Medicine", es="Medicina Clínica", fr="Médecine Clinique", de="Klinische Medizin"),
        "exam_fallback": tr(l, it="Esame", en="Exam", es="Estudio", fr="Examen", de="Untersuchung"),
        "diag_uo_fallback": tr(l, it="Diagnostica", en="Diagnostics", es="Diagnóstico", fr="Diagnostic", de="Diagnostik"),
        "img_fallback": tr(l, it="Immagine clinica", en="Clinical image", es="Imagen clínica", fr="Image clinique", de="Klinisches Bild"),
        "pe_finding_fallback": tr(l, it="Reperto obiettivo", en="Physical exam finding", es="Hallazgo físico", fr="Signe clinique", de="Untersuchungsbefund"),
        "page_short": tr(l, it="Pag.", en="p.", es="Pág.", fr="p.", de="S."),
        "q_singular": tr(l, it="quesito", en="question", es="pregunta", fr="question", de="Frage"),
        "q_plural": tr(l, it="quesiti", en="questions", es="preguntas", fr="questions", de="Fragen"),
        "kpi_unans_sub": tr(l, it="riprendibili in qualsiasi momento", en="can be resumed anytime", es="pueden retomarse en cualquier momento", fr="peuvent être reprises à tout moment", de="jederzeit fortsetzbar"),
        "media_source_link": tr(l, it="Fonte originale", en="Original source", es="Fuente original", fr="Source originale", de="Originalquelle"),
        "legal_disclaimer": tr(
            l,
            it="Solo uso didattico — Contenuti generati da AI (Google Gemini), non costituiscono parere medico o diagnosi clinica.",
            en="Educational use only — AI-generated content (Google Gemini); not medical advice or clinical diagnosis.",
            es="Solo uso educativo — Contenido generado por IA (Google Gemini); no constituye consejo médico ni diagnóstico.",
            fr="Usage éducatif uniquement — Contenu généré par IA (Google Gemini) ; ne constitue pas un avis médical.",
            de="Nur zu Ausbildungszwecken — KI-generierte Inhalte (Google Gemini); keine medizinische Beratung oder Diagnose.",
        ),
        "support_title": tr(
            l,
            it="ClinSym ti sta aiutando nello studio?",
            en="Is ClinSym helping you study?",
            es="¿ClinSym te está ayudando a estudiar?",
            fr="ClinSym vous aide-t-il dans vos révisions ?",
            de="Hilft dir ClinSym beim Lernen?",
        ),
        "support_body": tr(
            l,
            it="ClinSym for Anki è gratuito e open source, sviluppato nel tempo libero. Se ti è utile per preparare gli esami, un piccolo caffè aiuta a mantenerlo aggiornato.",
            en="ClinSym for Anki is free and open source, built independently. If it helps you prepare for your exams, buying me a coffee supports ongoing updates.",
            es="ClinSym for Anki es gratuito y de código abierto. Si te ayuda a preparar tus exámenes, invitarme a un café apoya su mantenimiento y mejoras.",
            fr="ClinSym for Anki est gratuit et open source. S'il vous aide à préparer vos examens, m'offrir un café soutient son développement continu.",
            de="ClinSym for Anki ist kostenlos und Open Source. Wenn es dir bei der Prüfungsvorbereitung hilft, unterstützt ein Kaffee die Weiterentwicklung.",
        ),
        "support_cta": tr(
            l,
            it="Offrimi un caffè",
            en="Buy me a coffee",
            es="Invítame a un café",
            fr="M'offrir un café",
            de="Spendier mir einen Kaffee",
        ),
        "support_short": tr(
            l,
            it="Sostieni ClinSym",
            en="Support ClinSym",
            es="Apoya ClinSym",
            fr="Soutenir ClinSym",
            de="ClinSym unterstützen",
        ),
        "github_lbl": "GitHub",
        "aria_q_rail": tr(
            l,
            it="Navigazione quesiti",
            en="Question navigation",
            es="Navegación de preguntas",
            fr="Navigation des questions",
            de="Fragennavigation",
        ),
        "aria_options_group": tr(
            l,
            it="Opzioni di risposta",
            en="Answer options",
            es="Opciones de respuesta",
            fr="Options de réponse",
            de="Antwortoptionen",
        ),
        "aria_strike_opt": tr(
            l,
            it="Escludi opzione",
            en="Strike out option",
            es="Tachar opción",
            fr="Barrer l'option",
            de="Option durchstreichen",
        ),
        "aria_status_correct": tr(
            l,
            it="Risposta corretta",
            en="Correct answer",
            es="Respuesta correcta",
            fr="Bonne réponse",
            de="Richtige Antwort",
        ),
        "aria_status_wrong": tr(
            l,
            it="Risposta errata",
            en="Incorrect answer",
            es="Respuesta incorrecta",
            fr="Réponse incorrecte",
            de="Falsche Antwort",
        ),
        "aria_status_revealed": tr(
            l,
            it="Soluzione consultata",
            en="Solution viewed",
            es="Solución consultada",
            fr="Solution consultée",
            de="Lösung angesehen",
        ),
        "aria_status_generating": tr(
            l,
            it="In generazione",
            en="Generating",
            es="Generando",
            fr="En génération",
            de="Wird erstellt",
        ),
        "aria_status_error": tr(
            l,
            it="Errore di generazione",
            en="Generation error",
            es="Error de generación",
            fr="Erreur de génération",
            de="Erstellungsfehler",
        ),
        "aria_status_pending": tr(
            l,
            it="Non completato",
            en="Unfinished",
            es="Pendiente",
            fr="En attente",
            de="Offen",
        ),
    }
