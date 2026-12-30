# ClinSym for Anki — Configurazione

Puoi modificare tutte le impostazioni graficamente da **Strumenti → ClinSym → Impostazioni** oppure dalla finestra **Sfoglia (Browse) → ClinSym → Impostazioni**.

## Parametri principali

- `ui_language`: Lingua dell'interfaccia dell'add-on (`"auto"`, `"en"`, `"it"`, `"es"`, `"fr"`, `"de"`). Predefinito: `"auto"` (rileva automaticamente la lingua di Anki tra quelle supportate, altrimenti `"en"`).
- `question_language`: Lingua dei quesiti clinici e del Tutor AI (`"auto"` usa la lingua dell'add-on, oppure `"it"`, `"en"`, `"es"`, `"fr"`, `"de"`). Modificabile anche live nei *Parametri della sessione*.
- `theme_mode`: Tema delle finestre ClinSym (`"auto"` si sincronizza con Anki, `"light"`, `"dark"`).
- `ui_scale`: Dimensione predefinita di testi e controlli interfaccia (`"compact"` 90%, `"normal"` 100%, `"large"` 115%, `"xlarge"` 130%).
- `gemini_api_key`: Chiave API per Google Gemini (`gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, ecc.). Salvata esclusivamente in `user_files/settings.json` con permessi privati `0600` (mai in `meta.json`).
- `selected_model`: Modello Google Gemini attivo (es. `"gemini::gemini-2.5-flash"`).
- `gemini_web_search_enabled`: Abilita la ricerca web nativa (Google Search Grounding) dei modelli Gemini per verificare linee guida e fonti mediche ufficiali senza scraping.
- `thinking_mode` / `thinking_level`: Attiva il ragionamento esteso (`low`, `medium`, `high`) sui modelli Gemini compatibili.
- `guideline_profile`: Profilo linee guida cliniche (`"auto"`, `"it_eu"`, `"us_msd"`, `"uk_nice"`, `"intl_who"`). Predefinito: `"auto"` (`"it_eu"` se italiano, altrimenti `"intl_who"`).
- `guideline_conflict_mode`: Gestione conflitti tra linee guida regionali e altre fonti (`"local_priority"`, `"active_comparison"`).
- `default_source_mode`: Modalità fonti predefinita (`"hybrid"`, `"cards_only"`, `"cards_rag"`).
- `default_difficulty`: Complessità predefinita (`"Principiante"`, `"Intermedio"`, `"Esperto"`).
- `default_question_type`: Tipologia quesiti (`"mixed"`, `"diagnosis"`, `"workup"`, `"therapy"`, `"mechanism"`).
- `default_card_filter`: Filtro stato carte predefinito (`"all"`, `"lapsed"`, `"new_learning"`, `"mature"`).
- `exclude_suspended`: Filtro indipendente per escludere le carte sospese in combinazione con qualsiasi filtro (predefinito: `true`).
- `default_sampling_strategy`: Strategia di campionamento (`"spread"`, `"lapses_first"`, `"random"`, `"order"`).
- `open_access_media_enabled`: Recupera immagini cliniche/ECG/imaging reali Open Access con cache riutilizzabile per pattern clinico.
- `browser_toolbar_button`: Mostra il pulsante rapido **ClinSym** nella finestra Sfoglia.
- `browser_shortcut`: Scorciatoia da tastiera nella finestra Sfoglia (default `"Ctrl+Shift+K"`, su macOS `Cmd+Shift+K`).
- `active_doc_hashes`: Lista degli hash dei documenti clinici locali (RAG) attualmente attivi, gestita da **Fonti Cliniche Locali (RAG)**.
