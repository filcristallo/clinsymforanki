# ClinSym for Anki — Configuration

Opening **Tools → Add-ons → Config** launches the graphical **ClinSym Settings** dialog (also accessible from **Tools → ClinSym → ClinSym Settings...** and **Browse → ClinSym → ClinSym Settings...**).

## Main parameters

- `ui_language`: Add-on interface language (`"auto"`, `"en"`, `"it"`, `"es"`, `"fr"`, `"de"`). Default: `"auto"` (automatically matches Anki's interface language among supported languages, otherwise falls back to `"en"`).
- `question_language`: Language for generated clinical vignettes, options, rationales, and AI Tutor replies (`"auto"` follows `ui_language`, or explicitly `"en"`, `"it"`, `"es"`, `"fr"`, `"de"`). Also editable live in *Session parameters*.
- `theme_mode`: Theme for ClinSym windows (`"auto"` follows Anki Light/Dark mode, `"light"`, `"dark"`).
- `ui_scale`: Default text and UI control scaling (`"compact"` 90%, `"normal"` 100%, `"large"` 115%, `"xlarge"` 130%).
- `gemini_api_key`: Google Gemini API key (`gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite`, etc.). Stored exclusively in `user_files/settings.json` with private `0600` permissions (never written to `meta.json`).
- `selected_model`: Active Google Gemini model (e.g., `"gemini::gemini-2.5-flash"`).
- `gemini_web_search_enabled`: Enables native Google Search Grounding on Gemini models to verify clinical guidelines and official medical references without web scraping.
- `thinking_mode` / `thinking_level`: Enables extended reasoning (`low`, `medium`, `high`) on compatible Gemini models.
- `guideline_profile`: Clinical guideline profile (`"auto"`, `"it_eu"`, `"us_msd"`, `"uk_nice"`, `"intl_who"`). Default: `"auto"` (`"it_eu"` when Italian, otherwise `"intl_who"`).
- `guideline_conflict_mode`: Conflict policy between regional guidelines and other sources (`"local_priority"`, `"active_comparison"`).
- `default_source_mode`: Default source mode (`"hybrid"`, `"cards_only"`, `"cards_rag"`). Saved automatically when changed in *Session parameters*.
- `default_difficulty`: Default difficulty (`"Principiante"`, `"Intermedio"`, `"Esperto"`). Saved automatically when changed in *Session parameters*.
- `default_question_type`: Default question focus (`"mixed"`, `"diagnosis"`, `"workup"`, `"therapy"`, `"mechanism"`). Saved automatically when changed in *Session parameters*.
- `default_card_filter`: Default card state filter (`"all"`, `"lapsed"`, `"new_learning"`, `"mature"`). Editable in **ClinSym Settings → Language & Interface** and overridable per session in *Session parameters*.
- `exclude_suspended`: Independent filter to exclude suspended cards alongside any card filter (default: `true`). Editable in **ClinSym Settings → Language & Interface** and overridable per session in *Session parameters*.
- `default_sampling_strategy`: Card sampling strategy (`"spread"`, `"lapses_first"`, `"random"`, `"order"`). Saved automatically when changed in *Session parameters*.
- `open_access_media_enabled`: Fetches Open-Access diagnostic images/ECGs/imaging with reusable pattern-level local caching.
- `browser_toolbar_button`: Shows the quick **ClinSym** button in Anki's Browse window.
- `browser_shortcut`: Keyboard shortcut in Anki's Browse window (default `"Ctrl+Shift+K"`, `Cmd+Shift+K` on macOS).
- `single_key_shortcuts`: Enables single-key keyboard shortcuts (`A`–`E`, `1`–`5`, `P`, `K`, `H`, `V`) inside the ClinSym QBank window (default: `true`).
- `active_doc_hashes`: List of active local RAG clinical document hashes managed from **Local Clinical Sources (RAG)**.
