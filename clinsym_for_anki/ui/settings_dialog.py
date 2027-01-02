"""
Reorganized Native Qt Settings Dialog for ClinSym for Anki (3 clean tabs, QScrollArea + QGridLayout — zero macOS overlap):
1. Motore AI e Fonti: Google Gemini API Key + Verifica, Active Gemini Model, Thinking Mode & Level,
   Gemini Native Web Search (Google Search Grounding), Regional Clinical Guidelines profile & conflict policy.
2. Lingua e Interfaccia: Add-on UI language (`ui_language`), Default question language (`question_language`),
   Theme (`auto`/`light`/`dark`), UI & text scale (4 presets), Browser button & shortcut.
3. Cache e Dati: Strictly bounded & reusable local caches — Last 10 sessions, Open-Access clinical images
   (canonical pattern cache, max 80 LRU), Local RAG documents.
"""

from __future__ import annotations

from typing import Any

from aqt.qt import (  # type: ignore
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    pyqtSignal,
)
from aqt.utils import askUser, openLink, showWarning, tooltip  # type: ignore

from ..core.clinical_guidelines import (
    GUIDELINE_PROFILES,
    get_conflict_mode_label,
    get_conflict_mode_tooltip,
    get_guideline_profile_label,
)
from ..core.i18n import SUPPORTED_LANGUAGES, is_singular, normalize_lang, normalize_question_lang, tr
from ..core.llm_client import LLMClient, LLMRequestCancelledError, THINKING_LEVELS, format_model_display_name
from ..core.logging_utils import log_exception
from ..core.storage import (
    MAX_STORED_SESSIONS,
    SESSIONS_DIR,
    clear_all_sessions,
    format_bytes_human,
    get_directory_size_bytes,
    load_raw_settings,
    load_session_history,
    load_settings,
    update_settings,
)
from . import SERVICES, get_services
from .theme import (
    clamp_dialog_to_screen,
    configure_combo_box,
    configure_tab_widget,
    exec_dialog,
    get_scoped_dialog_stylesheet,
    get_status_hex,
    get_ui_scale_factor,
    get_ui_scale_labels,
    is_dark_mode,
    load_clinsym_icon,
    normalize_ui_scale,
    qt_dialog_accepted,
    qt_text,
    set_expanding_label,
    set_plain_text_format,
    wrap_in_scroll_area,
)
from .workers import CancellableLLMWorker


def _thinking_level_label(lv: str, lang: str) -> str:
    if lv == "low":
        return tr(lang, it="Basso", en="Low", es="Bajo", fr="Faible", de="Niedrig")
    if lv == "high":
        return tr(lang, it="Alto", en="High", es="Alto", fr="Élevé", de="Hoch")
    return tr(lang, it="Medio", en="Medium", es="Medio", fr="Moyen", de="Mittel")


class _VerifyWorker(CancellableLLMWorker):
    """Isolated background Google Gemini API verifier (never mutates global SERVICES.llm)."""

    done = pyqtSignal(int, dict)

    def __init__(self, req_id: int, draft_settings: dict[str, Any]) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.draft_settings = dict(draft_settings)

    def run(self) -> None:
        probe: LLMClient | None = None
        try:
            if self._stop_event.is_set():
                return
            probe = LLMClient()
            if not self._attach_llm(probe):
                probe = None
                return
            probe.configure_from_settings(self.draft_settings)
            st = probe.check_status(timeout=4.0, force_refresh=True, stop_event=self._stop_event)
            if self._stop_event.is_set():
                return
            thinking_map: dict[str, bool] = {}
            for m in (st.get("chat_models") or [])[:40]:
                try:
                    thinking_map[str(m)] = bool(probe.supports_thinking(str(m)))
                except Exception:
                    thinking_map[str(m)] = False
            st["thinking_support"] = thinking_map
            if not self._stop_event.is_set():
                self.done.emit(self.req_id, st)
        except LLMRequestCancelledError:
            return
        except Exception as exc:
            if not self._stop_event.is_set():
                self.done.emit(
                    self.req_id,
                    {
                        "online": False,
                        "gemini_online": False,
                        "chat_models": [],
                        "gemini_models": [],
                        "has_semantic_embed": False,
                        "embed_model_name": "bm25_only",
                        "gemini_error": str(exc),
                        "thinking_support": {},
                    },
                )
        finally:
            self._detach_llm()
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass


class SettingsDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.raw_settings = load_raw_settings()
        self.settings = load_settings()
        self.lang = normalize_lang(self.settings.get("ui_language", "it"))
        self.dark = is_dark_mode(self.settings)
        self.ui_scale = normalize_ui_scale(self.settings.get("ui_scale", "normal"))
        self._sf = get_ui_scale_factor(self.settings)
        self._ctrl_h = max(32, int(round(34 * self._sf)))
        self._chk_h = max(26, int(round(28 * self._sf)))
        self._verify_req_id = 0
        self._verify_worker: _VerifyWorker | None = None
        self._closing = False
        self._chat_models: list[str] = []
        self._thinking_support: dict[str, bool] = {}

        self.setWindowTitle(tr(self.lang, it="ClinSym — Impostazioni", en="ClinSym — Settings", es="ClinSym — Ajustes", fr="ClinSym — Paramètres", de="ClinSym — Einstellungen"))
        icon = load_clinsym_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        self.setMinimumSize(620, 480)
        clamp_dialog_to_screen(self, int(round(780 * self._sf)), int(round(700 * self._sf)))
        self.setStyleSheet(get_scoped_dialog_stylesheet(self.dark, self.ui_scale))

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        tabs = QTabWidget(self)
        configure_tab_widget(tabs)
        root.addWidget(tabs, 1)

        tabs.addTab(
            wrap_in_scroll_area(self._build_ai_tab()),
            qt_text(tr(self.lang, it="Motore AI e Fonti", en="AI Engine & Sources", es="Motor IA y Fuentes", fr="Moteur IA et Sources", de="KI-Engine & Quellen")),
        )
        tabs.addTab(
            wrap_in_scroll_area(self._build_ui_tab()),
            qt_text(tr(self.lang, it="Lingua e Interfaccia", en="Language & Interface", es="Idioma e Interfaz", fr="Langue et Interface", de="Sprache & Oberfläche")),
        )
        tabs.addTab(
            wrap_in_scroll_area(self._build_cache_tab()),
            qt_text(tr(self.lang, it="Cache e Dati", en="Cache & Data", es="Caché y Datos", fr="Cache et Données", de="Cache & Daten")),
        )

        foot = QHBoxLayout()
        btn_cancel = QPushButton(qt_text(tr(self.lang, it="Annulla", en="Cancel", es="Cancelar", fr="Annuler", de="Abbrechen")))
        btn_cancel.setMinimumHeight(self._ctrl_h)
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton(qt_text(tr(self.lang, it="Salva Impostazioni", en="Save Settings", es="Guardar Ajustes", fr="Enregistrer", de="Einstellungen speichern")))
        btn_save.setProperty("primary", "true")
        btn_save.setMinimumHeight(self._ctrl_h)
        btn_save.clicked.connect(self._on_save)
        foot.addStretch(1)
        foot.addWidget(btn_cancel)
        foot.addWidget(btn_save)
        root.addLayout(foot)

        self._run_verify()

    def _new_grid(self, parent: QGroupBox) -> QGridLayout:
        """Zero-overlap 2-column QGridLayout (eliminates macOS Qt6 QFormLayout squishing)."""
        g = QGridLayout(parent)
        g.setHorizontalSpacing(14)
        g.setVerticalSpacing(max(10, int(round(12 * self._sf))))
        g.setContentsMargins(12, 10, 12, 12)
        g.setColumnStretch(0, 0)
        g.setColumnStretch(1, 1)
        return g

    def _add_grid_row(self, grid: QGridLayout, row: int, label_text: str, widget: Any, *, min_h: int | None = None) -> None:
        h = min_h if min_h is not None else self._ctrl_h
        if label_text:
            lbl = QLabel(label_text)
            lbl.setMinimumHeight(min(h, self._chk_h))
            try:
                lbl.setBuddy(widget)
            except Exception:
                pass
            grid.addWidget(lbl, row, 0)
            grid.addWidget(widget, row, 1)
        else:
            grid.addWidget(widget, row, 0, 1, 2)
        grid.setRowMinimumHeight(row, h)

    # ------------------------------------------------------------------
    # TAB 1: MOTORE AI (GOOGLE GEMINI + WEB SEARCH + LINEE GUIDA)
    # ------------------------------------------------------------------
    def _build_ai_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)
        lay.setContentsMargins(8, 8, 8, 12)

        g_gem = QGroupBox("Google Gemini API")
        gem_lay = QVBoxLayout(g_gem)
        gem_lay.setSpacing(10)

        row_gm = QHBoxLayout()
        row_gm.setSpacing(8)
        self.inp_gemini_key = QLineEdit(str(self.settings.get("gemini_api_key", "")))
        self.inp_gemini_key.setAccessibleName(
            tr(
                self.lang,
                it="Chiave API Google Gemini",
                en="Google Gemini API key",
                es="Clave API de Google Gemini",
                fr="Clé API Google Gemini",
                de="Google Gemini API-Schlüssel",
            )
        )
        self.inp_gemini_key.setPlaceholderText(
            tr(
                self.lang,
                it="Inserisci la tua chiave API Google Gemini...",
                en="Enter your Google Gemini API key...",
                es="Introduce tu clave API de Google Gemini...",
                fr="Saisissez votre clé API Google Gemini...",
                de="Google Gemini API-Schlüssel eingeben...",
            )
        )
        self.inp_gemini_key.setMinimumHeight(self._ctrl_h)
        echo_mode = getattr(QLineEdit, "EchoMode", QLineEdit)
        self.inp_gemini_key.setEchoMode(echo_mode.Password)
        row_gm.addWidget(self.inp_gemini_key, 1)

        self._key_visible = False
        self.btn_toggle_key = QPushButton(qt_text(tr(self.lang, it="Mostra", en="Show", es="Mostrar", fr="Afficher", de="Anzeigen")))
        self.btn_toggle_key.setMinimumHeight(self._ctrl_h)
        self.btn_toggle_key.clicked.connect(self._toggle_api_key_visibility)
        row_gm.addWidget(self.btn_toggle_key)

        self.btn_gm_verify = QPushButton(qt_text(tr(self.lang, it="Verifica", en="Verify", es="Verificar", fr="Vérifier", de="Prüfen")))
        self.btn_gm_verify.setMinimumHeight(self._ctrl_h)
        self.btn_gm_verify.clicked.connect(self._run_verify)
        row_gm.addWidget(self.btn_gm_verify)
        gem_lay.addLayout(row_gm)

        self.lbl_gm_status = QLabel(
            tr(
                self.lang,
                it="Verifica Google Gemini API in corso...",
                en="Checking Google Gemini API...",
                es="Verificando API de Google Gemini...",
                fr="Vérification de l'API Google Gemini...",
                de="Google Gemini API wird geprüft...",
            )
        )
        set_plain_text_format(self.lbl_gm_status)
        set_expanding_label(self.lbl_gm_status)
        self.lbl_gm_status.setProperty("muted", "true")
        row_gm_info = QHBoxLayout()
        row_gm_info.setSpacing(8)
        row_gm_info.addWidget(self.lbl_gm_status, 1)
        self.btn_ai_studio = QPushButton(
            qt_text(
                tr(
                    self.lang,
                    it="Ottieni chiave API (Google AI Studio)",
                    en="Get API key (Google AI Studio)",
                    es="Obtener clave API (Google AI Studio)",
                    fr="Obtenir une clé API (Google AI Studio)",
                    de="API-Schlüssel abrufen (Google AI Studio)",
                )
            )
        )
        self.btn_ai_studio.setMinimumHeight(self._ctrl_h)
        self.btn_ai_studio.clicked.connect(lambda _c=False: openLink("https://aistudio.google.com/apikey"))
        row_gm_info.addWidget(self.btn_ai_studio)
        gem_lay.addLayout(row_gm_info)

        self.lbl_ai_privacy = QLabel(
            tr(
                self.lang,
                it="Privacy: flashcard selezionate, testo dei documenti RAG e chat Tutor vengono inviati direttamente a Google Gemini con la tua chiave (nessun server proprio; non caricare PHI/PII di pazienti reali).",
                en="Privacy: selected flashcards, RAG document text, and Tutor chat are sent directly to Google Gemini using your key (no developer servers; never upload real patient PHI/PII).",
                es="Privacidad: las tarjetas seleccionadas, el texto de los documentos RAG y el chat Tutor se envían directamente a Google Gemini con tu clave (sin servidores propios; no subas PHI/PII de pacientes reales).",
                fr="Confidentialité : les cartes sélectionnées, le texte des documents RAG et le chat Tuteur sont envoyés directement à Google Gemini avec votre clé (aucun serveur propre ; ne téléversez jamais de PHI/PII de patients réels).",
                de="Datenschutz: ausgewählte Karten, RAG-Dokumenttexte und Tutor-Chats werden direkt mit deinem Schlüssel an Google Gemini gesendet (keine eigenen Server; niemals echte Patienten-PHI/PII hochladen).",
            )
        )
        set_expanding_label(self.lbl_ai_privacy)
        self.lbl_ai_privacy.setProperty("muted", "true")
        gem_lay.addWidget(self.lbl_ai_privacy)

        mod_grid = QGridLayout()
        mod_grid.setHorizontalSpacing(14)
        mod_grid.setVerticalSpacing(max(10, int(round(12 * self._sf))))
        mod_grid.setColumnStretch(0, 0)
        mod_grid.setColumnStretch(1, 1)

        self.cmb_model = QComboBox()
        configure_combo_box(self.cmb_model, min_chars=30, min_height=self._ctrl_h)
        saved_m_init = str(self.settings.get("selected_model") or "").strip()
        if saved_m_init:
            self.cmb_model.addItem(format_model_display_name(saved_m_init), saved_m_init)
        self.cmb_model.currentIndexChanged.connect(self._update_thinking_controls)
        self._add_grid_row(
            mod_grid,
            0,
            tr(self.lang, it="Modello Gemini attivo:", en="Active Gemini model:", es="Modelo Gemini activo:", fr="Modèle Gemini actif :", de="Aktives Gemini-Modell:"),
            self.cmb_model,
        )

        self.chk_think = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Abilita ragionamento esteso (Thinking Mode)",
                    en="Enable extended reasoning (Thinking Mode)",
                    es="Activar razonamiento extendido (Thinking Mode)",
                    fr="Activer le raisonnement étendu (Thinking Mode)",
                    de="Erweitertes Denken aktivieren (Thinking Mode)",
                )
            )
        )
        self.chk_think.setMinimumHeight(self._chk_h)
        self.chk_think.setChecked(bool(self.settings.get("thinking_mode", False)))
        self.chk_think.toggled.connect(self._update_thinking_controls)
        self._add_grid_row(
            mod_grid,
            1,
            tr(self.lang, it="Ragionamento esteso:", en="Extended reasoning:", es="Razonamiento extendido:", fr="Raisonnement étendu :", de="Erweitertes Denken:"),
            self.chk_think,
            min_h=self._chk_h,
        )

        self.cmb_think_lvl = QComboBox()
        configure_combo_box(self.cmb_think_lvl, min_chars=18, min_height=self._ctrl_h)
        for lv in THINKING_LEVELS:
            self.cmb_think_lvl.addItem(_thinking_level_label(lv, self.lang), lv)
        self._select_combo(self.cmb_think_lvl, str(self.settings.get("thinking_level", "medium")))
        self._add_grid_row(
            mod_grid,
            2,
            tr(self.lang, it="Livello ragionamento:", en="Reasoning level:", es="Nivel de razonamiento:", fr="Niveau de raisonnement :", de="Denktiefe:"),
            self.cmb_think_lvl,
        )

        gem_lay.addLayout(mod_grid)
        lay.addWidget(g_gem)

        g_src = QGroupBox(
            qt_text(
                tr(
                    self.lang,
                    it="Ricerca Web Gemini e Linee Guida Cliniche",
                    en="Gemini Web Search & Clinical Guidelines",
                    es="Búsqueda Web Gemini y Guías Clínicas",
                    fr="Recherche Web Gemini et Recommandations Cliniques",
                    de="Gemini-Websuche & Klinische Leitlinien",
                )
            )
        )
        g2 = self._new_grid(g_src)

        self.chk_web_search = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Abilita ricerca web nativa Gemini (Google Search su linee guida e MSD)",
                    en="Enable Gemini native Google Search (clinical guidelines & MSD)",
                    es="Activar búsqueda web nativa de Gemini (guías clínicas y MSD)",
                    fr="Activer la recherche web native Gemini (recommandations et MSD)",
                    de="Native Gemini-Google-Suche aktivieren (Leitlinien & MSD)",
                )
            )
        )
        self.chk_web_search.setMinimumHeight(self._chk_h)
        self.chk_web_search.setChecked(bool(self.settings.get("gemini_web_search_enabled", True)))
        self._add_grid_row(g2, 0, "", self.chk_web_search, min_h=self._chk_h)

        self.cmb_gl_profile = QComboBox()
        configure_combo_box(self.cmb_gl_profile, min_chars=30, min_height=self._ctrl_h)
        self.cmb_gl_profile.addItem(
            tr(
                self.lang,
                it="Automatico (in base alla lingua delle domande)",
                en="Automatic (based on question language)",
                es="Automático (según el idioma de las preguntas)",
                fr="Automatique (selon la langue des questions)",
                de="Automatisch (je nach Sprache der Fragen)",
            ),
            "auto",
        )
        for pk in GUIDELINE_PROFILES:
            self.cmb_gl_profile.addItem(get_guideline_profile_label(pk, self.lang), pk)
        self._select_combo(self.cmb_gl_profile, str(self.raw_settings.get("guideline_profile", "auto")))
        self._add_grid_row(
            g2,
            1,
            tr(self.lang, it="Profilo linee guida:", en="Guideline profile:", es="Perfil de guías clínicas:", fr="Profil de recommandations :", de="Leitlinienprofil:"),
            self.cmb_gl_profile,
        )

        self.cmb_gl_conflict = QComboBox()
        configure_combo_box(self.cmb_gl_conflict, min_chars=26, min_height=self._ctrl_h)
        try:
            from aqt.qt import Qt  # type: ignore
            role_cls = getattr(Qt, "ItemDataRole", Qt)
            tt_role = getattr(role_cls, "ToolTipRole", None)
        except Exception:
            tt_role = None
        for idx_cm, cm_key in enumerate(("local_priority", "active_comparison")):
            self.cmb_gl_conflict.addItem(get_conflict_mode_label(cm_key, self.lang), cm_key)
            if tt_role is not None:
                self.cmb_gl_conflict.setItemData(idx_cm, get_conflict_mode_tooltip(cm_key, self.lang), tt_role)
        self.cmb_gl_conflict.setToolTip(
            get_conflict_mode_tooltip(str(self.settings.get("guideline_conflict_mode", "local_priority")), self.lang)
        )
        self._select_combo(self.cmb_gl_conflict, str(self.settings.get("guideline_conflict_mode", "local_priority")))
        self.cmb_gl_conflict.currentIndexChanged.connect(
            lambda _i=0: self.cmb_gl_conflict.setToolTip(
                get_conflict_mode_tooltip(str(self.cmb_gl_conflict.currentData() or "local_priority"), self.lang)
            )
        )
        self._add_grid_row(
            g2,
            2,
            tr(self.lang, it="Gestione conflitti:", en="Conflict handling:", es="Gestión de conflictos:", fr="Gestion des divergences :", de="Konfliktbehandlung:"),
            self.cmb_gl_conflict,
        )

        self.lbl_embed_info = QLabel(
            tr(
                self.lang,
                it="Verifica ricerca documenti (RAG)...",
                en="Checking document search (RAG)...",
                es="Comprobando búsqueda de documentos (RAG)...",
                fr="Vérification de la recherche documentaire (RAG)...",
                de="Dokumentensuche (RAG) wird geprüft...",
            )
        )
        set_expanding_label(self.lbl_embed_info)
        self.lbl_embed_info.setProperty("muted", "true")
        self._add_grid_row(
            g2,
            3,
            tr(self.lang, it="Documenti locali (RAG):", en="Local documents (RAG):", es="Documentos locales (RAG):", fr="Documents locaux (RAG) :", de="Lokale Dokumente (RAG):"),
            self.lbl_embed_info,
            min_h=self._chk_h,
        )

        lay.addWidget(g_src)
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------
    # TAB 2: LINGUA, ASPETTO E LEGGIBILITÀ
    # ------------------------------------------------------------------
    def _build_ui_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)
        lay.setContentsMargins(8, 8, 8, 12)

        g_lang = QGroupBox(
            qt_text(
                tr(
                    self.lang,
                    it="Lingua dell'Add-on e dei Quesiti",
                    en="Add-on & Question Languages",
                    es="Idioma del complemento y de las preguntas",
                    fr="Langue de l'extension et des questions",
                    de="Add-on- & Fragensprache",
                )
            )
        )
        gl = self._new_grid(g_lang)

        self.cmb_ui_lang = QComboBox()
        configure_combo_box(self.cmb_ui_lang, min_chars=26, min_height=self._ctrl_h)
        self.cmb_ui_lang.addItem(
            tr(
                self.lang,
                it="Automatica (sincronizzata con Anki)",
                en="Automatic (synced with Anki)",
                es="Automático (sincronizado con Anki)",
                fr="Automatique (synchronisée avec Anki)",
                de="Automatisch (mit Anki synchronisiert)",
            ),
            "auto",
        )
        for code, cfg in SUPPORTED_LANGUAGES.items():
            self.cmb_ui_lang.addItem(cfg["label"], code)
        self._select_combo(self.cmb_ui_lang, str(self.raw_settings.get("ui_language", "auto")))
        self._add_grid_row(
            gl,
            0,
            tr(self.lang, it="Lingua dell'add-on:", en="Add-on UI language:", es="Idioma del complemento:", fr="Langue de l'interface :", de="Add-on-Sprache:"),
            self.cmb_ui_lang,
        )

        self.cmb_q_lang = QComboBox()
        configure_combo_box(self.cmb_q_lang, min_chars=26, min_height=self._ctrl_h)
        self.cmb_q_lang.addItem(
            tr(
                self.lang,
                it="Automatica (uguale alla lingua dell'add-on)",
                en="Automatic (same as add-on UI language)",
                es="Automático (igual que el idioma del complemento)",
                fr="Automatique (identique à la langue de l'interface)",
                de="Automatisch (wie Add-on-Sprache)",
            ),
            "auto",
        )
        for code, cfg in SUPPORTED_LANGUAGES.items():
            self.cmb_q_lang.addItem(cfg["label"], code)
        self._select_combo(self.cmb_q_lang, normalize_question_lang(self.settings.get("question_language", "auto")))
        self._add_grid_row(
            gl,
            1,
            tr(self.lang, it="Lingua predefinita quesiti:", en="Default question language:", es="Idioma predeterminado de preguntas:", fr="Langue par défaut des questions :", de="Standard-Fragensprache:"),
            self.cmb_q_lang,
        )

        note_lang = QLabel(
            tr(
                self.lang,
                it="La lingua dei quesiti è modificabile anche in tempo reale nel pannello «Parametri della sessione» tra una domanda e l'altra.",
                en="Question language can also be changed live anytime in the «Session parameters» panel between questions.",
                es="El idioma de las preguntas también puede cambiarse en cualquier momento desde «Parámetros de la sesión» entre preguntas.",
                fr="La langue des questions peut également être modifiée à tout moment dans « Paramètres de session » entre deux cas.",
                de="Die Fragensprache lässt sich auch jederzeit zwischen zwei Fällen in den «Sitzungsparametern» ändern.",
            )
        )
        set_expanding_label(note_lang)
        note_lang.setProperty("muted", "true")
        self._add_grid_row(gl, 2, "", note_lang, min_h=self._chk_h)
        lay.addWidget(g_lang)

        g_theme = QGroupBox(
            qt_text(
                tr(
                    self.lang,
                    it="Aspetto, Leggibilità e Integrazione Anki",
                    en="Appearance, Readability & Anki",
                    es="Apariencia, legibilidad e integración con Anki",
                    fr="Apparence, lisibilité et intégration Anki",
                    de="Darstellung, Lesbarkeit & Anki",
                )
            )
        )
        g1 = self._new_grid(g_theme)

        self.cmb_theme = QComboBox()
        configure_combo_box(self.cmb_theme, min_chars=28, min_height=self._ctrl_h)
        self.cmb_theme.addItem(
            tr(self.lang, it="Automatico (sincronizzato con Anki)", en="Automatic (synced with Anki)", es="Automático (sincronizado con Anki)", fr="Automatique (synchronisé avec Anki)", de="Automatisch (mit Anki synchronisiert)"),
            "auto",
        )
        self.cmb_theme.addItem(tr(self.lang, it="Chiaro (Light)", en="Light", es="Claro (Light)", fr="Clair (Light)", de="Hell (Light)"), "light")
        self.cmb_theme.addItem(tr(self.lang, it="Scuro (Dark)", en="Dark", es="Oscuro (Dark)", fr="Sombre (Dark)", de="Dunkel (Dark)"), "dark")
        self._select_combo(self.cmb_theme, str(self.settings.get("theme_mode", "auto")))
        self._add_grid_row(
            g1,
            0,
            tr(self.lang, it="Tema finestre ClinSym:", en="ClinSym window theme:", es="Tema de ventanas ClinSym:", fr="Thème des fenêtres ClinSym :", de="ClinSym-Fensterthema:"),
            self.cmb_theme,
        )

        self.cmb_ui_scale = QComboBox()
        configure_combo_box(self.cmb_ui_scale, min_chars=28, min_height=self._ctrl_h)
        for sk, slbl in get_ui_scale_labels(self.lang):
            self.cmb_ui_scale.addItem(slbl, sk)
        self._select_combo(self.cmb_ui_scale, self.ui_scale)
        self._add_grid_row(
            g1,
            1,
            tr(self.lang, it="Dimensione interfaccia e testi:", en="Interface & text size:", es="Tamaño de interfaz y texto:", fr="Taille de l'interface et du texte :", de="Oberflächen- & Textgröße:"),
            self.cmb_ui_scale,
        )

        self.chk_browser_btn = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Mostra pulsante rapido «ClinSym» nella barra di Sfoglia",
                    en="Show quick «ClinSym» button in Browse toolbar",
                    es="Mostrar botón rápido «ClinSym» en la barra de Explorar",
                    fr="Afficher le bouton rapide « ClinSym » dans Parcourir",
                    de="Schnellschaltfläche «ClinSym» in der Kartenverwaltung anzeigen",
                )
            )
        )
        self.chk_browser_btn.setMinimumHeight(self._chk_h)
        self.chk_browser_btn.setChecked(bool(self.settings.get("browser_toolbar_button", True)))
        self._add_grid_row(g1, 2, "", self.chk_browser_btn, min_h=self._chk_h)

        self.inp_shortcut = QLineEdit(str(self.settings.get("browser_shortcut", "Ctrl+Shift+K")))
        self.inp_shortcut.setMinimumHeight(self._ctrl_h)
        self.inp_shortcut.setToolTip(
            tr(
                self.lang,
                it="Es. Ctrl+Shift+K (su macOS Ctrl corrisponde a Cmd). Riapri Sfoglia per applicare.",
                en="E.g. Ctrl+Shift+K (Cmd on macOS). Reopen Browse to apply.",
                es="Ej.: Ctrl+Shift+K (Cmd en macOS). Vuelve a abrir Explorar para aplicar.",
                fr="Ex. Ctrl+Shift+K (Cmd sur macOS). Rouvrez Parcourir pour appliquer.",
                de="Z. B. Ctrl+Shift+K (Cmd unter macOS). Kartenverwaltung zum Anwenden neu öffnen.",
            )
        )
        self._add_grid_row(
            g1,
            3,
            tr(self.lang, it="Scorciatoia in Sfoglia:", en="Browse shortcut:", es="Atajo en Explorar:", fr="Raccourci dans Parcourir :", de="Tastenkürzel in Verwaltung:"),
            self.inp_shortcut,
        )

        self.chk_media_def = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Recupera immagini mediche Open Access",
                    en="Fetch Open-Access medical images",
                    es="Obtener imágenes médicas Open Access",
                    fr="Récupérer des images médicales Open Access",
                    de="Open-Access-Medizinbilder abrufen",
                )
            )
        )
        self.chk_media_def.setMinimumHeight(self._chk_h)
        self.chk_media_def.setChecked(bool(self.settings.get("open_access_media_enabled", True)))
        self._add_grid_row(g1, 4, "", self.chk_media_def, min_h=self._chk_h)

        self.chk_single_key_shortcuts = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Abilita scorciatoie da tastiera a tasto singolo nel QBank (A–E, 1–5, P, K, H, V)",
                    en="Enable single-key QBank keyboard shortcuts (A–E, 1–5, P, K, H, V)",
                    es="Activar atajos de una sola tecla en QBank (A–E, 1–5, P, K, H, V)",
                    fr="Activer les raccourcis clavier à touche unique dans le QBank (A–E, 1–5, P, K, H, V)",
                    de="Einzel-Tasten-Kürzel im QBank aktivieren (A–E, 1–5, P, K, H, V)",
                )
            )
        )
        self.chk_single_key_shortcuts.setMinimumHeight(self._chk_h)
        self.chk_single_key_shortcuts.setChecked(bool(self.settings.get("single_key_shortcuts", True)))
        self._add_grid_row(g1, 5, "", self.chk_single_key_shortcuts, min_h=self._chk_h)

        self.cmb_card_filter = QComboBox()
        configure_combo_box(self.cmb_card_filter, min_chars=26, min_height=self._ctrl_h)
        for cf_key, cf_lbl in (
            ("all", tr(self.lang, it="Tutte le selezionate", en="All selected", es="Todas las seleccionadas", fr="Toutes sélectionnées", de="Alle ausgewählten")),
            ("lapsed", tr(self.lang, it="Solo con errori di ripasso", en="Lapsed cards only", es="Solo con fallos", fr="Cartes avec oublis uniquement", de="Nur Karten mit Fehlern")),
            ("new_learning", tr(self.lang, it="Nuove e in apprendimento", en="New & learning", es="Nuevas y en aprendizaje", fr="Nouvelles et en cours", de="Neu & im Lernen")),
            ("mature", tr(self.lang, it="In ripasso / mature", en="Review / mature", es="En repaso / maduras", fr="Révision / matures", de="Wiederholung / reif")),
        ):
            self.cmb_card_filter.addItem(cf_lbl, cf_key)
        self._select_combo(self.cmb_card_filter, str(self.raw_settings.get("default_card_filter", "all")))
        self._add_grid_row(
            g1,
            6,
            tr(
                self.lang,
                it="Filtro flashcard predefinito:",
                en="Default flashcard filter:",
                es="Filtro de tarjetas predeterminado:",
                fr="Filtre de cartes par défaut :",
                de="Standard-Kartenfilter:",
            ),
            self.cmb_card_filter,
        )

        self.chk_exclude_suspended = QCheckBox(
            qt_text(
                tr(
                    self.lang,
                    it="Escludi carte sospese per impostazione predefinita",
                    en="Exclude suspended cards by default",
                    es="Excluir tarjetas suspendidas por defecto",
                    fr="Exclure les cartes suspendues par défaut",
                    de="Ausgesetzte Karten standardmäßig ausschließen",
                )
            )
        )
        self.chk_exclude_suspended.setMinimumHeight(self._chk_h)
        self.chk_exclude_suspended.setChecked(bool(self.raw_settings.get("exclude_suspended", True)))
        self._add_grid_row(g1, 7, "", self.chk_exclude_suspended, min_h=self._chk_h)

        lay.addWidget(g_theme)
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------
    # TAB 3: CACHE E DATI (SOLO CACHE RIUTILIZZABILI E LIMITATE)
    # ------------------------------------------------------------------
    def _build_cache_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setSpacing(12)
        lay.setContentsMargins(8, 8, 8, 12)

        g = QGroupBox(
            qt_text(
                tr(
                    self.lang,
                    it="Cache locali riutilizzabili in user_files/ (conservate agli aggiornamenti)",
                    en="Reusable local caches in user_files/ (preserved across updates)",
                    es="Cachés locales reutilizables en user_files/ (conservadas al actualizar)",
                    fr="Caches locaux réutilisables dans user_files/ (conservés lors des mises à jour)",
                    de="Wiederverwendbare lokale Caches in user_files/ (bleiben bei Updates erhalten)",
                )
            )
        )
        self.cache_grid = self._new_grid(g)

        self.lbl_sess_sz = QLabel("")
        btn_sess = QPushButton(
            qt_text(
                tr(self.lang, it="Elimina Storico Sessioni", en="Clear Session History", es="Borrar historial", fr="Effacer l'historique", de="Verlauf löschen")
            )
        )
        btn_sess.setProperty("danger", "true")
        btn_sess.setMinimumHeight(self._ctrl_h)
        btn_sess.clicked.connect(self._clear_sessions)
        self._add_cache_row(
            0,
            tr(
                self.lang,
                it=f"Sessioni (ultime {MAX_STORED_SESSIONS}):",
                en=f"Sessions (last {MAX_STORED_SESSIONS}):",
                es=f"Sesiones (últimas {MAX_STORED_SESSIONS}):",
                fr=f"Sessions ({MAX_STORED_SESSIONS} dernières) :",
                de=f"Sitzungen (letzte {MAX_STORED_SESSIONS}):",
            ),
            self.lbl_sess_sz,
            btn_sess,
            tr(
                self.lang,
                it=f"Mantiene automaticamente solo le ultime {MAX_STORED_SESSIONS} sessioni salvate eliminando le più vecchie.",
                en=f"Automatically keeps only the last {MAX_STORED_SESSIONS} sessions and prunes older snapshots.",
                es=f"Conserva automáticamente solo las últimas {MAX_STORED_SESSIONS} sesiones y elimina las más antiguas.",
                fr=f"Conserve automatiquement les {MAX_STORED_SESSIONS} dernières sessions et supprime les plus anciennes.",
                de=f"Behält automatisch nur die letzten {MAX_STORED_SESSIONS} Sitzungen und entfernt ältere Einträge.",
            ),
        )

        self.lbl_med_sz = QLabel("")
        btn_med = QPushButton(
            qt_text(
                tr(self.lang, it="Svuota Immagini", en="Clear Images", es="Vaciar imágenes", fr="Vider les images", de="Bilder leeren")
            )
        )
        btn_med.setMinimumHeight(self._ctrl_h)
        btn_med.clicked.connect(self._clear_media)
        self._add_cache_row(
            1,
            tr(self.lang, it="Immagini Open Access:", en="Open-Access Images:", es="Imágenes Open Access:", fr="Images Open Access :", de="Open-Access-Bilder:"),
            self.lbl_med_sz,
            btn_med,
            tr(
                self.lang,
                it="Immagini ECG/RX/TC/RM/EO indicizzate per pattern clinico riutilizzabile (max 80 immagini LRU).",
                en="ECG/X-ray/CT/MRI/PE images keyed by reusable clinical pattern (max 80 LRU images).",
                es="Imágenes de ECG/RX/TC/RM/EF indexadas por patrón clínico reutilizable (máx. 80 imágenes LRU).",
                fr="Images ECG/RX/TDM/IRM/examen indexées par profil clinique réutilisable (max 80 images LRU).",
                de="EKG-/Röntgen-/CT-/MRT-/Befundbilder nach klinischem Muster gecacht (max. 80 LRU-Bilder).",
            ),
        )

        self.lbl_rag_sz = QLabel("")
        btn_rag = QPushButton(
            qt_text(
                tr(self.lang, it="Svuota Cache RAG", en="Clear RAG Cache", es="Vaciar caché RAG", fr="Vider le cache RAG", de="RAG-Cache leeren")
            )
        )
        btn_rag.setProperty("danger", "true")
        btn_rag.setMinimumHeight(self._ctrl_h)
        btn_rag.clicked.connect(self._clear_rag)
        self._add_cache_row(
            2,
            tr(self.lang, it="Documenti RAG:", en="RAG Documents:", es="Documentos RAG:", fr="Documents RAG :", de="RAG-Dokumente:"),
            self.lbl_rag_sz,
            btn_rag,
            tr(
                self.lang,
                it="Testi e indici dei tuoi file PDF/DOCX/MD/TXT consultati durante la generazione dei quesiti.",
                en="Parsed texts and indexes of your local PDF/DOCX/MD/TXT files queried during generation.",
                es="Textos e índices de tus archivos PDF/DOCX/MD/TXT consultados durante la generación.",
                fr="Textes et index de vos fichiers PDF/DOCX/MD/TXT consultés lors de la génération.",
                de="Extrahierte Texte und Indizes deiner lokalen PDF-/DOCX-/MD-/TXT-Dateien für die Fallerstellung.",
            ),
        )

        lay.addWidget(g)

        g_about = QGroupBox(
            qt_text(
                tr(
                    self.lang,
                    it="Privacy, Disclaimer Medico e Supporto",
                    en="Privacy, Medical Disclaimer & Support",
                    es="Privacidad, aviso médico y apoyo",
                    fr="Confidentialité, avertissement médical et soutien",
                    de="Datenschutz, Medizinischer Hinweis & Unterstützung",
                )
            )
        )
        ab_lay = QVBoxLayout(g_about)
        ab_lay.setSpacing(8)
        ab_lay.setContentsMargins(12, 14, 12, 12)

        lbl_priv = QLabel(
            tr(
                self.lang,
                it=(
                    "Privacy: ClinSym non usa server propri e non raccoglie telemetria. Con una chiave API configurata, "
                    "l'indicizzazione dei documenti RAG locali invia il testo integrale estratto a Google Gemini Embeddings; "
                    "durante lo studio, le flashcard selezionate, gli estratti RAG e i messaggi al Tutor AI sono inviati direttamente "
                    "alle API Google Gemini con la tua chiave personale (verifica i termini Google tra piano gratuito e a pagamento e "
                    "non caricare mai dati identificativi di pazienti reali / PHI/PII; query anonime verso Wikimedia Commons, Wikipedia e NIH Open-i per immagini Open Access)."
                ),
                en=(
                    "Privacy: ClinSym runs no developer servers and collects zero telemetry. With an API key configured, "
                    "indexing local RAG documents sends their full extracted text to Google Gemini Embeddings; "
                    "during study, selected flashcard text, retrieved RAG excerpts, and Tutor AI messages are sent directly "
                    "to the Google Gemini API using your personal key (note Google's free-tier vs. paid API terms and "
                    "never upload real patient-identifying data / PHI/PII; anonymous Open-Access image queries go to Wikimedia Commons, Wikipedia, and NIH Open-i)."
                ),
                es=(
                    "Privacidad: ClinSym no utiliza servidores propios ni recopila telemetría. Con una clave API configurada, "
                    "la indexación de documentos RAG locales envía el texto íntegro extraído a Google Gemini Embeddings; "
                    "durante el estudio, las tarjetas seleccionadas, los extractos RAG y los mensajes al Tutor IA se envían directamente "
                    "a la API de Google Gemini con tu clave personal (revisa las condiciones de Google entre nivel gratuito y de pago y "
                    "no subas nunca datos identificativos de pacientes reales / PHI/PII; consultas anónimas a Wikimedia Commons, Wikipedia y NIH Open-i para imágenes Open Access)."
                ),
                fr=(
                    "Confidentialité : ClinSym n'utilise aucun serveur propre et ne collecte aucune télémétrie. Avec une clé API configurée, "
                    "l'indexation des documents RAG locaux envoie leur texte intégral extrait à Google Gemini Embeddings ; "
                    "pendant l'étude, les cartes sélectionnées, les extraits RAG et les messages au Tuteur IA sont envoyés directement "
                    "à l'API Google Gemini avec votre clé personnelle (vérifiez les conditions Google entre offre gratuite et payante et "
                    "ne téléversez jamais de données identifiant des patients réels / PHI/PII ; requêtes anonymes vers Wikimedia Commons, Wikipedia et NIH Open-i pour l'imagerie Open Access)."
                ),
                de=(
                    "Datenschutz: ClinSym betreibt keine eigenen Server und erfasst keine Telemetrie. Mit konfiguriertem API-Schlüssel "
                    "sendet die Indexierung lokaler RAG-Dokumente deren vollständigen extrahierten Text an Google Gemini Embeddings; "
                    "beim Lernen werden ausgewählte Karteikarten, RAG-Auszüge und Tutor-Nachrichten direkt an die Google Gemini API "
                    "mit deinem persönlichen Schlüssel gesendet (beachte Googles Bedingungen für kostenlose vs. kostenpflichtige Tarife und "
                    "lade niemals identifizierbare echte Patientendaten / PHI/PII hoch; anonyme Bildsuchen gehen an Wikimedia Commons, Wikipedia und NIH Open-i)."
                ),
            )
        )
        set_expanding_label(lbl_priv)
        lbl_priv.setProperty("muted", "true")
        ab_lay.addWidget(lbl_priv)

        lbl_disc = QLabel(
            tr(
                self.lang,
                it=(
                    "Disclaimer medico e licenza: esclusivamente per studio e formazione medica. I contenuti generati da AI "
                    "non costituiscono consulenza medica, diagnosi né prescrizione clinica. Rilasciato open source sotto licenza GNU AGPL-3.0."
                ),
                en=(
                    "Medical disclaimer & license: strictly for medical education and exam study. AI-generated content "
                    "is not medical advice, diagnosis, or clinical guidance. Released as open-source software under GNU AGPL-3.0."
                ),
                es=(
                    "Aviso médico y licencia: estrictamente para formación médica y preparación de exámenes. El contenido generado por IA "
                    "no constituye consejo médico, diagnóstico ni indicación clínica. Software libre bajo licencia GNU AGPL-3.0."
                ),
                fr=(
                    "Avertissement médical et licence : strictement destiné à l'enseignement médical et aux révisions. Le contenu généré par IA "
                    "ne constitue pas un avis médical ni un diagnostic. Logiciel open source sous licence GNU AGPL-3.0."
                ),
                de=(
                    "Medizinischer Hinweis & Lizenz: ausschließlich für medizinische Ausbildung und Prüfungsvorbereitung. KI-generierte Inhalte "
                    "stellen keine medizinische Beratung oder Diagnose dar. Open-Source-Software unter GNU AGPL-3.0."
                ),
            )
        )
        set_expanding_label(lbl_disc)
        lbl_disc.setProperty("muted", "true")
        ab_lay.addWidget(lbl_disc)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_coffee = QPushButton(
            qt_text(
                tr(
                    self.lang,
                    it="Offrimi un caffè (Buy Me a Coffee)",
                    en="Buy Me a Coffee (Support ClinSym)",
                    es="Invítame a un café (Buy Me a Coffee)",
                    fr="M'offrir un café (Buy Me a Coffee)",
                    de="Spendier mir einen Kaffee (Buy Me a Coffee)",
                )
            )
        )
        btn_coffee.setProperty("support", "true")
        btn_coffee.setMinimumHeight(self._ctrl_h)
        btn_coffee.clicked.connect(lambda _c=False: openLink("https://buymeacoffee.com/filippocristallo"))
        btn_gh = QPushButton(
            qt_text(
                tr(
                    self.lang,
                    it="Codice sorgente e segnalazioni (GitHub)",
                    en="Source code & issues (GitHub)",
                    es="Código fuente e incidencias (GitHub)",
                    fr="Code source et signalements (GitHub)",
                    de="Quellcode & Probleme (GitHub)",
                )
            )
        )
        btn_gh.setMinimumHeight(self._ctrl_h)
        btn_gh.clicked.connect(lambda _c=False: openLink("https://github.com/filcristallo/clinsymforanki"))
        btn_row.addWidget(btn_coffee)
        btn_row.addWidget(btn_gh)
        btn_row.addStretch(1)
        ab_lay.addLayout(btn_row)

        lay.addWidget(g_about)
        lay.addStretch(1)
        self._refresh_cache_labels()
        return w

    def _add_cache_row(self, row: int, title: str, lbl: QLabel, btn: QPushButton, hint: str) -> None:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        set_expanding_label(lbl)
        top.addWidget(lbl, 1)
        top.addWidget(btn)
        v.addLayout(top)
        h_lbl = QLabel(hint)
        set_expanding_label(h_lbl)
        h_lbl.setProperty("muted", "true")
        v.addWidget(h_lbl)
        self._add_grid_row(self.cache_grid, row, title, box, min_h=self._ctrl_h + 24)

    def _refresh_cache_labels(self) -> None:
        svc = get_services()
        assert svc.rag and svc.media
        _, rag_h = svc.rag.get_cache_size_info()
        rag_docs = len(svc.rag.list_cached_documents())
        med_st = svc.media.get_cache_stats()
        try:
            sess_cnt = len(load_session_history())
        except OSError as exc:
            log_exception("settings_dialog._refresh_cache_labels", exc)
            sess_cnt = 0
        sess_h = format_bytes_human(get_directory_size_bytes(SESSIONS_DIR))

        n_imgs = int(med_st["cached_images"])
        n_pats = int(med_st.get("cached_patterns", 0))
        img_w = (
            tr(self.lang, it="immagine", en="image", es="imagen", fr="image", de="Bild")
            if is_singular(self.lang, n_imgs)
            else tr(self.lang, it="immagini", en="images", es="imágenes", fr="images", de="Bilder")
        )
        pat_w = (
            tr(self.lang, it="pattern riutilizzabile", en="reusable pattern", es="patrón reutilizable", fr="profil réutilisable", de="wiederverwendbares Muster")
            if is_singular(self.lang, n_pats)
            else tr(self.lang, it="pattern riutilizzabili", en="reusable patterns", es="patrones reutilizables", fr="profils réutilisables", de="wiederverwendbare Muster")
        )
        rag_w = (
            tr(self.lang, it="file indicizzato", en="indexed file", es="archivo indexado", fr="fichier indexé", de="indexierte Datei")
            if is_singular(self.lang, rag_docs)
            else tr(self.lang, it="file indicizzati", en="indexed files", es="archivos indexados", fr="fichiers indexés", de="indexierte Dateien")
        )
        self.lbl_sess_sz.setText(f"{sess_cnt}/{MAX_STORED_SESSIONS} — {sess_h}")
        self.lbl_med_sz.setText(f"{n_imgs} {img_w} ({n_pats} {pat_w}) — {med_st['size_human']}")
        self.lbl_rag_sz.setText(f"{rag_docs} {rag_w} — {rag_h}")

    def _clear_rag(self) -> None:
        if not askUser(
            tr(
                self.lang,
                it="Vuoi svuotare la cache dei documenti locali RAG?",
                en="Clear the local RAG documents cache?",
                es="¿Vaciar la caché de documentos locales RAG?",
                fr="Vider le cache des documents locaux RAG ?",
                de="Lokalen RAG-Dokumentencache leeren?",
            ),
            parent=self,
            title="ClinSym",
        ):
            return
        svc = get_services()
        assert svc.rag
        try:
            svc.rag.clear_local_cache()
        except OSError as exc:
            log_exception("settings_dialog._clear_rag", exc)
            tooltip(
                tr(
                    self.lang,
                    it="Impossibile svuotare completamente la cache RAG (file bloccati).",
                    en="Could not fully clear the RAG cache (files may be locked).",
                    es="No se pudo vaciar por completo la caché RAG (archivos bloqueados).",
                    fr="Impossible de vider complètement le cache RAG (fichiers verrouillés).",
                    de="RAG-Cache konnte nicht vollständig geleert werden (Dateien gesperrt).",
                ),
                parent=self,
            )
            return
        try:
            self.settings = update_settings({"active_doc_hashes": []})
            self.raw_settings = load_raw_settings()
        except OSError as exc:
            log_exception("settings_dialog._clear_rag.update_settings", exc)
            showWarning(
                tr(
                    self.lang,
                    it="Cache RAG svuotata, ma impossibile aggiornare le impostazioni (file bloccati).",
                    en="RAG cache cleared, but unable to update settings (files may be locked).",
                    es="Caché RAG vaciada, pero no se pudieron actualizar los ajustes (archivos bloqueados).",
                    fr="Cache RAG vidé, mais impossible de mettre à jour les paramètres (fichiers verrouillés).",
                    de="RAG-Cache geleert, aber Einstellungen konnten nicht aktualisiert werden (Dateien gesperrt).",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        SERVICES.notify_settings_changed(ai_changed=False)
        self._refresh_cache_labels()
        tooltip(
            tr(self.lang, it="Cache RAG svuotata.", en="RAG cache cleared.", es="Caché RAG vaciada.", fr="Cache RAG vidé.", de="RAG-Cache geleert."),
            parent=self,
        )

    def _clear_media(self) -> None:
        svc = get_services()
        assert svc.media
        svc.media.clear_local_cache()
        self._refresh_cache_labels()
        tooltip(
            tr(
                self.lang,
                it="Cache immagini Open Access svuotata.",
                en="Open-Access image cache cleared.",
                es="Caché de imágenes Open Access vaciada.",
                fr="Cache d'images Open Access vidé.",
                de="Open-Access-Bildcache geleert.",
            ),
            parent=self,
        )

    def _clear_sessions(self) -> None:
        if not askUser(
            tr(
                self.lang,
                it="Vuoi eliminare definitivamente tutte le sessioni ClinSym salvate?",
                en="Permanently delete all saved ClinSym sessions?",
                es="¿Eliminar definitivamente todas las sesiones guardadas de ClinSym?",
                fr="Supprimer définitivement toutes les sessions ClinSym enregistrées ?",
                de="Alle gespeicherten ClinSym-Sitzungen dauerhaft löschen?",
            ),
            parent=self,
            title="ClinSym",
        ):
            return
        for win in list(SERVICES.open_windows):
            try:
                setattr(win, "_deleted_from_disk", True)
                win.close()
            except Exception:
                continue
        try:
            clear_all_sessions()
        except OSError as exc:
            log_exception("settings_dialog._clear_sessions", exc)
            showWarning(
                tr(
                    self.lang,
                    it="Impossibile eliminare tutte le sessioni (file bloccati).",
                    en="Could not delete all sessions (files may be locked).",
                    es="No se pudieron eliminar todas las sesiones (archivos bloqueados).",
                    fr="Impossible de supprimer toutes les sessions (fichiers verrouillés).",
                    de="Es konnten nicht alle Sitzungen gelöscht werden (Dateien gesperrt).",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        self._refresh_cache_labels()
        tooltip(
            tr(
                self.lang,
                it="Storico sessioni eliminato.",
                en="Session history cleared.",
                es="Historial de sesiones eliminado.",
                fr="Historique des sessions effacé.",
                de="Sitzungsverlauf gelöscht.",
            ),
            parent=self,
        )

    # ------------------------------------------------------------------
    # HELPERS & ISOLATED VERIFICATION
    # ------------------------------------------------------------------
    @staticmethod
    def _select_combo(combo: QComboBox, target: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == target:
                combo.setCurrentIndex(i)
                return

    def _toggle_api_key_visibility(self) -> None:
        self._key_visible = not self._key_visible
        echo_mode = getattr(QLineEdit, "EchoMode", QLineEdit)
        self.inp_gemini_key.setEchoMode(echo_mode.Normal if self._key_visible else echo_mode.Password)
        self.btn_toggle_key.setText(
            tr(self.lang, it="Nascondi", en="Hide", es="Ocultar", fr="Masquer", de="Verbergen")
            if self._key_visible
            else tr(self.lang, it="Mostra", en="Show", es="Mostrar", fr="Afficher", de="Anzeigen")
        )

    def _collect_ai_draft(self) -> dict[str, Any]:
        draft = dict(self.settings)
        draft["gemini_api_key"] = self.inp_gemini_key.text().strip()
        return draft

    def _detach_verify_worker(self) -> None:
        if self._verify_worker is not None:
            try:
                self._verify_worker.request_stop()
            except Exception:
                pass
            try:
                self._verify_worker.done.disconnect(self._on_verify_done)
            except Exception:
                pass
            self._verify_worker = None

    def _run_verify(self) -> None:
        self._detach_verify_worker()
        self._verify_req_id += 1
        req_id = self._verify_req_id
        self.lbl_gm_status.setText(
            tr(
                self.lang,
                it="Verifica Google Gemini API in corso...",
                en="Verifying Google Gemini API...",
                es="Verificando API de Google Gemini...",
                fr="Vérification de l'API Google Gemini...",
                de="Google Gemini API wird geprüft...",
            )
        )
        self.lbl_gm_status.setStyleSheet("")

        worker = _VerifyWorker(req_id, self._collect_ai_draft())
        worker.done.connect(self._on_verify_done)
        SERVICES.track_background_thread(worker)
        self._verify_worker = worker
        try:
            worker.start()
        except Exception as exc:
            SERVICES.untrack_background_thread(worker)
            self._verify_worker = None
            log_exception("settings_dialog._trigger_verify.start", exc)
            err_hex = get_status_hex(self.dark, "error")
            self.lbl_gm_status.setText(f"● Google Gemini API — {str(exc)[:140]}")
            self.lbl_gm_status.setStyleSheet(f"color: {err_hex}; font-weight: 700;")

    def _on_verify_done(self, req_id: int, st: dict[str, Any]) -> None:
        if self._closing or req_id != self._verify_req_id:
            return
        self._verify_worker = None
        ok_hex = get_status_hex(self.dark, "ok")
        err_hex = get_status_hex(self.dark, "error")

        key_present = bool(self.inp_gemini_key.text().strip())
        if not key_present:
            self.lbl_gm_status.setText(
                tr(
                    self.lang,
                    it="○ Inserisci la tua Google Gemini API Key per attivare ClinSym",
                    en="○ Enter your Google Gemini API key to activate ClinSym",
                    es="○ Introduce tu clave API de Google Gemini para activar ClinSym",
                    fr="○ Saisissez votre clé API Google Gemini pour activer ClinSym",
                    de="○ Google Gemini API-Schlüssel eingeben, um ClinSym zu aktivieren",
                )
            )
            self.lbl_gm_status.setStyleSheet("")
        elif st.get("gemini_online"):
            n_gm = len(st.get("gemini_models") or [])
            self.lbl_gm_status.setText(
                tr(
                    self.lang,
                    it=f"● Google Gemini API online ({n_gm} modelli disponibili)",
                    en=f"● Google Gemini API online ({n_gm} models available)",
                    es=f"● Google Gemini API en línea ({n_gm} modelos disponibles)",
                    fr=f"● Google Gemini API en ligne ({n_gm} modèles disponibles)",
                    de=f"● Google Gemini API online ({n_gm} Modelle verfügbar)",
                )
            )
            self.lbl_gm_status.setStyleSheet(f"color: {ok_hex}; font-weight: 700;")
        else:
            err_fallback = tr(
                self.lang,
                it="errore verifica",
                en="verification error",
                es="error de verificación",
                fr="erreur de vérification",
                de="Prüfungsfehler",
            )
            self.lbl_gm_status.setText(
                f"● Google Gemini API — {str(st.get('gemini_error') or err_fallback)[:140]}"
            )
            self.lbl_gm_status.setStyleSheet(f"color: {err_hex}; font-weight: 700;")

        self._chat_models = list(st.get("chat_models") or [])
        self._thinking_support = dict(st.get("thinking_support") or {})
        self.cmb_model.blockSignals(True)
        self.cmb_model.clear()
        if self._chat_models:
            for m in self._chat_models:
                self.cmb_model.addItem(format_model_display_name(m), m)
            saved_m = str(self.settings.get("selected_model") or "")
            if saved_m in self._chat_models:
                self._select_combo(self.cmb_model, saved_m)
            else:
                self.cmb_model.setCurrentIndex(0)
        else:
            self.cmb_model.addItem(
                tr(
                    self.lang,
                    it="Nessun modello Gemini disponibile — inserisci API Key",
                    en="No Gemini models available — enter API Key",
                    es="No hay modelos Gemini disponibles — introduce la clave API",
                    fr="Aucun modèle Gemini disponible — saisissez la clé API",
                    de="Keine Gemini-Modelle verfügbar — API-Schlüssel eingeben",
                ),
                "",
            )
        self.cmb_model.blockSignals(False)

        if st.get("has_semantic_embed"):
            self.lbl_embed_info.setText(
                tr(
                    self.lang,
                    it="✓ Ricerca ibrida attiva (Gemini Embeddings + SQLite FTS5 RRF)",
                    en="✓ Hybrid search active (Gemini Embeddings + SQLite FTS5 RRF)",
                    es="✓ Búsqueda híbrida activa (Gemini Embeddings + SQLite FTS5 RRF)",
                    fr="✓ Recherche hybride active (Gemini Embeddings + SQLite FTS5 RRF)",
                    de="✓ Hybride Suche aktiv (Gemini Embeddings + SQLite FTS5 RRF)",
                )
            )
        else:
            self.lbl_embed_info.setText(
                tr(
                    self.lang,
                    it="Indice lessicale SQLite FTS5 attivo — inserisci API Key Gemini per la ricerca semantica",
                    en="SQLite FTS5 lexical index active — add Gemini API key for semantic search",
                    es="Índice léxico SQLite FTS5 activo — añade la clave API Gemini para búsqueda semántica",
                    fr="Index lexical SQLite FTS5 actif — ajoutez une clé API Gemini pour la recherche sémantique",
                    de="Lexikalischer SQLite-FTS5-Index aktiv — Gemini-API-Schlüssel für semantische Suche hinzufügen",
                )
            )

        self._update_thinking_controls()

    def _update_thinking_controls(self) -> None:
        m = str(self.cmb_model.currentData() or "")
        supported = bool(self._thinking_support.get(m, False)) if m else False
        self.chk_think.setEnabled(supported)
        if not supported:
            self.chk_think.setToolTip(
                tr(
                    self.lang,
                    it="Il modello selezionato non supporta il Thinking Mode.",
                    en="Selected model does not support Thinking Mode.",
                    es="El modelo seleccionado no admite Thinking Mode.",
                    fr="Le modèle sélectionné ne prend pas en charge le Thinking Mode.",
                    de="Das ausgewählte Modell unterstützt keinen Thinking Mode.",
                )
            )
        else:
            self.chk_think.setToolTip(
                tr(
                    self.lang,
                    it="Attiva il ragionamento esteso (Gemini 2.5+).",
                    en="Enable extended reasoning (Gemini 2.5+).",
                    es="Activa el razonamiento extendido (Gemini 2.5+).",
                    fr="Active le raisonnement étendu (Gemini 2.5+).",
                    de="Aktiviert erweitertes Denken (Gemini 2.5+).",
                )
            )
        self.cmb_think_lvl.setEnabled(supported and self.chk_think.isChecked())

    def _on_save(self) -> None:
        old_key = str(self.settings.get("gemini_api_key") or "").strip()
        old_model = str(self.settings.get("selected_model") or "").strip()
        patch: dict[str, Any] = {
            "gemini_api_key": self.inp_gemini_key.text().strip(),
            "thinking_mode": bool(self.chk_think.isChecked()),
            "thinking_level": str(self.cmb_think_lvl.currentData() or "medium"),
            "gemini_web_search_enabled": bool(self.chk_web_search.isChecked()),
            "guideline_profile": str(self.cmb_gl_profile.currentData() or "auto"),
            "guideline_conflict_mode": str(self.cmb_gl_conflict.currentData() or "local_priority"),
            "ui_language": str(self.cmb_ui_lang.currentData() or "auto"),
            "question_language": str(self.cmb_q_lang.currentData() or "auto"),
            "theme_mode": str(self.cmb_theme.currentData() or "auto"),
            "ui_scale": str(self.cmb_ui_scale.currentData() or "normal"),
            "browser_toolbar_button": bool(self.chk_browser_btn.isChecked()),
            "browser_shortcut": self.inp_shortcut.text().strip() or "Ctrl+Shift+K",
            "open_access_media_enabled": bool(self.chk_media_def.isChecked()),
            "single_key_shortcuts": bool(self.chk_single_key_shortcuts.isChecked()),
            "default_card_filter": str(self.cmb_card_filter.currentData() or "all"),
            "exclude_suspended": bool(self.chk_exclude_suspended.isChecked()),
        }
        sel_m = str(self.cmb_model.currentData() or "").strip()
        if sel_m:
            patch["selected_model"] = sel_m

        new_model = str(patch.get("selected_model", self.raw_settings.get("selected_model") or "")).strip()
        ai_changed = (
            patch["gemini_api_key"] != old_key
            or new_model != old_model
        )
        try:
            saved = update_settings(patch)
        except OSError as exc:
            log_exception("settings_dialog._on_save", exc)
            showWarning(
                tr(
                    self.lang,
                    it=f"Impossibile salvare le impostazioni su disco:\n{exc}",
                    en=f"Unable to save settings to disk:\n{exc}",
                    es=f"No se pudieron guardar los ajustes en el disco:\n{exc}",
                    fr=f"Impossible d'enregistrer les paramètres sur le disque :\n{exc}",
                    de=f"Einstellungen konnten nicht auf der Festplatte gespeichert werden:\n{exc}",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        self.raw_settings = load_raw_settings()
        self.settings = saved
        SERVICES.notify_settings_changed(ai_changed=ai_changed)
        tooltip(
            tr(
                saved["ui_language"],
                it="Impostazioni ClinSym salvate.",
                en="ClinSym settings saved.",
                es="Ajustes de ClinSym guardados.",
                fr="Paramètres ClinSym enregistrés.",
                de="ClinSym-Einstellungen gespeichert.",
            ),
            parent=self.parent(),
        )
        self.accept()

    def closeEvent(self, event: Any) -> None:
        self._closing = True
        self._detach_verify_worker()
        super().closeEvent(event)

    def reject(self) -> None:
        self._closing = True
        self._detach_verify_worker()
        super().reject()

    def accept(self) -> None:
        self._closing = True
        self._detach_verify_worker()
        super().accept()


def open_settings_dialog(parent: Any = None) -> bool:
    dlg = SettingsDialog(parent=parent)
    return exec_dialog(dlg) == qt_dialog_accepted()
