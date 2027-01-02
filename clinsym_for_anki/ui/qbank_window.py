"""
Modeless On-Demand ClinSym Window (`QMainWindow` + `AnkiWebView`).
- Uses `AnkiWebView` with `default_css=False`, `context=self`, and clean `cleanup()`,
  harmonized with Anki Light/Dark themes (`#ffffff` / `#171717`).
- Powered exclusively by Google Gemini API (Structured Outputs + native Google Search Grounding + Vision Reranker).
- Generates ONE clinical question at a time on demand using live editable parameters
  (including independent `exclude_suspended` and live `question_language`).
- Protected against infinite hangs via strict per-request deadlines, a 115s generation watchdog QTimer,
  a worker `finished` safety handler, and an interactive Cancel Generation button.
- Supports incremental DOM updates (option selection, strike-out, Tutor chat) and character-offset highlights.
"""

from __future__ import annotations

import base64
import copy
import ipaddress
import re
import socket
import threading
from typing import Any
from urllib.parse import urlparse

from aqt import dialogs, mw  # type: ignore
from aqt.qt import QMainWindow, QThread, QTimer, QVBoxLayout, QWidget, Qt, pyqtSignal  # type: ignore
from aqt.utils import openLink, showInfo, showWarning  # type: ignore
from aqt.webview import AnkiWebView  # type: ignore

from ..core.card_extractor import ExtractedCard
from ..core.exam_reports import normalize_exam_reports
from ..core.i18n import (
    SUPPORTED_LANGUAGES,
    get_qbank_ui_strings,
    normalize_lang,
    resolve_question_language,
    tr,
)
from ..core.llm_client import (
    GEMINI_PREFIX,
    LLMClient,
    LLMRequestCancelledError,
    format_model_display_name,
    strip_gemini_prefix,
)
from ..core.logging_utils import log_exception
from ..core.open_access_media import media_to_data_uri
from ..core.patient_svg import render_patient_svg
from ..core.session_manager import QBankSession
from ..core.ssm_generator import (
    GenerationCancelledError,
    answer_ssm_tutor_chat,
    answer_ssm_tutor_chat_with_sources,
    generate_ssm_question_from_cards,
)
from ..core.storage import load_raw_settings, load_settings, save_settings, update_settings
from ..core.visuals import (
    compute_stability_label,
    get_report_ega_plotted_keys,
    get_report_ega_svg,
    parse_age_years,
)
from . import SERVICES, get_services
from .qbank_template import (
    QBANK_BODY_HTML,
    QBANK_HEAD_CSS,
    QBANK_SCRIPT_JS,
    build_initial_qbank_bootstrap_js,
    encode_safe_js_json,
)
from .theme import clamp_dialog_to_screen, is_dark_mode, load_clinsym_icon, normalize_ui_scale


def _svg_to_data_uri(svg_markup: str) -> str:
    txt = str(svg_markup or "").strip()
    if not txt or not txt.startswith("<svg"):
        return ""
    b64 = base64.b64encode(txt.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (ValueError, TypeError):
        return default


def _format_previous_stems(slots: list[Any], exclude_idx: int) -> list[str]:
    stems: list[str] = []
    for s in slots:
        if s.index == exclude_idx or s.status != "ready" or not isinstance(s.question, dict):
            continue
        stem_title = str(s.question.get("titolo_catalogo") or "").strip()
        paz_prev = s.question.get("paziente") if isinstance(s.question.get("paziente"), dict) else {}
        p_init = str(paz_prev.get("iniziali") or "").strip()
        p_eta = paz_prev.get("eta")
        p_eta_str = f"{p_eta}y" if p_eta is not None and str(p_eta).strip() != "" else ""
        p_sex = str(paz_prev.get("sesso") or "").strip()
        demo_parts = [part for part in (p_init, p_eta_str, p_sex) if part]
        if stem_title and demo_parts:
            base = f"{stem_title} [patient: {', '.join(demo_parts)}]"
        elif stem_title:
            base = stem_title
        elif demo_parts:
            base = f"[patient: {', '.join(demo_parts)}]"
        else:
            continue
        q_cat = str(s.question.get("question_category") or "").strip().lower()
        corr_txt = str(s.question.get("correct_text") or "").strip()
        extra_bits: list[str] = []
        if q_cat:
            extra_bits.append(f"cat={q_cat}")
        if corr_txt:
            extra_bits.append(f"answer={corr_txt[:70]}")
        stems.append(f"{base} | {' | '.join(extra_bits)}" if extra_bits else base)
    return stems


_SAFE_TLD_RE = re.compile(r"^(?:[a-z]{2,63}|xn--[a-z0-9-]{2,59})$")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _is_safe_external_url(url: str) -> bool:
    raw = str(url or "").strip()
    if not raw or "\\" in raw or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw):
        return False
    try:
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https":
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        port = parsed.port  # Validates port range (raises ValueError on invalid/out-of-range port)
        if port not in (None, 443):
            return False
        host = (parsed.hostname or "").lower().rstrip(".")
        if (
            not host
            or "\\" in host
            or host in ("localhost", "localhost.localdomain")
            or host.endswith((".local", ".internal", ".localhost", ".localdomain"))
        ):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            return bool(
                ip.is_global
                and not ip.is_private
                and not ip.is_loopback
                and not ip.is_link_local
                and not ip.is_multicast
                and not ip.is_reserved
                and not ip.is_unspecified
            )
        except ValueError:
            pass
        # Reject decimal, hex, octal, or shorthand IPv4 literals (e.g., 2130706433, 0x7f000001, 127.1)
        try:
            socket.inet_aton(host)
            return False
        except OSError:
            pass
        # Require a multi-label public-style hostname with valid RFC 1123 LDH labels and valid TLD
        if len(host) > 253 or "." not in host:
            return False
        labels = host.split(".")
        if not all(_DNS_LABEL_RE.fullmatch(lbl) for lbl in labels):
            return False
        if not _SAFE_TLD_RE.fullmatch(labels[-1]):
            return False
        return True
    except Exception:
        return False


class _SingleQuestionWorker(QThread):
    """Generates a single clinical question on demand in a background thread."""

    slot_status = pyqtSignal(int, int, str)
    slot_ready = pyqtSignal(int, int, dict)
    slot_error = pyqtSignal(int, int, str)

    def __init__(
        self,
        req_id: int,
        slot_index: int,
        seed_cards: list[dict[str, Any]],
        quiz_params: dict[str, Any],
        previous_stems: list[str],
        settings: dict[str, Any],
        rag_engine: Any,
        media_provider: Any,
    ) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.slot_index = int(slot_index)
        self.seed_cards = copy.deepcopy(seed_cards)
        self.quiz_params = dict(quiz_params)
        self.previous_stems = list(previous_stems)
        self.settings = dict(settings)
        self.rag_engine = rag_engine
        self.media_provider = media_provider
        self._stop_event = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm: LLMClient | None = None

    def _attach_llm(self, llm: LLMClient) -> bool:
        with self._llm_lock:
            if self._stop_event.is_set():
                close_now = True
            else:
                self._llm = llm
                close_now = False
        if close_now:
            try:
                llm.close()
            except Exception:
                pass
            return False
        return True

    def request_stop(self) -> None:
        self._stop_event.set()
        with self._llm_lock:
            llm_ref = self._llm
        if llm_ref is not None:
            try:
                llm_ref.close()
            except Exception:
                pass

    def _emit_status(self, msg: str) -> None:
        if not self._stop_event.is_set():
            self.slot_status.emit(self.req_id, self.slot_index, msg)

    def _emit_error(self, msg: str) -> None:
        if not self._stop_event.is_set():
            self.slot_error.emit(self.req_id, self.slot_index, msg)

    def run(self) -> None:
        if self._stop_event.is_set():
            return
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        llm: LLMClient | None = None
        try:
            api_key = str(self.settings.get("gemini_api_key") or "").strip()
            if not api_key:
                self._emit_error(
                    tr(
                        ui_lang,
                        it="Chiave API Google Gemini mancante. Inserisci una chiave API valida in ClinSym → Impostazioni.",
                        en="Google Gemini API key missing. Add a valid API key in ClinSym → Settings.",
                        es="Falta la clave API de Google Gemini. Añade una clave válida en ClinSym → Ajustes.",
                        fr="Clé API Google Gemini manquante. Ajoutez une clé valide dans ClinSym → Paramètres.",
                        de="Google Gemini API-Schlüssel fehlt. Hinterlege einen gültigen Schlüssel unter ClinSym → Einstellungen.",
                    )
                )
                return

            llm = LLMClient()
            if not self._attach_llm(llm):
                llm = None
                return
            llm.configure_from_settings(self.settings)

            preferred = str(self.settings.get("selected_model") or "").strip()
            if preferred:
                model = f"{GEMINI_PREFIX}{strip_gemini_prefix(preferred)}"
            else:
                status = llm.check_status(timeout=5.0, stop_event=self._stop_event)
                if self._stop_event.is_set():
                    return
                if not status.get("online"):
                    self._emit_error(
                        tr(
                            ui_lang,
                            it="Google Gemini API non raggiungibile. Verifica la chiave API in ClinSym → Impostazioni.",
                            en="Google Gemini API is unreachable. Check your API key in ClinSym → Settings.",
                            es="No se puede conectar con la API de Google Gemini. Revisa tu clave en ClinSym → Ajustes.",
                            fr="L'API Google Gemini est inaccessible. Vérifiez votre clé dans ClinSym → Paramètres.",
                            de="Google Gemini API nicht erreichbar. Prüfe deinen Schlüssel unter ClinSym → Einstellungen.",
                        )
                    )
                    return
                model = llm.resolve_active_model(self.settings, status)

            if not model:
                self._emit_error(
                    tr(
                        ui_lang,
                        it="Nessun modello Gemini selezionato. Apri ClinSym → Impostazioni e seleziona un modello.",
                        en="No Gemini model selected. Open ClinSym → Settings and choose a model.",
                        es="No hay ningún modelo Gemini seleccionado. Abre ClinSym → Ajustes y elige uno.",
                        fr="Aucun modèle Gemini sélectionné. Ouvrez ClinSym → Paramètres pour en choisir un.",
                        de="Kein Gemini-Modell ausgewählt. Öffne ClinSym → Einstellungen und wähle ein Modell.",
                    )
                )
                return

            cards = [ExtractedCard.from_dict(d) for d in (self.seed_cards or [])]
            if not cards:
                self._emit_error(
                    tr(
                        ui_lang,
                        it="Nessuna flashcard disponibile per la generazione.",
                        en="No flashcards available.",
                        es="No hay tarjetas disponibles para la generación.",
                        fr="Aucune flashcard disponible pour la génération.",
                        de="Keine Karteikarten für die Erstellung verfügbar.",
                    )
                )
                return

            self._emit_status(
                tr(
                    ui_lang,
                    it="Avvio generazione quesito clinico...",
                    en="Starting clinical question generation...",
                    es="Iniciando generación del caso clínico...",
                    fr="Démarrage de la génération du cas clinique...",
                    de="Erstellung des klinischen Falls wird gestartet...",
                )
            )
            q_data = generate_ssm_question_from_cards(
                llm=llm,
                model=model,
                cards=cards,
                settings=self.settings,
                rag_engine=self.rag_engine,
                media_provider=self.media_provider,
                source_mode=str(self.quiz_params.get("source_mode", "hybrid")),
                difficulty=str(self.quiz_params.get("difficulty", "Intermedio")),
                question_type=str(self.quiz_params.get("question_type", "mixed")),
                question_language=str(self.quiz_params.get("question_language", "auto")),
                question_index=self.slot_index,
                previous_stems=self.previous_stems,
                use_open_media=bool(self.quiz_params.get("open_access_media_enabled", True)),
                cycled=bool(self.quiz_params.get("cycled", False)),
                status_callback=self._emit_status,
                stop_event=self._stop_event,
            )
            if not self._stop_event.is_set():
                self.slot_ready.emit(self.req_id, self.slot_index, q_data)
        except (GenerationCancelledError, LLMRequestCancelledError):
            return
        except Exception as exc:
            self._emit_error(str(exc))
        finally:
            with self._llm_lock:
                self._llm = None
            if llm is not None:
                llm.close()
            try:
                med_p = self.media_provider or SERVICES.media
                if med_p is not None and hasattr(med_p, "_session"):
                    med_p._session.close_current_thread_session()
                rag_e = self.rag_engine or SERVICES.rag
                if rag_e is not None and hasattr(rag_e, "llm") and hasattr(rag_e.llm, "_session"):
                    rag_e.llm._session.close_current_thread_session()
            except Exception:
                pass


class _AIProbeWorker(QThread):
    probed = pyqtSignal(int, dict)

    def __init__(self, req_id: int, settings: dict[str, Any]) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.settings = dict(settings)
        self._stop_event = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm: LLMClient | None = None

    def _attach_llm(self, llm: LLMClient) -> bool:
        with self._llm_lock:
            if self._stop_event.is_set():
                close_now = True
            else:
                self._llm = llm
                close_now = False
        if close_now:
            try:
                llm.close()
            except Exception:
                pass
            return False
        return True

    def request_stop(self) -> None:
        self._stop_event.set()
        with self._llm_lock:
            llm_ref = self._llm
        if llm_ref is not None:
            try:
                llm_ref.close()
            except Exception:
                pass

    def run(self) -> None:
        if self._stop_event.is_set():
            return
        llm: LLMClient | None = None
        try:
            llm = LLMClient()
            if not self._attach_llm(llm):
                llm = None
                return
            llm.configure_from_settings(self.settings)
            st = llm.check_status(timeout=3.5, force_refresh=True, stop_event=self._stop_event)
            if self._stop_event.is_set():
                return
            model = llm.resolve_active_model(self.settings, st) if st.get("online") else ""
            self.probed.emit(
                self.req_id,
                {
                    "online": bool(st.get("online") and model),
                    "checking": False,
                    "model": model,
                    "model_display": format_model_display_name(model) if model else "",
                },
            )
        except LLMRequestCancelledError:
            return
        except Exception:
            if not self._stop_event.is_set():
                self.probed.emit(
                    self.req_id,
                    {"online": False, "checking": False, "model": "", "model_display": ""},
                )
        finally:
            with self._llm_lock:
                self._llm = None
            if llm is not None:
                try:
                    llm.close()
                except Exception:
                    pass


class _TutorChatWorker(QThread):
    # (req_id, str slot_key, user_msg, answer_txt, verified_urls) — NEVER pass 64-bit `id(obj)` through 32-bit `int` pyqtSignal!
    reply_ready = pyqtSignal(int, str, str, str, object)

    def __init__(
        self,
        req_id: int,
        slot_key: str,
        question: dict[str, Any],
        selected_letter: str | None,
        history: list[dict[str, Any]],
        user_message: str,
        settings: dict[str, Any],
        quiz_params: dict[str, Any],
    ) -> None:
        super().__init__()
        self.req_id = int(req_id)
        self.slot_key = str(slot_key)
        self.question = copy.deepcopy(question)
        self.selected_letter = selected_letter
        self.history = copy.deepcopy(history)
        self.user_message = user_message
        self.settings = dict(settings)
        self.quiz_params = dict(quiz_params)
        self._stop_event = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm: LLMClient | None = None
        self.emitted = False

    def _attach_llm(self, llm: LLMClient) -> bool:
        with self._llm_lock:
            if self._stop_event.is_set():
                close_now = True
            else:
                self._llm = llm
                close_now = False
        if close_now:
            try:
                llm.close()
            except Exception:
                pass
            return False
        return True

    def request_stop(self) -> None:
        self._stop_event.set()
        with self._llm_lock:
            llm_ref = self._llm
        if llm_ref is not None:
            try:
                llm_ref.close()
            except Exception:
                pass

    def run(self) -> None:
        if self._stop_event.is_set():
            return
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        q_lang = resolve_question_language(
            self.question.get("question_language") or self.quiz_params.get("question_language", "auto"),
            ui_lang,
        )
        llm: LLMClient | None = None
        verified_urls: list[str] = []
        try:
            api_key = str(self.settings.get("gemini_api_key") or "").strip()
            if not api_key:
                ans = tr(
                    ui_lang,
                    it="Chiave API Google Gemini mancante. Configurala nelle Impostazioni.",
                    en="Google Gemini API key missing. Configure it in Settings.",
                    es="Falta la clave API de Google Gemini. Configúrala en Ajustes.",
                    fr="Clé API Google Gemini manquante. Configurez-la dans Paramètres.",
                    de="Google Gemini API-Schlüssel fehlt. Bitte in den Einstellungen hinterlegen.",
                )
            else:
                llm = LLMClient()
                if not self._attach_llm(llm):
                    llm = None
                    return
                llm.configure_from_settings(self.settings)
                preferred = str(self.settings.get("selected_model") or "").strip()
                if preferred:
                    model = f"{GEMINI_PREFIX}{strip_gemini_prefix(preferred)}"
                else:
                    st = llm.check_status(timeout=5.0, stop_event=self._stop_event)
                    model = llm.resolve_active_model(self.settings, st) if st.get("online") else ""
                if not model:
                    ans = tr(
                        ui_lang,
                        it="API Google Gemini non raggiungibile. Verifica la chiave API nelle Impostazioni.",
                        en="Google Gemini API is unreachable. Check your API key in Settings.",
                        es="No se puede conectar con la API de Google Gemini. Revisa tu clave en Ajustes.",
                        fr="L'API Google Gemini est inaccessible. Vérifiez votre clé dans Paramètres.",
                        de="Google Gemini API nicht erreichbar. Prüfe deinen Schlüssel in den Einstellungen.",
                    )
                else:
                    eff_source_mode = str(
                        self.question.get("source_mode") or self.quiz_params.get("source_mode", "hybrid")
                    ).strip().lower()
                    allow_web = bool(self.settings.get("gemini_web_search_enabled", True)) and eff_source_mode == "hybrid"
                    ans, verified_urls = answer_ssm_tutor_chat_with_sources(
                        llm=llm,
                        model=model,
                        question=self.question,
                        selected_letter=self.selected_letter,
                        chat_history=self.history,
                        user_message=self.user_message,
                        lang=q_lang,
                        use_web_search=allow_web,
                        guideline_profile=str(self.settings.get("guideline_profile", "auto")),
                        guideline_conflict_mode=str(self.settings.get("guideline_conflict_mode", "local_priority")),
                        stop_event=self._stop_event,
                        source_mode=eff_source_mode,
                    )
        except LLMRequestCancelledError:
            return
        except Exception as exc:
            ans = tr(
                ui_lang,
                it=f"Impossibile elaborare la risposta: {exc}",
                en=f"Unable to generate reply: {exc}",
                es=f"No se pudo generar la respuesta: {exc}",
                fr=f"Impossible de générer la réponse : {exc}",
                de=f"Antwort konnte nicht erstellt werden: {exc}",
            )
        finally:
            with self._llm_lock:
                self._llm = None
            if llm is not None:
                llm.close()
        if not self._stop_event.is_set():
            self.reply_ready.emit(self.req_id, self.slot_key, self.user_message, str(ans or "").strip() or "—", list(verified_urls))
            self.emitted = True


class ClinSymQBankWindow(QMainWindow):
    """Non-blocking on-demand ClinSym clinical Q&A window."""

    def __init__(self, session: QBankSession, auto_generate_first: bool = False, parent: Any = None) -> None:
        super().__init__(parent)
        self.session = session
        self.settings = load_settings()
        self.session.ui_language = normalize_lang(self.settings.get("ui_language", "en"))
        self.is_dark = is_dark_mode(self.settings)

        self._closing = False
        self._deleted_from_disk = False
        self._web_ready = False
        wa = getattr(Qt, "WidgetAttribute", Qt)
        if hasattr(wa, "WA_DeleteOnClose"):
            try:
                self.setAttribute(wa.WA_DeleteOnClose, True)
            except Exception:
                pass
        self._gen_active = False
        self._gen_req_id = 0
        self._gen_worker: _SingleQuestionWorker | None = None
        self._gen_slot_index: int | None = None
        self._gen_watchdog: QTimer | None = None
        self._probe_worker: _AIProbeWorker | None = None
        self._probe_req_id = 0
        self._chat_req_id = 0
        self._chat_active_req_ids: dict[str, int] = {}
        self._chat_workers: dict[str, _TutorChatWorker] = {}
        self._chat_watchdogs: dict[str, QTimer] = {}
        self._chat_pending_keys: set[str] = set()
        self._ai_status: dict[str, Any] = {
            "online": False,
            "checking": True,
            "model": "",
            "model_display": "...",
        }
        self._force_summary = bool(session.completed and len(session.slots) > 0)
        self._collapse_params = False

        # Clean window title with NO single misleading deck name
        self.setWindowTitle("ClinSym")
        icon = load_clinsym_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        self.setMinimumSize(760, 560)
        clamp_dialog_to_screen(self, 1160, 820)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.web = AnkiWebView(parent=central, title="ClinSym")
        self._apply_webview_bg_color()
        self.web.set_bridge_command(self._on_bridge_cmd, self)
        if hasattr(self.web, "loadFinished"):
            try:
                self.web.loadFinished.connect(self._on_web_load_finished)
            except Exception:
                pass
        layout.addWidget(self.web)
        self.setCentralWidget(central)

        get_services(self.settings)
        SERVICES.register_window(self)

        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        slot_to_start: int | None = None
        if auto_generate_first and len(self.session.slots) == 0:
            ps = self.session.get_pool_stats()
            if ps.get("matching", 0) == 0 and ps.get("total_raw", 0) > 0:
                self.session.update_quiz_params({"card_filter": "all"})
                if self.session.get_pool_stats().get("matching", 0) == 0:
                    self.session.update_quiz_params({"exclude_suspended": False})
            first_slot = self.session.append_next_question_slot()
            if first_slot is not None:
                first_slot.status = "generating"
                first_slot.status_message = tr(
                    ui_lang,
                    it="Avvio generazione quesito clinico...",
                    en="Starting clinical question generation...",
                    es="Iniciando generación del caso clínico...",
                    fr="Démarrage de la génération du cas clinique...",
                    de="Erstellung des klinischen Falls wird gestartet...",
                )
                self._collapse_params = True
                slot_to_start = first_slot.index
        else:
            for s in self.session.slots:
                if s.status in ("pending", "generating"):
                    if not self.session.completed and slot_to_start is None:
                        s.status = "generating"
                        s.status_message = tr(
                            ui_lang,
                            it="Ripresa generazione quesito clinico...",
                            en="Resuming clinical question generation...",
                            es="Reanudando generación del caso clínico...",
                            fr="Reprise de la génération du cas clinique...",
                            de="Erstellung des klinischen Falls wird fortgesetzt...",
                        )
                        slot_to_start = s.index
                    else:
                        s.status = "error"
                        s.error_message = tr(
                            ui_lang,
                            it="Generazione interrotta nella sessione precedente. Clicca Riprova.",
                            en="Generation was interrupted in the previous session. Click Retry.",
                            es="La generación se interrumpió en la sesión anterior. Pulsa Reintentar.",
                            fr="La génération a été interrompue lors de la session précédente. Cliquez sur Réessayer.",
                            de="Die Erstellung wurde in der vorherigen Sitzung unterbrochen. Klicke auf Erneut versuchen.",
                        )

        if slot_to_start is not None:
            self._gen_active = True

        self._load_initial_page()
        self._probe_ai_status()
        if slot_to_start is not None:
            self._start_worker_for_slot(slot_to_start, push_now=False, allow_prelocked=True)
        try:
            QTimer.singleShot(500, self._ensure_web_synced)
        except Exception:
            self._web_ready = True

    def _slot_key(self, slot: Any) -> str:
        return str(id(slot))

    def _slot_by_key(self, key: str) -> Any:
        for s in self.session.slots:
            if str(id(s)) == key:
                return s
        return None

    def _pending_chat_indices(self) -> list[int]:
        if not self._chat_pending_keys:
            return []
        return sorted(s.index for s in self.session.slots if str(id(s)) in self._chat_pending_keys)

    def _on_web_load_finished(self, _ok: bool = True) -> None:
        if self._closing:
            return
        self._web_ready = True
        self._push_state_to_web()

    def _ensure_web_synced(self) -> None:
        if self._closing or self._web_ready:
            return
        self._web_ready = True
        self._push_state_to_web()

    def _apply_webview_bg_color(self) -> None:
        try:
            from aqt.qt import QColor  # type: ignore

            page = self.web.page() if hasattr(self.web, "page") else None
            if page is not None and hasattr(page, "setBackgroundColor"):
                page.setBackgroundColor(QColor("#171717" if self.is_dark else "#f7f7f6"))
        except Exception:
            pass

    def refresh_from_settings(self, ai_changed: bool = False) -> None:
        if self._closing:
            return
        old_key = str((self.settings or {}).get("gemini_api_key") or "").strip()
        old_model = str((self.settings or {}).get("selected_model") or "").strip()
        self.settings = load_settings()
        sess_ref = self.__dict__.get("session")
        if sess_ref is not None:
            sess_ref.ui_language = normalize_lang(self.settings.get("ui_language", "en"))
        new_key = str((self.settings or {}).get("gemini_api_key") or "").strip()
        new_model = str((self.settings or {}).get("selected_model") or "").strip()
        self.is_dark = is_dark_mode(self.settings)
        self._apply_webview_bg_color()
        if ai_changed or old_key != new_key or old_model != new_model:
            self._probe_ai_status()
        self._push_state_to_web()

    def refresh_theme(self) -> None:
        if self._closing:
            return
        self.is_dark = is_dark_mode(self.settings)
        self._apply_webview_bg_color()
        self._push_state_to_web()

    def _probe_ai_status(self) -> None:
        if self._closing:
            return
        if self._probe_worker is not None:
            self._probe_worker.request_stop()
            try:
                self._probe_worker.probed.disconnect(self._on_ai_probed)
            except Exception:
                pass
            self._probe_worker = None
        self._probe_req_id += 1
        req_id = self._probe_req_id
        self._ai_status = {
            "online": False,
            "checking": True,
            "model": "",
            "model_display": "...",
        }
        worker = _AIProbeWorker(req_id, self.settings)
        worker.probed.connect(self._on_ai_probed)
        SERVICES.track_background_thread(worker)
        self._probe_worker = worker
        try:
            worker.start()
        except Exception:
            SERVICES.untrack_background_thread(worker)
            self._probe_worker = None
            self._ai_status = {"online": False, "checking": False, "model": "", "model_display": ""}

    def _on_ai_probed(self, req_id: int, info: dict[str, Any]) -> None:
        if self._closing or req_id != self._probe_req_id:
            return
        self._probe_worker = None
        self._ai_status = dict(info)
        if self._web_ready:
            self._eval_web_patch(
                f"if (window.ClinSymApp) window.ClinSymApp.patchAiStatus({encode_safe_js_json(self._ai_status)});"
            )
        else:
            self._push_state_to_web()

    def _is_generating(self) -> bool:
        return bool(self._gen_active)

    def _build_active_question_payload(
        self,
        question: dict[str, Any],
        is_dark: bool,
        ui_lang: str = "it",
        question_lang: str | None = None,
    ) -> dict[str, Any]:
        q_copy = copy.deepcopy(question)
        q_lang = resolve_question_language(
            q_copy.get("question_language") or question_lang or "auto",
            ui_lang,
        )
        paz = q_copy.get("paziente") if isinstance(q_copy.get("paziente"), dict) else {}
        vit = q_copy.get("parametri_vitali") if isinstance(q_copy.get("parametri_vitali"), dict) else {}
        vign = q_copy.get("vignetta_clinica") if isinstance(q_copy.get("vignetta_clinica"), dict) else {}
        paz_age_years = parse_age_years(paz.get("eta")) if paz.get("eta") is not None else None
        stab_lbl, stab_tone = compute_stability_label(vit, lang=ui_lang, age_years=paz_age_years)
        q_copy["_stability_label"] = stab_lbl
        q_copy["_stability_tone"] = stab_tone
        raw_esami = q_copy.get("esami_effettuati") if isinstance(q_copy.get("esami_effettuati"), list) else []
        q_copy["esami_effettuati"] = normalize_exam_reports(raw_esami, lang=q_lang)
        try:
            esami_list = q_copy["esami_effettuati"]
            pat_svg = render_patient_svg(paz, vit, vign, is_dark=is_dark, lang=ui_lang, esami_effettuati=esami_list)
            q_copy["_patient_svg_uri"] = _svg_to_data_uri(pat_svg)
        except Exception as exc:
            log_exception("render_patient_svg failed", exc)
            q_copy["_patient_svg_uri"] = ""

        for rep in q_copy.get("esami_effettuati") or []:
            if not isinstance(rep, dict):
                continue
            try:
                ega_raw = get_report_ega_svg(rep, is_dark=is_dark, lang=q_lang)
                rep["_ega_svg_uri"] = _svg_to_data_uri(ega_raw) if ega_raw else ""
                rep["_ega_plotted_keys"] = get_report_ega_plotted_keys(rep) if ega_raw else []
            except Exception as exc:
                log_exception("get_report_ega_svg failed", exc)
                rep["_ega_svg_uri"] = ""
                rep["_ega_plotted_keys"] = []
            raw_list = rep.get("open_access_media_list")
            if not isinstance(raw_list, list) or not raw_list:
                single_m = rep.get("open_access_media")
                raw_list = [single_m] if isinstance(single_m, dict) else []
            gallery: list[dict[str, Any]] = []
            for m_item in raw_list[:2]:
                if not isinstance(m_item, dict):
                    continue
                uri = media_to_data_uri(m_item)
                if uri:
                    gallery.append(
                        {
                            "uri": uri,
                            "caption_neutral": str(m_item.get("caption_neutral") or ""),
                            "view_label": str(m_item.get("view_label") or ""),
                            "source_name": str(m_item.get("source_name") or "Open Access"),
                            "source_page_url": str(m_item.get("source_page_url") or ""),
                            "license_name": str(m_item.get("license_name") or "CC"),
                            "author": str(m_item.get("author") or ""),
                        }
                    )
            rep["_media_gallery"] = gallery
            rep["_media_data_uri"] = gallery[0]["uri"] if gallery else ""

        for eo_m in q_copy.get("physical_exam_media") or []:
            if isinstance(eo_m, dict):
                eo_m["_data_uri"] = media_to_data_uri(eo_m)

        return q_copy

    def _build_webview_state(self) -> dict[str, Any]:
        is_dark = is_dark_mode(self.settings)
        self.is_dark = is_dark
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        cur_idx = self.session.current_index

        slots_payload: list[dict[str, Any]] = []
        for s in self.session.slots:
            if s.index == cur_idx:
                slot_q_lang = (
                    (s.used_params or {}).get("question_language")
                    or self.session.quiz_params.get("question_language", "auto")
                )
                q_copy = (
                    self._build_active_question_payload(
                        s.question,
                        is_dark=is_dark,
                        ui_lang=ui_lang,
                        question_lang=str(slot_q_lang or "auto"),
                    )
                    if isinstance(s.question, dict)
                    else None
                )
                slots_payload.append(
                    {
                        "index": s.index,
                        "status": s.status,
                        "status_message": s.status_message,
                        "error_message": s.error_message,
                        "question": q_copy,
                        "selected_letter": s.selected_letter,
                        "submitted": s.submitted,
                        "revealed_without_answer": s.revealed_without_answer,
                        "is_correct": s.is_correct,
                        "strikethrough": list(s.strikethrough),
                        "show_key_clues": s.show_key_clues,
                        "show_attending_tip": s.show_attending_tip,
                        "user_highlights": list(s.user_highlights),
                        "tutor_chat": list(s.tutor_chat),
                    }
                )
            else:
                slots_payload.append(
                    {
                        "index": s.index,
                        "status": s.status,
                        "submitted": s.submitted,
                        "revealed_without_answer": s.revealed_without_answer,
                        "is_correct": s.is_correct,
                    }
                )

        payload = {
            "session_id": self.session.session_id,
            "title": self.session.title,
            "is_dark": is_dark,
            "ui_language": ui_lang,
            "question_language_resolved": resolve_question_language(
                self.session.quiz_params.get("question_language", "auto"),
                ui_lang,
            ),
            "ui_language_label": SUPPORTED_LANGUAGES[ui_lang]["label"],
            "ui_strings": get_qbank_ui_strings(ui_lang),
            "supported_languages": [{"code": k, "label": v["label"]} for k, v in SUPPORTED_LANGUAGES.items()],
            "ui_scale": normalize_ui_scale(self.settings.get("ui_scale", "normal")),
            "single_key_shortcuts": bool(self.settings.get("single_key_shortcuts", True)),
            "current_index": cur_idx,
            "completed": self.session.completed,
            "is_generating": self._is_generating(),
            "chat_pending_slots": self._pending_chat_indices(),
            "force_summary": self._force_summary,
            "collapse_params": self._collapse_params,
            "quiz_params": dict(self.session.quiz_params),
            "pool_stats": self.session.get_pool_stats(),
            "ai_status": dict(self._ai_status),
            "active_rag_docs": len(self.settings.get("active_doc_hashes") or []),
            "summary": self.session.compute_summary(lang=ui_lang),
            "slots": slots_payload,
        }
        self._force_summary = False
        self._collapse_params = False
        return payload

    def _load_initial_page(self) -> None:
        init_state = self._build_webview_state()
        head = QBANK_HEAD_CSS + QBANK_SCRIPT_JS + build_initial_qbank_bootstrap_js(init_state)
        self.web.stdHtml(QBANK_BODY_HTML, head=head, default_css=False, context=self)

    def _push_state_to_web(self) -> None:
        if self._closing or not self._web_ready:
            return
        payload = self._build_webview_state()
        js_json = encode_safe_js_json(payload)
        try:
            self.web.eval(f"if (window.ClinSymApp) window.ClinSymApp.updateState({js_json});")
        except Exception as exc:
            log_exception("qbank_window._push_state_to_web", exc)

    def _eval_web_patch(self, js_call: str) -> None:
        if self._closing or not self._web_ready:
            return
        try:
            self.web.eval(js_call)
        except Exception:
            self._push_state_to_web()

    def _stop_gen_watchdog(self) -> None:
        if self._gen_watchdog is not None:
            try:
                self._gen_watchdog.stop()
                self._gen_watchdog.deleteLater()
            except Exception:
                pass
            self._gen_watchdog = None

    def _stop_active_gen_worker(self) -> None:
        self._gen_req_id += 1
        self._stop_gen_watchdog()
        if self._gen_worker is not None:
            self._gen_worker.request_stop()
            for sig_name, slot_fn in (
                ("slot_status", self._on_slot_status),
                ("slot_ready", self._on_slot_ready),
                ("slot_error", self._on_slot_error),
                ("finished", self._on_gen_worker_finished_safety),
            ):
                try:
                    getattr(self._gen_worker, sig_name).disconnect(slot_fn)
                except Exception:
                    pass
            self._gen_worker = None
        self._gen_slot_index = None
        self._gen_active = False

    def _safe_save_session(self, *, only_if_persisted_or_nonempty: bool = False) -> None:
        """Persist session safely so disk/permission I/O errors can never abort UI state updates."""
        try:
            self.session.save(only_if_persisted_or_nonempty=only_if_persisted_or_nonempty)
        except Exception as exc:
            log_exception("qbank_window._safe_save_session", exc)

    def _on_gen_watchdog_timeout(self, req_id: int, idx: int) -> None:
        if self._closing or req_id != self._gen_req_id or not self._gen_active:
            return
        self._stop_active_gen_worker()
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        slot = self.session.get_slot(idx)
        if slot and slot.status in ("generating", "pending"):
            slot.status = "error"
            slot.error_message = tr(
                ui_lang,
                it="La generazione ha superato il tempo massimo di attesa (115 s). Verifica la connessione o clicca «Riprova».",
                en="Generation exceeded the maximum wait time (115 s). Check your connection or click «Retry».",
                es="La generación superó el tiempo máximo de espera (115 s). Revisa tu conexión o pulsa «Reintentar».",
                fr="La génération a dépassé le délai maximal (115 s). Vérifiez votre connexion ou cliquez sur « Réessayer ».",
                de="Zeitüberschreitung bei der Erstellung (115 s). Prüfe deine Verbindung oder klicke auf «Erneut versuchen».",
            )
            self._safe_save_session()
            self._push_state_to_web()

    def _on_gen_worker_finished_safety(self) -> None:
        """Guarantee that if a worker thread exits without emitting ready/error, the UI NEVER remains stuck on the spinner."""
        worker = self.sender() if hasattr(self, "sender") else None
        if self._closing or worker is None or self._gen_worker is not worker:
            return
        idx = int(getattr(worker, "slot_index", -1))
        self._gen_req_id += 1
        self._stop_gen_watchdog()
        self._gen_worker = None
        self._gen_slot_index = None
        self._gen_active = False
        slot = self.session.get_slot(idx) if idx >= 0 else None
        if slot and slot.status in ("generating", "pending"):
            ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
            slot.status = "error"
            slot.error_message = tr(
                ui_lang,
                it="Generazione interrotta in modo imprevisto. Clicca «Riprova».",
                en="Generation terminated unexpectedly. Click «Retry».",
                es="La generación se interrumpió inesperadamente. Pulsa «Reintentar».",
                fr="La génération s'est interrompue de manière inattendue. Cliquez sur « Réessayer ».",
                de="Die Erstellung wurde unerwartet beendet. Klicke auf «Erneut versuchen».",
            )
            self._safe_save_session()
            self._push_state_to_web()

    def _settings_for_ai_worker(self) -> dict[str, Any]:
        """Return settings copy preserving `"auto"` guideline_profile so each question resolves from its own language."""
        out = dict(self.settings)
        try:
            raw_gl = str(load_raw_settings().get("guideline_profile") or "").strip()
            if not raw_gl or raw_gl == "auto":
                out["guideline_profile"] = "auto"
        except Exception:
            pass
        return out

    def _start_worker_for_slot(self, idx: int, *, push_now: bool = True, allow_prelocked: bool = False) -> None:
        if self._closing or (self._is_generating() and not allow_prelocked):
            return
        slot = self.session.get_slot(idx)
        if slot is None:
            if allow_prelocked:
                self._gen_active = False
            return

        self.settings = load_settings()
        svc = get_services(self.settings)
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))

        slot.status = "generating"
        slot.error_message = ""
        slot.status_message = tr(
            ui_lang,
            it="Avvio generazione quesito clinico...",
            en="Starting clinical question generation...",
            es="Iniciando generación del caso clínico...",
            fr="Démarrage de la génération du cas clinique...",
            de="Erstellung des klinischen Falls wird gestartet...",
        )
        self._gen_req_id += 1
        req_id = self._gen_req_id
        self._gen_active = True
        self._gen_slot_index = idx
        self._collapse_params = True
        if push_now:
            self._push_state_to_web()

        worker: _SingleQuestionWorker | None = None
        try:
            prev_stems = _format_previous_stems(self.session.slots, exclude_idx=idx)
            worker = _SingleQuestionWorker(
                req_id=req_id,
                slot_index=idx,
                seed_cards=slot.seed_cards,
                quiz_params=slot.used_params or self.session.quiz_params,
                previous_stems=prev_stems,
                settings=self._settings_for_ai_worker(),
                rag_engine=svc.rag,
                media_provider=svc.media,
            )
            worker.slot_status.connect(self._on_slot_status)
            worker.slot_ready.connect(self._on_slot_ready)
            worker.slot_error.connect(self._on_slot_error)
            try:
                worker.finished.connect(self._on_gen_worker_finished_safety)
            except Exception:
                pass
            SERVICES.track_background_thread(worker)
            self._gen_worker = worker

            # Start 115-second hard wall-clock watchdog so the spinner can NEVER hang infinitely
            self._stop_gen_watchdog()
            try:
                wd = QTimer(self)
                wd.setSingleShot(True)
                wd.timeout.connect(lambda rid=req_id, i=idx: self._on_gen_watchdog_timeout(rid, i))
                wd.start(115_000)
                self._gen_watchdog = wd
            except Exception:
                self._gen_watchdog = None

            worker.start()
        except Exception as exc:
            if worker is not None:
                SERVICES.untrack_background_thread(worker)
            self._stop_gen_watchdog()
            self._gen_worker = None
            self._gen_slot_index = None
            self._gen_active = False
            slot.status = "error"
            slot.error_message = str(exc)
            self._safe_save_session()
            self._push_state_to_web()

    def _generate_next_question(self) -> None:
        if self._closing or self._is_generating():
            return
        slot = self.session.append_next_question_slot()
        if slot is None:
            ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
            showWarning(
                tr(
                    ui_lang,
                    it="Nessuna flashcard corrisponde al filtro selezionato. Modifica il filtro nei Parametri della sessione.",
                    en="No flashcards match the active filter. Adjust the filter in Session parameters.",
                    es="Ninguna tarjeta coincide con el filtro activo. Modifica el filtro en Parámetros de la sesión.",
                    fr="Aucune carte ne correspond au filtre actif. Modifiez-le dans Paramètres de session.",
                    de="Keine Karteikarte entspricht dem aktiven Filter. Passe den Filter in den Sitzungsparametern an.",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        self._start_worker_for_slot(slot.index)

    def _on_slot_status(self, req_id: int, idx: int, msg: str) -> None:
        if self._closing or req_id != self._gen_req_id or self._gen_worker is None:
            return
        slot = self.session.get_slot(idx)
        if slot:
            slot.status = "generating"
            slot.status_message = msg
            if idx != self.session.current_index:
                return
            self._eval_web_patch(
                f"if (window.ClinSymApp) window.ClinSymApp.patchGenerationStatus({int(idx)}, {encode_safe_js_json(msg)});"
            )

    def _on_slot_ready(self, req_id: int, idx: int, q_data: dict[str, Any]) -> None:
        if self._closing or req_id != self._gen_req_id or self._gen_worker is None:
            return
        self._stop_gen_watchdog()
        self._gen_active = False
        self._gen_worker = None
        self._gen_slot_index = None
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        slot = self.session.get_slot(idx)
        if slot:
            slot.status = "ready"
            slot.status_message = tr(ui_lang, it="Pronto", en="Ready", es="Listo", fr="Prêt", de="Bereit")
            slot.error_message = ""
            slot.question = q_data
            self._safe_save_session()
            self._push_state_to_web()
        if not self._ai_status.get("online") and not self._ai_status.get("checking"):
            self._probe_ai_status()

    def _on_slot_error(self, req_id: int, idx: int, err: str) -> None:
        if self._closing or req_id != self._gen_req_id or self._gen_worker is None:
            return
        self._stop_gen_watchdog()
        self._gen_active = False
        self._gen_worker = None
        self._gen_slot_index = None
        slot = self.session.get_slot(idx)
        if slot:
            slot.status = "error"
            slot.error_message = err
            self._safe_save_session()
            self._push_state_to_web()

    def _stop_chat_watchdog(self, slot_key: str) -> None:
        wd = self._chat_watchdogs.pop(slot_key, None)
        if wd is not None:
            try:
                wd.stop()
                wd.deleteLater()
            except Exception:
                pass

    def _on_tutor_reply(
        self,
        req_id: int,
        slot_key: str,
        question_txt: str,
        answer_txt: str,
        verified_urls: list[str] | None = None,
    ) -> None:
        if self._closing or self._chat_active_req_ids.get(slot_key) != req_id:
            return
        self._chat_active_req_ids.pop(slot_key, None)
        self._stop_chat_watchdog(slot_key)
        self._chat_pending_keys.discard(slot_key)
        self._chat_workers.pop(slot_key, None)
        slot = self._slot_by_key(slot_key)
        if slot:
            clean_urls: list[str] = []
            if isinstance(verified_urls, list):
                for raw_u in verified_urls:
                    u_str = str(raw_u or "").strip()
                    if u_str.startswith("https://") and not any(ch in u_str for ch in (" ", "\t", "\r", "\n")):
                        if u_str not in clean_urls:
                            clean_urls.append(u_str)
            turn_entry: dict[str, Any] = {"q": question_txt, "a": answer_txt}
            if clean_urls:
                turn_entry["verified_urls"] = clean_urls
            slot.tutor_chat.append(turn_entry)
            self._safe_save_session()
            self._eval_web_patch(
                f"if (window.ClinSymApp) window.ClinSymApp.patchTutorChat({int(slot.index)}, "
                f"{encode_safe_js_json(slot.tutor_chat)}, {encode_safe_js_json(self._pending_chat_indices())});"
            )

    def _on_tutor_timeout(self, req_id: int, slot_key: str, user_msg: str) -> None:
        if self._closing or self._chat_active_req_ids.get(slot_key) != req_id:
            return
        worker = self._chat_workers.get(slot_key)
        if worker is not None:
            worker.request_stop()
            try:
                worker.reply_ready.disconnect(self._on_tutor_reply)
            except Exception:
                pass
            try:
                worker.finished.disconnect(self._on_tutor_finished_safety)
            except Exception:
                pass
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        err_ans = tr(
            ui_lang,
            it="La richiesta al Tutor clinico ha superato il tempo massimo di attesa (60 s). Riprova.",
            en="Clinical Tutor request timed out (60 s). Please try again.",
            es="La solicitud al Tutor clínico superó el tiempo máximo de espera (60 s). Inténtalo de nuevo.",
            fr="La demande au Tuteur clinique a expiré (60 s). Veuillez réessayer.",
            de="Zeitüberschreitung bei der Anfrage an den klinischen Tutor (60 s). Bitte erneut versuchen.",
        )
        self._on_tutor_reply(req_id, slot_key, user_msg, err_ans)

    def _on_tutor_finished_safety(self) -> None:
        worker = self.sender() if hasattr(self, "sender") else None
        if self._closing or worker is None or getattr(worker, "emitted", False):
            return
        slot_key = str(getattr(worker, "slot_key", ""))
        req_id = int(getattr(worker, "req_id", -1))
        if not slot_key or self._chat_active_req_ids.get(slot_key) != req_id:
            return
        user_msg = str(getattr(worker, "user_message", ""))
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        err_ans = tr(
            ui_lang,
            it="Risposta interrotta in modo imprevisto. Riprova a inviare la domanda.",
            en="Response interrupted unexpectedly. Please try sending your question again.",
            es="Respuesta interrumpida inesperadamente. Intenta enviar la pregunta de nuevo.",
            fr="Réponse interrompue de manière inattendue. Veuillez renvoyer votre question.",
            de="Antwort unerwartet unterbrochen. Bitte sende deine Frage erneut.",
        )
        self._on_tutor_reply(req_id, slot_key, user_msg, err_ans)

    def _open_notes_in_anki_browser(self, nids: list[int]) -> None:
        ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
        clean_nids = [n for n in (_safe_int(x, 0) for x in nids) if n > 0]
        if not clean_nids:
            showInfo(
                tr(
                    ui_lang,
                    it="Nessuna flashcard Anki collegata a questo quesito.",
                    en="No Anki flashcards are linked to this question.",
                    es="No hay tarjetas de Anki vinculadas a esta pregunta.",
                    fr="Aucune carte Anki n'est associée à cette question.",
                    de="Mit dieser Frage sind keine Anki-Karten verknüpft.",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        query = " or ".join(f"nid:{n}" for n in clean_nids)
        try:
            browser = dialogs.open("Browser", mw)
            if hasattr(browser, "search_for"):
                browser.search_for(query)
            else:
                browser.form.searchEdit.lineEdit().setText(query)
                browser.onSearchActivated()
            browser.activateWindow()
            browser.raise_()
        except Exception as exc:
            showWarning(
                tr(
                    ui_lang,
                    it=f"Impossibile aprire la finestra Sfoglia (Browse) di Anki: {exc}",
                    en=f"Unable to open Anki Browse window: {exc}",
                    es=f"No se pudo abrir la ventana Explorar (Browse) de Anki: {exc}",
                    fr=f"Impossible d'ouvrir la fenêtre Parcourir d'Anki : {exc}",
                    de=f"Anki-Kartenverwaltung (Browse) konnte nicht geöffnet werden: {exc}",
                ),
                title="ClinSym",
                parent=self,
            )

    def _persist_param_defaults(self, patch: dict[str, Any]) -> None:
        # Reload latest settings before patching; keep `card_filter` & `exclude_suspended` session-scoped in Parametri
        mapping = {
            "difficulty": "default_difficulty",
            "question_type": "default_question_type",
            "strategy": "default_sampling_strategy",
            "source_mode": "default_source_mode",
            "question_language": "question_language",
            "open_access_media_enabled": "open_access_media_enabled",
        }
        updates = {s_key: patch[k] for k, s_key in mapping.items() if k in patch}
        if updates:
            try:
                self.settings = update_settings(updates)
            except OSError:
                pass

    def _on_bridge_cmd(self, cmd: str) -> Any:
        if self._closing:
            return None
        try:
            return self._handle_bridge_cmd(cmd)
        except Exception as exc:
            action_name = str(cmd or "").split("::", 1)[0]
            log_exception(f"qbank_window._on_bridge_cmd({action_name})", exc)
            return None

    def _handle_bridge_cmd(self, cmd: str) -> Any:
        import json

        action = cmd
        data: dict[str, Any] = {}
        if "::" in cmd:
            action, raw_json = cmd.split("::", 1)
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = {}

        self._web_ready = True

        if action == "web_ready":
            self._push_state_to_web()

        elif action == "reprobe_ai":
            self.settings = load_settings()
            self._probe_ai_status()
            self._push_state_to_web()

        elif action == "update_params":
            self.session.update_quiz_params(data)
            self._persist_param_defaults(data)
            self._push_state_to_web()

        elif action == "generate_next":
            self._generate_next_question()

        elif action == "goto":
            idx = _safe_int(data.get("index"), 0)
            if 0 <= idx < len(self.session.slots):
                self.session.current_index = idx
                self._safe_save_session()
                self._push_state_to_web()

        elif action == "select_option":
            idx = _safe_int(data.get("index"), 0)
            self.session.select_option(idx, str(data.get("letter") or ""))
            slot = self.session.get_slot(idx)
            if slot is not None:
                self._eval_web_patch(
                    f"if (window.ClinSymApp) window.ClinSymApp.patchOptionState({idx}, "
                    f"{encode_safe_js_json(slot.selected_letter)}, {encode_safe_js_json(slot.strikethrough)});"
                )

        elif action == "toggle_strike":
            idx = _safe_int(data.get("index"), 0)
            slot = self.session.get_slot(idx)
            if slot and slot.status == "ready" and not slot.submitted:
                self.session.toggle_strikethrough(idx, str(data.get("letter") or ""))
                self._eval_web_patch(
                    f"if (window.ClinSymApp) window.ClinSymApp.patchOptionState({idx}, "
                    f"{encode_safe_js_json(slot.selected_letter)}, {encode_safe_js_json(slot.strikethrough)});"
                )

        elif action == "cancel_generation":
            cur_gen_idx = self._gen_slot_index
            self._stop_active_gen_worker()
            target_idx = cur_gen_idx if cur_gen_idx is not None else self.session.current_index
            slot = self.session.get_slot(target_idx)
            if slot and slot.status in ("generating", "pending"):
                slot.status = "error"
                self.session.discard_error_slot(target_idx)
            self._push_state_to_web()

        elif action == "submit_answer":
            self.session.submit_answer(_safe_int(data.get("index"), 0))
            self._push_state_to_web()

        elif action == "reveal_solution":
            self.session.reveal_solution(_safe_int(data.get("index"), 0))
            self._push_state_to_web()

        elif action == "toggle_key_clues":
            idx = _safe_int(data.get("index"), 0)
            self.session.toggle_key_clues(idx)
            slot = self.session.get_slot(idx)
            if slot is not None:
                self._eval_web_patch(
                    f"if (window.ClinSymApp) window.ClinSymApp.patchKeyClues({idx}, "
                    f"{encode_safe_js_json(bool(slot.show_key_clues))});"
                )
            else:
                self._push_state_to_web()

        elif action == "reveal_tip":
            self.session.reveal_attending_tip(_safe_int(data.get("index"), 0))
            self._push_state_to_web()

        elif action == "add_highlight":
            idx = _safe_int(data.get("index"), 0)
            fld = str(data.get("field") or "").strip()
            st_i = _safe_int(data.get("start"), -1)
            en_i = _safe_int(data.get("end"), -1)
            hl_txt = str(data.get("text") or "").strip()[:160]
            slot = self.session.get_slot(idx)
            if slot and len(slot.user_highlights) < 40:
                if fld in ("pres", "eo") and 0 <= st_i < en_i <= 30000 and (en_i - st_i) >= 3:
                    entry = {"field": fld, "start": st_i, "end": en_i, "text": hl_txt}
                    dup = any(
                        isinstance(h, dict) and h.get("field") == fld and h.get("start") == st_i and h.get("end") == en_i
                        for h in slot.user_highlights
                    )
                    if not dup:
                        slot.user_highlights.append(entry)
                        self._safe_save_session()
                        self._push_state_to_web()
                elif len(hl_txt) >= 3 and hl_txt not in slot.user_highlights:
                    slot.user_highlights.append(hl_txt)
                    self._safe_save_session()
                    self._push_state_to_web()

        elif action == "clear_highlights":
            idx = _safe_int(data.get("index"), 0)
            slot = self.session.get_slot(idx)
            if slot and slot.user_highlights:
                slot.user_highlights.clear()
                self._safe_save_session()
                self._push_state_to_web()

        elif action == "discard_error_slot":
            idx = _safe_int(data.get("index"), 0)
            if not self._is_generating() and self.session.discard_error_slot(idx):
                self._push_state_to_web()

        elif action == "finish_session":
            if self._is_generating():
                self._stop_active_gen_worker()
            ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
            for s in self.session.slots:
                if s.status in ("generating", "pending"):
                    s.status = "error"
                    s.error_message = tr(
                        ui_lang,
                        it="Generazione interrotta.",
                        en="Generation cancelled.",
                        es="Generación interrumpida.",
                        fr="Génération interrompue.",
                        de="Erstellung abgebrochen.",
                    )
            self.session.finish_session()
            self._force_summary = True
            self._push_state_to_web()

        elif action == "retry_question":
            if self._is_generating():
                return None
            idx = _safe_int(data.get("index"), 0)
            slot = self.session.get_slot(idx)
            if slot and slot.status in ("error", "pending"):
                if not slot.seed_cards and self.session.pool_cards:
                    slot.seed_cards = [dict(self.session.pool_cards[0])]
                slot.used_params = dict(self.session.quiz_params)
                if not self._ai_status.get("online") and not self._ai_status.get("checking"):
                    self._probe_ai_status()
                self._start_worker_for_slot(idx)

        elif action == "open_settings":
            from .settings_dialog import open_settings_dialog

            open_settings_dialog(parent=self)

        elif action == "open_sources":
            from .sources_dialog import open_sources_dialog

            open_sources_dialog(parent=self)
            self.settings = load_settings()
            self._push_state_to_web()

        elif action == "open_url":
            url = str(data.get("url") or "").strip()
            if _is_safe_external_url(url):
                openLink(url)

        elif action == "open_card_browser":
            nid = _safe_int(data.get("nid"), 0)
            if nid > 0:
                self._open_notes_in_anki_browser([nid])

        elif action == "open_missed_browser":
            summ = self.session.compute_summary()
            self._open_notes_in_anki_browser(list(summ.get("missed_nids") or []))

        elif action == "tutor_chat":
            idx = _safe_int(data.get("index"), 0)
            msg = str(data.get("message") or "").strip()[:1200]
            slot = self.session.get_slot(idx)
            slot_key = self._slot_key(slot) if slot is not None else ""
            if slot and isinstance(slot.question, dict) and msg and slot_key not in self._chat_pending_keys:
                self.settings = load_settings()
                self._chat_req_id += 1
                chat_req_id = self._chat_req_id
                self._chat_active_req_ids[slot_key] = chat_req_id
                self._chat_pending_keys.add(slot_key)
                self._eval_web_patch(
                    f"if (window.ClinSymApp) window.ClinSymApp.patchTutorChat({idx}, "
                    f"{encode_safe_js_json(slot.tutor_chat)}, {encode_safe_js_json(self._pending_chat_indices())});"
                )
                worker: _TutorChatWorker | None = None
                try:
                    worker = _TutorChatWorker(
                        req_id=chat_req_id,
                        slot_key=slot_key,
                        question=slot.question,
                        selected_letter=slot.selected_letter,
                        history=slot.tutor_chat,
                        user_message=msg,
                        settings=self._settings_for_ai_worker(),
                        quiz_params=self.session.quiz_params,
                    )
                    worker.reply_ready.connect(self._on_tutor_reply)
                    try:
                        worker.finished.connect(self._on_tutor_finished_safety)
                    except Exception:
                        pass
                    SERVICES.track_background_thread(worker)
                    self._chat_workers[slot_key] = worker
                    self._stop_chat_watchdog(slot_key)
                    try:
                        wd = QTimer(self)
                        wd.setSingleShot(True)
                        wd.timeout.connect(lambda rid=chat_req_id, k=slot_key, m=msg: self._on_tutor_timeout(rid, k, m))
                        wd.start(60_000)
                        self._chat_watchdogs[slot_key] = wd
                    except Exception:
                        pass
                    worker.start()
                except Exception as exc:
                    if worker is not None:
                        SERVICES.untrack_background_thread(worker)
                    ui_lang = normalize_lang(self.settings.get("ui_language", "en"))
                    self._on_tutor_reply(
                        chat_req_id,
                        slot_key,
                        msg,
                        tr(
                            ui_lang,
                            it=f"Impossibile avviare la richiesta al Tutor: {exc}",
                            en=f"Unable to start Tutor request: {exc}",
                            es=f"No se pudo iniciar la solicitud al Tutor: {exc}",
                            fr=f"Impossible de démarrer la demande au Tuteur : {exc}",
                            de=f"Anfrage an den Tutor konnte nicht gestartet werden: {exc}",
                        ),
                    )

        return None

    def closeEvent(self, event: Any) -> None:
        self._closing = True
        self._stop_active_gen_worker()
        if self._probe_worker is not None:
            self._probe_worker.request_stop()
            try:
                self._probe_worker.probed.disconnect(self._on_ai_probed)
            except Exception:
                pass
            self._probe_worker = None
        self._chat_active_req_ids.clear()
        for sk in list(self._chat_watchdogs.keys()):
            self._stop_chat_watchdog(sk)
        for w in list(self._chat_workers.values()):
            w.request_stop()
            for sig_n, sl_fn in (("reply_ready", self._on_tutor_reply), ("finished", self._on_tutor_finished_safety)):
                try:
                    getattr(w, sig_n).disconnect(sl_fn)
                except Exception:
                    pass
        self._chat_workers.clear()
        self._chat_pending_keys.clear()

        if not self._deleted_from_disk:
            self._safe_save_session(only_if_persisted_or_nonempty=True)

        if hasattr(self.web, "loadFinished"):
            try:
                self.web.loadFinished.disconnect(self._on_web_load_finished)
            except Exception:
                pass
        if hasattr(self.web, "cleanup"):
            try:
                self.web.cleanup()
            except Exception:
                pass
        SERVICES.unregister_window(self)
        super().closeEvent(event)
        try:
            self.deleteLater()
        except Exception:
            pass
