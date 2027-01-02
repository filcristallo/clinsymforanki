"""
Fully Localized Session History & Resume Dialog for ClinSym for Anki (last 10 sessions, zero horizontal clipping).
Allows resuming ongoing ClinSym sessions or reviewing completed clinical sessions.
Prevents opening duplicate windows for an already-open session.
"""

from __future__ import annotations

import datetime
import html
import math
from typing import Any

from aqt.qt import (  # type: ignore
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSize,
    QVBoxLayout,
    QWidget,
)
from aqt.utils import askUser, showWarning, tooltip  # type: ignore

from ..core.i18n import is_singular, localize_difficulty, normalize_lang, tr
from ..core.logging_utils import log_exception
from ..core.session_manager import QBankSession
from ..core.storage import MAX_STORED_SESSIONS, delete_session_snapshot, load_session_history, load_settings
from . import SERVICES
from .qbank_window import ClinSymQBankWindow
from .theme import (
    clamp_dialog_to_screen,
    compute_list_row_height,
    configure_list_widget,
    exec_dialog,
    get_muted_hex,
    get_scoped_dialog_stylesheet,
    get_ui_scale_factor,
    is_dark_mode,
    load_clinsym_icon,
    normalize_ui_scale,
    qt_text,
    set_expanding_label,
    update_list_row_size_hints,
)


_LANG_TO_LOCALE: dict[str, str] = {
    "it": "it_IT",
    "en": "en_US",
    "es": "es_ES",
    "fr": "fr_FR",
    "de": "de_DE",
}


def _format_local_datetime(ts: float, lang: str) -> str:
    """Format a POSIX timestamp according to the active UI locale using QLocale (with safe fallback)."""
    if not math.isfinite(ts) or ts <= 0 or ts > 253402300799:
        return ""
    code = normalize_lang(lang)
    try:
        from aqt.qt import QDateTime, QLocale  # type: ignore

        loc = QLocale(_LANG_TO_LOCALE.get(code, "en_US"))
        fmt_enum = getattr(QLocale, "FormatType", QLocale)
        short_fmt = getattr(fmt_enum, "ShortFormat", 1)
        dt = QDateTime.fromSecsSinceEpoch(int(ts))
        if dt.isValid():
            return str(loc.toString(dt, short_fmt))
    except Exception:
        pass
    try:
        dt_py = datetime.datetime.fromtimestamp(ts)
        if code == "en":
            return dt_py.strftime("%Y-%m-%d %H:%M")
        if code == "de":
            return dt_py.strftime("%d.%m.%Y %H:%M")
        return dt_py.strftime("%d/%m/%Y %H:%M")
    except (OSError, OverflowError, ValueError):
        return ""


def _format_local_decimal(val: float, lang: str, decimals: int = 1) -> str:
    """Format a decimal value according to the active UI locale using QLocale (with safe fallback)."""
    code = normalize_lang(lang)
    fval = float(val) if math.isfinite(float(val)) else 0.0
    try:
        from aqt.qt import QLocale  # type: ignore

        loc = QLocale(_LANG_TO_LOCALE.get(code, "en_US"))
        return str(loc.toString(fval, "f", int(decimals)))
    except Exception:
        s = f"{fval:.{int(decimals)}f}"
        if code in ("it", "es", "fr", "de"):
            return s.replace(".", ",")
        return s


class HistoryDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.settings = load_settings()
        self.lang = normalize_lang(self.settings.get("ui_language", "it"))
        self.dark = is_dark_mode(self.settings)
        self.ui_scale = normalize_ui_scale(self.settings.get("ui_scale", "normal"))
        self._sf = get_ui_scale_factor(self.settings)
        self._ctrl_h = max(32, int(round(34 * self._sf)))

        self.setWindowTitle(
            tr(
                self.lang,
                it="ClinSym — Sessioni e storico",
                en="ClinSym — Session History",
                es="ClinSym — Historial de sesiones",
                fr="ClinSym — Historique des sessions",
                de="ClinSym — Sitzungsverlauf",
            )
        )
        icon = load_clinsym_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        self.setMinimumSize(650, 440)
        clamp_dialog_to_screen(self, int(round(740 * self._sf)), int(round(520 * self._sf)))
        self.setStyleSheet(get_scoped_dialog_stylesheet(self.dark, self.ui_scale))

        root = QVBoxLayout(self)
        hdr = QLabel(
            tr(
                self.lang,
                it=f"Sessioni ClinSym salvate (ultime {MAX_STORED_SESSIONS})",
                en=f"Saved ClinSym Sessions (last {MAX_STORED_SESSIONS})",
                es=f"Sesiones guardadas de ClinSym (últimas {MAX_STORED_SESSIONS})",
                fr=f"Sessions ClinSym enregistrées ({MAX_STORED_SESSIONS} dernières)",
                de=f"Gespeicherte ClinSym-Sitzungen (letzte {MAX_STORED_SESSIONS})",
            )
        )
        hdr.setStyleSheet(f"font-size: {max(14, int(round(15 * self._sf)))}px; font-weight: 800;")
        set_expanding_label(hdr)
        root.addWidget(hdr)

        self.lbl_stats = QLabel("")
        set_expanding_label(self.lbl_stats)
        self.lbl_stats.setProperty("muted", "true")
        root.addWidget(self.lbl_stats)

        self.list_w = QListWidget()
        configure_list_widget(self.list_w)
        root.addWidget(self.list_w, 1)

        foot = QHBoxLayout()
        btn_close = QPushButton(qt_text(tr(self.lang, it="Chiudi", en="Close", es="Cerrar", fr="Fermer", de="Schließen")))
        btn_close.setMinimumHeight(self._ctrl_h)
        btn_close.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(btn_close)
        root.addLayout(foot)

        self._reload()

    def _update_row_size_hints(self) -> None:
        update_list_row_size_hints(self, self.list_w, self._sf, self._ctrl_h)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._update_row_size_hints()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._update_row_size_hints()

    def _reload(self) -> None:
        self.list_w.clear()
        try:
            entries = load_session_history()
        except OSError as exc:
            log_exception("history_dialog._reload", exc)
            showWarning(
                tr(
                    self.lang,
                    it="Impossibile leggere lo storico delle sessioni (file temporaneamente bloccato).",
                    en="Unable to read session history (file may be temporarily locked).",
                    es="No se pudo leer el historial de sesiones (archivo bloqueado temporalmente).",
                    fr="Impossible de lire l'historique des sessions (fichier temporairement verrouillé).",
                    de="Sitzungsverlauf konnte nicht gelesen werden (Datei vorübergehend gesperrt).",
                ),
                title="ClinSym",
                parent=self,
            )
            entries = []

        tot_ans = 0
        tot_corr = 0
        for e in entries:
            try:
                tot_ans += int(e.get("answered_count", 0) or 0)
                tot_corr += int(e.get("correct_count", 0) or 0)
            except (ValueError, TypeError):
                continue

        avg_acc_str = f"{_format_local_decimal(100.0 * tot_corr / tot_ans, self.lang, 1)}%" if tot_ans > 0 else "—"
        n_sess = len(entries)
        sess_lbl = (
            tr(self.lang, it="sessione salvata", en="saved session", es="sesión guardada", fr="session enregistrée", de="gespeicherte Sitzung")
            if is_singular(self.lang, n_sess)
            else tr(self.lang, it="sessioni salvate", en="saved sessions", es="sesiones guardadas", fr="sessions enregistrées", de="gespeicherte Sitzungen")
        )
        q_lbl = (
            tr(self.lang, it="quesito risposto", en="answered question", es="pregunta respondida", fr="question répondue", de="beantwortete Frage")
            if is_singular(self.lang, tot_ans)
            else tr(self.lang, it="quesiti risposti", en="answered questions", es="preguntas respondidas", fr="questions répondues", de="beantwortete Fragen")
        )
        acc_lbl = tr(self.lang, it="Accuratezza media", en="Average accuracy", es="Precisión media", fr="Précision moyenne", de="Durchschn. Genauigkeit")
        self.lbl_stats.setText(f"{n_sess} {sess_lbl} • {tot_ans} {q_lbl} • {acc_lbl}: {avg_acc_str}")

        if not entries:
            item = QListWidgetItem(
                tr(
                    self.lang,
                    it="Nessuna sessione salvata. Seleziona delle flashcard in Sfoglia (Browse) per iniziare.",
                    en="No saved sessions yet. Select flashcards in Anki Browse to start a session.",
                    es="Aún no hay sesiones guardadas. Selecciona tarjetas en Explorar (Browse) para comenzar.",
                    fr="Aucune session enregistrée. Sélectionnez des cartes dans Parcourir pour commencer.",
                    de="Noch keine gespeicherten Sitzungen. Wähle Karten in der Kartenverwaltung (Browse), um zu starten.",
                )
            )
            try:
                from aqt.qt import Qt  # type: ignore

                flags_enum = getattr(Qt, "ItemFlag", Qt)
                if hasattr(flags_enum, "NoItemFlags"):
                    item.setFlags(flags_enum.NoItemFlags)
            except Exception:
                pass
            self.list_w.addItem(item)
            return

        muted_hex = get_muted_hex(self.dark)
        vp = self.list_w.viewport() if hasattr(self.list_w, "viewport") else self.list_w
        for e in entries:
            try:
                sid = str(e.get("session_id") or "").strip()
                if not sid:
                    continue
                ts = float(e.get("updated_at") or e.get("created_at") or 0)
                date_str = _format_local_datetime(ts, self.lang)
                completed = bool(e.get("completed"))
                ans = int(e.get("answered_count", 0) or 0)
                rev = int(e.get("revealed_count", 0) or 0)
                done_cnt = ans + rev
                tot = int(e.get("total_questions", 0) or 0)
                corr = int(e.get("correct_count", 0) or 0)
                wrong = int(e.get("wrong_count", 0) or 0)
                acc_str = f"{_format_local_decimal(100.0 * corr / ans, self.lang, 1)}%" if ans > 0 else "—"
                diff = html.escape(localize_difficulty(e.get("difficulty") or "Intermedio", self.lang))
                title_safe = html.escape(str(e.get("title") or "ClinSym"))
                if completed:
                    status_tag = tr(self.lang, it="Completata", en="Completed", es="Completada", fr="Terminée", de="Abgeschlossen")
                elif tot > 0:
                    status_tag = tr(
                        self.lang,
                        it=f"In corso ({done_cnt}/{tot})",
                        en=f"In progress ({done_cnt}/{tot})",
                        es=f"En curso ({done_cnt}/{tot})",
                        fr=f"En cours ({done_cnt}/{tot})",
                        de=f"Laufend ({done_cnt}/{tot})",
                    )
                else:
                    status_tag = tr(self.lang, it="Pronta", en="Ready", es="Lista", fr="Prête", de="Bereit")

                item = QListWidgetItem()
                row_w = QWidget(vp)
                row_l = QHBoxLayout(row_w)
                row_l.setContentsMargins(6, 5, 6, 5)
                row_l.setSpacing(8)

                sub_px = max(11, int(round(11.5 * self._sf)))
                corr_w = tr(self.lang, it="Corrette", en="Correct", es="Correctas", fr="Correctes", de="Richtig")
                wrong_w = tr(self.lang, it="Errate", en="Wrong", es="Incorrectas", fr="Incorrectes", de="Falsch")
                acc_w = tr(self.lang, it="Accuratezza", en="Accuracy", es="Precisión", fr="Précision", de="Genauigkeit")
                rev_w = tr(self.lang, it="Consultate", en="Viewed", es="Consultadas", fr="Consultées", de="Angesehen")
                rev_part = f" • {rev_w}: {rev}" if rev > 0 else ""
                lbl = QLabel(
                    f"<b>{title_safe}</b> — <span style='color:{muted_hex};'>{status_tag}</span><br>"
                    f"<span style='font-size:{sub_px}px;color:{muted_hex};'>{date_str} • {diff} • "
                    f"{corr_w}: {corr} / {wrong_w}: {wrong}{rev_part} • {acc_w}: <b>{acc_str}</b></span>"
                )
                set_expanding_label(lbl)
                row_l.addWidget(lbl, 1)

                btn_h = self._ctrl_h
                raw_title = str(e.get("title") or "ClinSym")
                open_lbl = (
                    tr(self.lang, it="Rivedi", en="Review", es="Revisar", fr="Revoir", de="Ansehen")
                    if completed
                    else tr(self.lang, it="Riprendi", en="Resume", es="Reanudar", fr="Reprendre", de="Fortsetzen")
                )
                btn_open = QPushButton(qt_text(open_lbl))
                btn_open.setAccessibleName(f"{open_lbl}: {raw_title}")
                btn_open.setMinimumHeight(btn_h)
                btn_open.setProperty("primary", "true" if not completed else "false")
                btn_open.clicked.connect(lambda _c=False, s_id=sid: self._open_session(s_id))
                row_l.addWidget(btn_open)

                del_lbl = tr(self.lang, it="Elimina", en="Delete", es="Eliminar", fr="Supprimer", de="Löschen")
                btn_del = QPushButton(qt_text(del_lbl))
                btn_del.setAccessibleName(f"{del_lbl}: {raw_title}")
                btn_del.setMinimumHeight(btn_h)
                btn_del.setProperty("danger", "true")
                btn_del.clicked.connect(lambda _c=False, s_id=sid, ttl=raw_title: self._delete_session(s_id, ttl))
                row_l.addWidget(btn_del)

                vp_w = vp.width() if hasattr(vp, "width") else 0
                target_w = max(320, vp_w - 8) if vp_w > 120 else 440
                min_floor = max(int(round(72 * self._sf)), btn_h + int(round(34 * self._sf)))
                min_row_h = compute_list_row_height(row_w, target_w, min_floor)
                item.setSizeHint(QSize(0, min_row_h))
                self.list_w.addItem(item)
                self.list_w.setItemWidget(item, row_w)
            except Exception:
                continue

    def _open_session(self, session_id: str) -> None:
        existing = SERVICES.find_window_for_session(session_id)
        if existing is not None:
            self.accept()
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return

        sess = QBankSession.load(session_id)
        if sess is None:
            showWarning(
                tr(
                    self.lang,
                    it="Impossibile caricare questa sessione.",
                    en="Unable to load this session.",
                    es="No se pudo cargar esta sesión.",
                    fr="Impossible de charger cette session.",
                    de="Diese Sitzung konnte nicht geladen werden.",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        self.accept()
        win = ClinSymQBankWindow(sess)
        win.show()
        win.raise_()
        win.activateWindow()

    def _delete_session(self, session_id: str, title: str) -> None:
        if not askUser(
            tr(
                self.lang,
                it=f"Vuoi eliminare definitivamente la sessione «{title}»?",
                en=f"Permanently delete session «{title}»?",
                es=f"¿Eliminar definitivamente la sesión «{title}»?",
                fr=f"Supprimer définitivement la session « {title} » ?",
                de=f"Die Sitzung «{title}» dauerhaft löschen?",
            ),
            parent=self,
            title="ClinSym",
        ):
            return
        open_win = SERVICES.find_window_for_session(session_id)
        if open_win is not None:
            try:
                setattr(open_win, "_deleted_from_disk", True)
                open_win.close()
            except Exception:
                pass
        try:
            delete_session_snapshot(session_id)
        except OSError as exc:
            log_exception("history_dialog._delete_session", exc)
            showWarning(
                tr(
                    self.lang,
                    it="Impossibile eliminare la sessione (file temporaneamente bloccato).",
                    en="Unable to delete this session (file may be temporarily locked).",
                    es="No se pudo eliminar la sesión (archivo bloqueado temporalmente).",
                    fr="Impossible de supprimer cette session (fichier temporairement verrouillé).",
                    de="Diese Sitzung konnte nicht gelöscht werden (Datei vorübergehend gesperrt).",
                ),
                title="ClinSym",
                parent=self,
            )
            return
        self._reload()
        tooltip(
            tr(self.lang, it="Sessione eliminata.", en="Session deleted.", es="Sesión eliminada.", fr="Session supprimée.", de="Sitzung gelöscht."),
            parent=self,
        )


def open_history_dialog(parent: Any = None) -> None:
    dlg = HistoryDialog(parent=parent)
    exec_dialog(dlg)
