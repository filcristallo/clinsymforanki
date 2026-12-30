"""
Fully Localized Session History & Resume Dialog for ClinSym for Anki (last 10 sessions, zero horizontal clipping).
Allows resuming ongoing ClinSym sessions or reviewing completed clinical sessions.
Prevents opening duplicate windows for an already-open session.
"""

from __future__ import annotations

import datetime
import html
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

from ..core.i18n import localize_difficulty, normalize_lang, tr
from ..core.session_manager import QBankSession
from ..core.storage import MAX_STORED_SESSIONS, delete_session_snapshot, load_session_history, load_settings
from . import SERVICES
from .qbank_window import ClinSymQBankWindow
from .theme import (
    clamp_dialog_to_screen,
    configure_list_widget,
    exec_dialog,
    get_muted_hex,
    get_scoped_dialog_stylesheet,
    get_ui_scale_factor,
    is_dark_mode,
    load_clinsym_icon,
    normalize_ui_scale,
    set_expanding_label,
)


class HistoryDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.settings = load_settings()
        self.lang = normalize_lang(self.settings.get("ui_language", "it"))
        self.dark = is_dark_mode(self.settings)
        self.ui_scale = normalize_ui_scale(self.settings.get("ui_scale", "normal"))
        self._sf = get_ui_scale_factor(self.settings)
        self._ctrl_h = max(32, int(round(34 * self._sf)))

        self.setWindowTitle(tr(self.lang, it="ClinSym — Sessioni e storico", en="ClinSym — Session History"))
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
        btn_close = QPushButton(tr(self.lang, it="Chiudi", en="Close"))
        btn_close.setMinimumHeight(self._ctrl_h)
        btn_close.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(btn_close)
        root.addLayout(foot)

        self._reload()

    def _reload(self) -> None:
        self.list_w.clear()
        entries = load_session_history()

        tot_ans = 0
        tot_corr = 0
        for e in entries:
            try:
                tot_ans += int(e.get("answered_count", 0) or 0)
                tot_corr += int(e.get("correct_count", 0) or 0)
            except (ValueError, TypeError):
                continue

        avg_acc_str = f"{(100.0 * tot_corr / tot_ans):.1f}%" if tot_ans > 0 else "—"
        n_sess = len(entries)
        sess_lbl = (
            tr(self.lang, it="sessione salvata", en="saved session")
            if n_sess == 1
            else tr(self.lang, it="sessioni salvate", en="saved sessions")
        )
        q_lbl = (
            tr(self.lang, it="quesito risposto", en="answered question")
            if tot_ans == 1
            else tr(self.lang, it="quesiti risposti", en="answered questions")
        )
        acc_lbl = tr(self.lang, it="Accuratezza media", en="Average accuracy")
        self.lbl_stats.setText(f"{n_sess} {sess_lbl} • {tot_ans} {q_lbl} • {acc_lbl}: {avg_acc_str}")

        if not entries:
            item = QListWidgetItem(
                tr(
                    self.lang,
                    it="Nessuna sessione salvata. Seleziona delle flashcard in Sfoglia (Browse) per iniziare.",
                    en="No saved sessions yet. Select flashcards in Anki Browse to start a session.",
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
                date_str = datetime.datetime.fromtimestamp(ts).strftime("%d/%m/%Y %H:%M") if ts > 0 else ""
                completed = bool(e.get("completed"))
                ans = int(e.get("answered_count", 0) or 0)
                rev = int(e.get("revealed_count", 0) or 0)
                done_cnt = ans + rev
                tot = int(e.get("total_questions", 0) or 0)
                corr = int(e.get("correct_count", 0) or 0)
                wrong = int(e.get("wrong_count", 0) or 0)
                acc_str = f"{(100.0 * corr / ans):.1f}%" if ans > 0 else "—"
                diff = html.escape(localize_difficulty(e.get("difficulty") or "Intermedio", self.lang))
                title_safe = html.escape(str(e.get("title") or "ClinSym"))
                if completed:
                    status_tag = tr(self.lang, it="Completata", en="Completed")
                elif tot > 0:
                    status_tag = tr(self.lang, it=f"In corso ({done_cnt}/{tot})", en=f"In progress ({done_cnt}/{tot})")
                else:
                    status_tag = tr(self.lang, it="Pronta", en="Ready")

                item = QListWidgetItem()
                row_w = QWidget(vp)
                row_l = QHBoxLayout(row_w)
                row_l.setContentsMargins(6, 5, 6, 5)
                row_l.setSpacing(8)

                sub_px = max(11, int(round(11.5 * self._sf)))
                corr_w = tr(self.lang, it="Corrette", en="Correct")
                wrong_w = tr(self.lang, it="Errate", en="Wrong")
                acc_w = tr(self.lang, it="Accuratezza", en="Accuracy")
                rev_w = tr(self.lang, it="Consultate", en="Viewed")
                rev_part = f" • {rev_w}: {rev}" if rev > 0 else ""
                lbl = QLabel(
                    f"<b>{title_safe}</b> — <span style='color:{muted_hex};'>{status_tag}</span><br>"
                    f"<span style='font-size:{sub_px}px;color:{muted_hex};'>{date_str} • {diff} • "
                    f"{corr_w}: {corr} / {wrong_w}: {wrong}{rev_part} • {acc_w}: <b>{acc_str}</b></span>"
                )
                set_expanding_label(lbl)
                row_l.addWidget(lbl, 1)

                btn_h = self._ctrl_h
                btn_open = QPushButton(
                    tr(self.lang, it="Rivedi", en="Review")
                    if completed
                    else tr(self.lang, it="Riprendi", en="Resume")
                )
                btn_open.setMinimumHeight(btn_h)
                btn_open.setProperty("primary", "true" if not completed else "false")
                btn_open.clicked.connect(lambda _c=False, s_id=sid: self._open_session(s_id))
                row_l.addWidget(btn_open)

                btn_del = QPushButton(tr(self.lang, it="Elimina", en="Delete"))
                btn_del.setMinimumHeight(btn_h)
                btn_del.setProperty("danger", "true")
                btn_del.clicked.connect(lambda _c=False, s_id=sid, ttl=str(e.get("title") or "ClinSym"): self._delete_session(s_id, ttl))
                row_l.addWidget(btn_del)

                row_w.ensurePolished()
                vp_w = vp.width() if hasattr(vp, "width") else 0
                if vp_w > 240:
                    row_w.resize(max(440, vp_w - 8), 0)
                row_l.activate()
                hint_h = row_w.sizeHint().height() if hasattr(row_w, "sizeHint") else 0
                min_row_h = max(hint_h + 8, int(round(72 * self._sf)), btn_h + int(round(34 * self._sf)))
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
            showWarning(tr(self.lang, it="Impossibile caricare questa sessione.", en="Unable to load this session."), title="ClinSym", parent=self)
            return
        self.accept()
        win = ClinSymQBankWindow(sess)
        win.show()
        win.raise_()
        win.activateWindow()

    def _delete_session(self, session_id: str, title: str) -> None:
        if not askUser(
            tr(self.lang, it=f"Vuoi eliminare definitivamente la sessione «{title}»?", en=f"Permanently delete session «{title}»?"),
            parent=self,
            title="ClinSym",
        ):
            return
        delete_session_snapshot(session_id)
        self._reload()
        tooltip(tr(self.lang, it="Sessione eliminata.", en="Session deleted."), parent=self)


def open_history_dialog(parent: Any = None) -> None:
    dlg = HistoryDialog(parent=parent)
    exec_dialog(dlg)
