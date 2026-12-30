"""
Fully Localized Local RAG Document Library Dialog for ClinSym for Anki (zero horizontal clipping across all 4 UI scales).
Upload & index local PDF, DOCX, MD, TXT files in a background QThread, toggle active/inactive per file,
view detected chapters, and remove files safely.
"""

from __future__ import annotations

import html
from pathlib import Path
import threading
from typing import Any

from aqt.qt import (  # type: ignore
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSize,
    QThread,
    QVBoxLayout,
    QWidget,
    pyqtSignal,
)
from aqt.utils import askUser, showInfo, showWarning, tooltip  # type: ignore

from ..core.document_parser import MAX_DOCUMENT_BYTES
from ..core.i18n import normalize_lang, tr
from ..core.llm_client import LLMClient
from ..core.rag_engine import LocalRAGEngine
from ..core.storage import load_settings, save_settings
from . import SERVICES, get_services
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
    set_plain_text_format,
)


class _IndexWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, file_paths: list[str], rag: LocalRAGEngine, settings: dict[str, Any], lang: str = "it") -> None:
        super().__init__()
        self.file_paths = list(file_paths)
        self.rag = rag
        self.settings = dict(settings)
        self.lang = normalize_lang(lang)
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        probe: LLMClient | None = None
        try:
            probe = LLMClient()
            probe.configure_from_settings(self.settings)
            st = probe.check_status(timeout=2.5)
            embed_model = str(st.get("embed_model_name") or "bm25_only") if st.get("has_semantic_embed") else "bm25_only"
            indexed_hashes: list[str] = []
            total = max(len(self.file_paths), 1)
            for i, fp in enumerate(self.file_paths):
                if self._stop_event.is_set():
                    break
                p = Path(fp)
                if not p.is_file():
                    continue
                size_b = p.stat().st_size
                if size_b > MAX_DOCUMENT_BYTES:
                    max_mb = MAX_DOCUMENT_BYTES // (1024 * 1024)
                    raise ValueError(
                        tr(
                            self.lang,
                            it=f"Il file «{p.name}» supera la dimensione massima supportata ({max_mb} MB).",
                            en=f"File «{p.name}» exceeds the maximum supported size ({max_mb} MB).",
                        )
                    )
                raw = p.read_bytes()

                def _cb(frac: float, msg: str, idx: int = i) -> None:
                    if not self._stop_event.is_set():
                        overall = int(((idx + frac) / total) * 100)
                        self.progress.emit(min(100, max(0, overall)), msg)

                meta = self.rag.index_file(p.name, raw, embed_model=embed_model, status_callback=_cb)
                indexed_hashes.append(str(meta["doc_hash"]))
            if not self._stop_event.is_set():
                self.finished_ok.emit(indexed_hashes)
        except Exception as exc:
            if not self._stop_event.is_set():
                self.failed.emit(str(exc))
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass


class SourcesDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.settings = load_settings()
        self.lang = normalize_lang(self.settings.get("ui_language", "it"))
        self.dark = is_dark_mode(self.settings)
        self.ui_scale = normalize_ui_scale(self.settings.get("ui_scale", "normal"))
        self._sf = get_ui_scale_factor(self.settings)
        self._ctrl_h = max(32, int(round(34 * self._sf)))
        self._worker: _IndexWorker | None = None
        self._indexing = False
        self._has_docs = False
        self._closing = False

        self.setWindowTitle(tr(self.lang, it="ClinSym — Fonti Locali (RAG)", en="ClinSym — Local Sources (RAG)"))
        icon = load_clinsym_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        self.setMinimumSize(640, 480)
        clamp_dialog_to_screen(self, int(round(760 * self._sf)), int(round(560 * self._sf)))
        self.setStyleSheet(get_scoped_dialog_stylesheet(self.dark, self.ui_scale))

        root = QVBoxLayout(self)

        title = QLabel(tr(self.lang, it="Libreria Documenti Clinici Locali (PDF, DOCX, MD, TXT)", en="Local Clinical Documents Library (PDF, DOCX, MD, TXT)"))
        title.setStyleSheet(f"font-size: {max(14, int(round(15 * self._sf)))}px; font-weight: 800;")
        set_expanding_label(title)
        root.addWidget(title)

        desc = QLabel(
            tr(
                self.lang,
                it="Carica sbobine, dispense, libri o linee guida locali. I documenti selezionati verranno consultati automaticamente insieme alle tue flashcard Anki durante la generazione dei quesiti.",
                en="Upload local notes, textbooks, or guidelines. Checked documents are queried alongside your Anki flashcards when generating clinical questions.",
            )
        )
        set_expanding_label(desc)
        desc.setProperty("muted", "true")
        root.addWidget(desc)

        top_bar = QHBoxLayout()
        self.btn_upload = QPushButton(tr(self.lang, it="Carica documenti (PDF, DOCX, MD, TXT)", en="Upload documents (PDF, DOCX, MD, TXT)"))
        self.btn_upload.setProperty("primary", "true")
        self.btn_upload.setMinimumHeight(self._ctrl_h)
        self.btn_upload.clicked.connect(self._on_upload)
        top_bar.addWidget(self.btn_upload)

        self.btn_all = QPushButton(tr(self.lang, it="Attiva tutti", en="Enable all"))
        self.btn_all.setMinimumHeight(self._ctrl_h)
        self.btn_all.clicked.connect(lambda: self._toggle_all(True))
        self.btn_none = QPushButton(tr(self.lang, it="Disattiva tutti", en="Disable all"))
        self.btn_none.setMinimumHeight(self._ctrl_h)
        self.btn_none.clicked.connect(lambda: self._toggle_all(False))
        top_bar.addStretch(1)
        top_bar.addWidget(self.btn_all)
        top_bar.addWidget(self.btn_none)
        root.addLayout(top_bar)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        self.lbl_prog = QLabel("")
        set_plain_text_format(self.lbl_prog)
        set_expanding_label(self.lbl_prog)
        self.lbl_prog.setProperty("muted", "true")
        self.lbl_prog.setVisible(False)
        root.addWidget(self.progress_bar)
        root.addWidget(self.lbl_prog)

        g_list = QGroupBox(tr(self.lang, it="Documenti indicizzati", en="Indexed documents"))
        gl_lay = QVBoxLayout(g_list)
        self.list_docs = QListWidget()
        configure_list_widget(self.list_docs)
        gl_lay.addWidget(self.list_docs)
        root.addWidget(g_list, 1)

        foot = QHBoxLayout()
        self.btn_close = QPushButton(tr(self.lang, it="Chiudi", en="Close"))
        self.btn_close.setMinimumHeight(self._ctrl_h)
        self.btn_close.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(self.btn_close)
        root.addLayout(foot)

        self._reload_list()

    def _set_indexing_state(self, active: bool) -> None:
        self._indexing = active
        self.btn_upload.setEnabled(not active)
        self.btn_all.setEnabled((not active) and self._has_docs)
        self.btn_none.setEnabled((not active) and self._has_docs)
        self.list_docs.setEnabled(not active)
        self.progress_bar.setVisible(active)
        self.lbl_prog.setVisible(active)
        self.btn_close.setText(
            tr(self.lang, it="Annulla", en="Cancel", es="Cancelar", fr="Annuler", de="Abbrechen")
            if active
            else tr(self.lang, it="Chiudi", en="Close", es="Cerrar", fr="Fermer", de="Schließen")
        )

    def _reload_list(self) -> None:
        self.list_docs.clear()
        svc = get_services()
        assert svc.rag
        docs = svc.rag.list_cached_documents()
        active_set = set(self.settings.get("active_doc_hashes") or [])
        valid_hashes = {str(d["doc_hash"]) for d in docs}
        clean_active = [h for h in active_set if h in valid_hashes]
        if len(clean_active) != len(active_set):
            self.settings["active_doc_hashes"] = clean_active
            save_settings(self.settings)

        has_docs = len(docs) > 0
        self._has_docs = has_docs
        self.btn_all.setEnabled(has_docs and not self._indexing)
        self.btn_none.setEnabled(has_docs and not self._indexing)

        if not has_docs:
            item = QListWidgetItem(
                tr(
                    self.lang,
                    it="Nessun documento caricato. Usa «Carica documenti» per importare sbobine, dispense, libri o linee guida (PDF, DOCX, MD, TXT).",
                    en="No documents uploaded yet. Use «Upload documents» to import local notes, textbooks, or guidelines (PDF, DOCX, MD, TXT).",
                )
            )
            try:
                from aqt.qt import Qt  # type: ignore

                flags_enum = getattr(Qt, "ItemFlag", Qt)
                if hasattr(flags_enum, "NoItemFlags"):
                    item.setFlags(flags_enum.NoItemFlags)
            except Exception:
                pass
            self.list_docs.addItem(item)
            return

        muted_hex = get_muted_hex(self.dark)
        vp = self.list_docs.viewport() if hasattr(self.list_docs, "viewport") else self.list_docs
        for d in docs:
            dh = str(d["doc_hash"])
            item = QListWidgetItem()
            row_w = QWidget(vp)
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(6, 5, 6, 5)
            row_l.setSpacing(8)

            chk = QCheckBox()
            chk.setChecked(dh in clean_active)
            chk.toggled.connect(lambda checked, h=dh: self._on_doc_toggled(h, checked))
            row_l.addWidget(chk)

            ch_cnt = len(d.get("chapters") or [])
            tot_pages = int(d.get("total_pages", 1) or 1)
            num_chunks = int(d.get("num_chunks", 1) or 1)
            is_vec = int(d.get("embed_dim", 0) or 0) > 0
            emb_tag = (
                tr(self.lang, it="Ricerca semantica (Gemini)", en="Semantic search (Gemini)")
                if is_vec
                else tr(self.lang, it="Parole chiave (offline)", en="Keyword search (offline)")
            )
            fname_safe = html.escape(str(d.get("filename") or "Document"))
            sz_safe = html.escape(str(d.get("cache_size_human") or ""))
            sub_px = max(11, int(round(11.5 * self._sf)))
            pg_w = tr(self.lang, it="pag.", en="p.")
            sec_w = tr(self.lang, it="sezioni", en="sections")
            cap_w = tr(self.lang, it="capitoli", en="chapters")
            lbl = QLabel(
                f"<b>{fname_safe}</b><br>"
                f"<span style='font-size:{sub_px}px;color:{muted_hex};'>{tot_pages} {pg_w} • "
                f"{num_chunks} {sec_w} • {ch_cnt} {cap_w} • {emb_tag} ({sz_safe})</span>"
            )
            set_expanding_label(lbl)
            lbl.setToolTip(
                tr(
                    self.lang,
                    it="Parole chiave (BM25): indice testuale locale pronto anche offline.\nRicerca semantica (Gemini): attiva configurando la tua chiave API Gemini in Impostazioni.",
                    en="Keyword search (BM25): instant local offline index.\nSemantic search (Gemini): enabled automatically when a Gemini API key is configured in Settings.",
                )
            )
            row_l.addWidget(lbl, 1)

            btn_h = self._ctrl_h
            if ch_cnt > 0:
                btn_ch = QPushButton(tr(self.lang, it=f"Capitoli ({ch_cnt})", en=f"Chapters ({ch_cnt})"))
                btn_ch.setMinimumHeight(btn_h)
                btn_ch.clicked.connect(lambda _c=False, doc=d: self._show_chapters(doc))
                row_l.addWidget(btn_ch)

            btn_del = QPushButton(tr(self.lang, it="Elimina", en="Delete"))
            btn_del.setMinimumHeight(btn_h)
            btn_del.setProperty("danger", "true")
            btn_del.clicked.connect(lambda _c=False, h=dh, fn=str(d.get("filename") or ""): self._delete_doc(h, fn))
            row_l.addWidget(btn_del)

            row_w.ensurePolished()
            vp_w = vp.width() if hasattr(vp, "width") else 0
            if vp_w > 240 and hasattr(row_w, "setFixedWidth"):
                row_w.resize(max(440, vp_w - 8), 0)
            row_l.activate()
            hint_h = row_w.sizeHint().height() if hasattr(row_w, "sizeHint") else 0
            min_row_h = max(hint_h + 8, int(round(72 * self._sf)), btn_h + int(round(34 * self._sf)))
            item.setSizeHint(QSize(0, min_row_h))
            self.list_docs.addItem(item)
            self.list_docs.setItemWidget(item, row_w)

    def _on_doc_toggled(self, doc_hash: str, active: bool) -> None:
        cur = list(self.settings.get("active_doc_hashes") or [])
        if active and doc_hash not in cur:
            cur.append(doc_hash)
        elif not active and doc_hash in cur:
            cur = [h for h in cur if h != doc_hash]
        self.settings["active_doc_hashes"] = cur
        save_settings(self.settings)
        SERVICES.notify_settings_changed()

    def _toggle_all(self, enable: bool) -> None:
        if self._indexing:
            return
        svc = get_services()
        assert svc.rag
        docs = svc.rag.list_cached_documents()
        self.settings["active_doc_hashes"] = [str(d["doc_hash"]) for d in docs] if enable else []
        save_settings(self.settings)
        SERVICES.notify_settings_changed()
        self._reload_list()

    def _show_chapters(self, doc: dict[str, Any]) -> None:
        pg_w = tr(self.lang, it="Pag.", en="p.")
        lines = [f"{pg_w} {c['page']} — {c['title']}" for c in (doc.get("chapters") or [])[:40]]
        showInfo(
            "\n".join(lines) or tr(self.lang, it="Nessun capitolo rilevato.", en="No chapters detected."),
            title=tr(self.lang, it=f"ClinSym — Capitoli di {doc.get('filename', 'Documento')}", en=f"ClinSym — Chapters of {doc.get('filename', 'Document')}"),
            parent=self,
        )

    def _delete_doc(self, doc_hash: str, filename: str) -> None:
        if self._indexing:
            return
        if not askUser(
            tr(self.lang, it=f"Vuoi rimuovere il documento «{filename}» dalla libreria locale?", en=f"Remove «{filename}» from the local library?"),
            parent=self,
            title="ClinSym",
        ):
            return
        svc = get_services()
        assert svc.rag
        svc.rag.delete_cached_document(doc_hash)
        cur = [h for h in (self.settings.get("active_doc_hashes") or []) if h != doc_hash]
        self.settings["active_doc_hashes"] = cur
        save_settings(self.settings)
        SERVICES.notify_settings_changed()
        self._reload_list()
        tooltip(tr(self.lang, it=f"Documento rimosso: {filename}", en=f"Document removed: {filename}"), parent=self)

    def _on_upload(self) -> None:
        if self._indexing:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr(self.lang, it="Seleziona documenti clinici (PDF, DOCX, MD, TXT)", en="Select clinical documents (PDF, DOCX, MD, TXT)"),
            "",
            tr(self.lang, it="Documenti Clinici (*.pdf *.docx *.md *.txt);;Tutti i file (*.*)", en="Clinical Documents (*.pdf *.docx *.md *.txt);;All files (*.*)"),
        )
        if not paths:
            return
        svc = get_services()
        assert svc.rag
        self.progress_bar.setValue(0)
        self.lbl_prog.setText(tr(self.lang, it="Avvio indicizzazione...", en="Starting indexing..."))
        self._set_indexing_state(True)

        worker = _IndexWorker(list(paths), rag=svc.rag, settings=self.settings, lang=self.lang)
        worker.progress.connect(self._on_index_progress)
        worker.finished_ok.connect(self._on_index_done)
        worker.failed.connect(self._on_index_err)
        SERVICES.track_background_thread(worker)
        self._worker = worker
        worker.start()

    def _on_index_progress(self, pct: int, msg: str) -> None:
        if self._closing:
            return
        self.progress_bar.setValue(pct)
        self.lbl_prog.setText(msg)

    def _on_index_done(self, new_hashes: list[str]) -> None:
        self._worker = None
        if self._closing:
            return
        self._set_indexing_state(False)
        cur = list(self.settings.get("active_doc_hashes") or [])
        for h in new_hashes:
            if h not in cur:
                cur.append(h)
        self.settings["active_doc_hashes"] = cur
        save_settings(self.settings)
        self._reload_list()
        SERVICES.notify_settings_changed()
        n = len(new_hashes)
        msg = (
            tr(self.lang, it="1 documento indicizzato con successo!", en="1 document indexed successfully!")
            if n == 1
            else tr(self.lang, it=f"{n} documenti indicizzati con successo!", en=f"{n} documents indexed successfully!")
        )
        tooltip(msg, parent=self)

    def _on_index_err(self, err: str) -> None:
        self._worker = None
        if self._closing:
            return
        self._set_indexing_state(False)
        showWarning(tr(self.lang, it=f"Errore durante l'indicizzazione:\n{err}", en=f"Indexing error:\n{err}"), title="ClinSym", parent=self)

    def _detach_worker(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            for sig_name, slot in (
                ("progress", self._on_index_progress),
                ("finished_ok", self._on_index_done),
                ("failed", self._on_index_err),
            ):
                try:
                    getattr(self._worker, sig_name).disconnect(slot)
                except Exception:
                    pass
            self._worker = None

    def done(self, result: int) -> None:
        self._closing = True
        self._detach_worker()
        super().done(result)


def open_sources_dialog(parent: Any = None) -> None:
    dlg = SourcesDialog(parent=parent)
    exec_dialog(dlg)
