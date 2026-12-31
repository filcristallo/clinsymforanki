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

from ..core.document_parser import MAX_DOCUMENT_BYTES, ParsingCancelledError
from ..core.i18n import is_singular, normalize_lang, tr
from ..core.llm_client import LLMClient, LLMRequestCancelledError
from ..core.logging_utils import log_exception
from ..core.rag_engine import LocalRAGEngine
from ..core.storage import load_settings, update_settings
from . import SERVICES, get_services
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
    set_plain_text_format,
)


class _IndexWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_ok = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, file_paths: list[str], rag: LocalRAGEngine, settings: dict[str, Any], lang: str = "en") -> None:
        super().__init__()
        self.file_paths = list(file_paths)
        self.rag = rag
        self.settings = dict(settings)
        self.lang = normalize_lang(lang)
        self._stop_event = threading.Event()
        self._llm_lock = threading.Lock()
        self._llm: LLMClient | None = None
        self.indexed_hashes: list[str] = []

    def _attach_llm(self, probe: LLMClient) -> bool:
        with self._llm_lock:
            if self._stop_event.is_set():
                close_now = True
            else:
                self._llm = probe
                close_now = False
        if close_now:
            try:
                probe.close()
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
        probe: LLMClient | None = None
        try:
            probe = LLMClient()
            if not self._attach_llm(probe):
                probe = None
                return
            probe.configure_from_settings(self.settings)
            if self._stop_event.is_set():
                return
            st = probe.check_status(timeout=2.5, stop_event=self._stop_event)
            if self._stop_event.is_set():
                return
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
                            es=f"El archivo «{p.name}» supera el tamaño máximo admitido ({max_mb} MB).",
                            fr=f"Le fichier « {p.name} » dépasse la taille maximale prise en charge ({max_mb} Mo).",
                            de=f"Die Datei «{p.name}» überschreitet die maximal unterstützte Größe ({max_mb} MB).",
                        )
                    )
                raw = p.read_bytes()

                def _cb(frac: float, msg: str, idx: int = i) -> None:
                    if not self._stop_event.is_set():
                        overall = int(((idx + frac) / total) * 100)
                        self.progress.emit(min(100, max(0, overall)), msg)

                meta = self.rag.index_file(
                    p.name,
                    raw,
                    embed_model=embed_model,
                    status_callback=_cb,
                    stop_event=self._stop_event,
                    lang=self.lang,
                )
                h_str = str(meta["doc_hash"])
                indexed_hashes.append(h_str)
                self.indexed_hashes.append(h_str)
            if not self._stop_event.is_set():
                self.finished_ok.emit(indexed_hashes)
        except (ParsingCancelledError, LLMRequestCancelledError):
            return
        except Exception as exc:
            if not self._stop_event.is_set():
                self.failed.emit(str(exc))
        finally:
            with self._llm_lock:
                self._llm = None
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass
            if hasattr(self.rag, "llm") and hasattr(self.rag.llm, "_session"):
                try:
                    self.rag.llm._session.close_current_thread_session()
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

        self.setWindowTitle(
            tr(
                self.lang,
                it="ClinSym — Fonti Locali (RAG)",
                en="ClinSym — Local Sources (RAG)",
                es="ClinSym — Fuentes Locales (RAG)",
                fr="ClinSym — Sources Locales (RAG)",
                de="ClinSym — Lokale Quellen (RAG)",
            )
        )
        icon = load_clinsym_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        self.setMinimumSize(640, 480)
        clamp_dialog_to_screen(self, int(round(760 * self._sf)), int(round(560 * self._sf)))
        self.setStyleSheet(get_scoped_dialog_stylesheet(self.dark, self.ui_scale))

        root = QVBoxLayout(self)

        title = QLabel(
            tr(
                self.lang,
                it="Libreria Documenti Clinici Locali (PDF, DOCX, MD, TXT)",
                en="Local Clinical Documents Library (PDF, DOCX, MD, TXT)",
                es="Biblioteca de Documentos Clínicos Locales (PDF, DOCX, MD, TXT)",
                fr="Bibliothèque de Documents Cliniques Locaux (PDF, DOCX, MD, TXT)",
                de="Lokale klinische Dokumentenbibliothek (PDF, DOCX, MD, TXT)",
            )
        )
        title.setStyleSheet(f"font-size: {max(14, int(round(15 * self._sf)))}px; font-weight: 800;")
        set_expanding_label(title)
        root.addWidget(title)

        desc = QLabel(
            tr(
                self.lang,
                it=(
                    "Carica sbobine, dispense, libri o linee guida locali. I documenti selezionati verranno consultati automaticamente insieme alle tue flashcard Anki durante la generazione dei quesiti. "
                    "Con chiave Gemini attiva, il testo integrale estratto viene inviato a Google Gemini Embeddings per l'indicizzazione semantica: non caricare documenti contenenti dati identificativi di pazienti reali (PHI/PII)."
                ),
                en=(
                    "Upload local notes, textbooks, or guidelines. Checked documents are queried alongside your Anki flashcards when generating clinical questions. "
                    "With a Gemini API key configured, the full extracted text is sent to Google Gemini Embeddings for semantic indexing: never upload documents containing real patient-identifying data (PHI/PII)."
                ),
                es=(
                    "Sube apuntes, libros o guías clínicas locales. Los documentos activados se consultan junto con tus tarjetas Anki al generar preguntas. "
                    "Con una clave de Gemini configurada, el texto íntegro extraído se envía a Google Gemini Embeddings para la indexación semántica: no subas documentos con datos identificativos de pacientes reales (PHI/PII)."
                ),
                fr=(
                    "Importez vos cours, manuels ou recommandations locales. Les documents cochés sont consultés avec vos cartes Anki lors de la génération. "
                    "Avec une clé API Gemini configurée, le texte intégral extrait est envoyé à Google Gemini Embeddings pour l'indexation sémantique : ne téléversez jamais de documents contenant des données identifiant des patients réels (PHI/PII)."
                ),
                de=(
                    "Lade eigene Skripte, Lehrbücher oder Leitlinien hoch. Aktivierte Dokumente werden zusammen mit deinen Anki-Karten abgefragt. "
                    "Mit konfiguriertem Gemini-API-Schlüssel wird der vollständige extrahierte Text zur semantischen Indexierung an Google Gemini Embeddings gesendet: lade niemals Dokumente mit identifizierbaren echten Patientendaten (PHI/PII) hoch."
                ),
            )
        )
        set_expanding_label(desc)
        desc.setProperty("muted", "true")
        root.addWidget(desc)

        top_bar = QHBoxLayout()
        self.btn_upload = QPushButton(
            qt_text(
                tr(
                    self.lang,
                    it="Carica documenti (PDF, DOCX, MD, TXT)",
                    en="Upload documents (PDF, DOCX, MD, TXT)",
                    es="Subir documentos (PDF, DOCX, MD, TXT)",
                    fr="Importer des documents (PDF, DOCX, MD, TXT)",
                    de="Dokumente hochladen (PDF, DOCX, MD, TXT)",
                )
            )
        )
        self.btn_upload.setProperty("primary", "true")
        self.btn_upload.setMinimumHeight(self._ctrl_h)
        self.btn_upload.clicked.connect(self._on_upload)

        self.btn_all = QPushButton(qt_text(tr(self.lang, it="Attiva tutti", en="Enable all", es="Activar todos", fr="Tout activer", de="Alle aktivieren")))
        self.btn_all.setMinimumHeight(self._ctrl_h)
        self.btn_all.clicked.connect(lambda: self._toggle_all(True))
        self.btn_none = QPushButton(qt_text(tr(self.lang, it="Disattiva tutti", en="Disable all", es="Desactivar todos", fr="Tout désactiver", de="Alle deaktivieren")))
        self.btn_none.setMinimumHeight(self._ctrl_h)
        self.btn_none.clicked.connect(lambda: self._toggle_all(False))
        if self._sf >= 1.15:
            top_bar.addWidget(self.btn_upload, 1)
            root.addLayout(top_bar)
            toggle_bar = QHBoxLayout()
            toggle_bar.addStretch(1)
            toggle_bar.addWidget(self.btn_all)
            toggle_bar.addWidget(self.btn_none)
            root.addLayout(toggle_bar)
        else:
            top_bar.addWidget(self.btn_upload)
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

        g_list = QGroupBox(qt_text(tr(self.lang, it="Documenti indicizzati", en="Indexed documents", es="Documentos indexados", fr="Documents indexés", de="Indexierte Dokumente")))
        gl_lay = QVBoxLayout(g_list)
        self.list_docs = QListWidget()
        configure_list_widget(self.list_docs)
        gl_lay.addWidget(self.list_docs)
        root.addWidget(g_list, 1)

        foot = QHBoxLayout()
        self.btn_close = QPushButton(qt_text(tr(self.lang, it="Chiudi", en="Close", es="Cerrar", fr="Fermer", de="Schließen")))
        self.btn_close.setMinimumHeight(self._ctrl_h)
        self.btn_close.clicked.connect(self.accept)
        foot.addStretch(1)
        foot.addWidget(self.btn_close)
        root.addLayout(foot)

        self._reload_list()

    def _update_row_size_hints(self) -> None:
        dlg_lay = self.layout() if hasattr(self, "layout") else None
        if dlg_lay is not None:
            dlg_lay.activate()
        vp = self.list_docs.viewport() if hasattr(self.list_docs, "viewport") else self.list_docs
        vp_w = vp.width() if hasattr(vp, "width") else 0
        target_w = max(320, vp_w - 8) if vp_w > 120 else 440
        min_floor = max(int(round(72 * self._sf)), self._ctrl_h + int(round(34 * self._sf)))
        changed = False
        for i in range(self.list_docs.count()):
            item = self.list_docs.item(i)
            if item is None:
                continue
            row_w = self.list_docs.itemWidget(item)
            if row_w is None:
                continue
            new_sz = QSize(0, compute_list_row_height(row_w, target_w, min_floor))
            if item.sizeHint() != new_sz:
                item.setSizeHint(new_sz)
                changed = True
        if changed and hasattr(self.list_docs, "doItemsLayout"):
            self.list_docs.doItemsLayout()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._update_row_size_hints()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._update_row_size_hints()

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
            self.settings = update_settings({"active_doc_hashes": clean_active})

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
                    es="Aún no hay documentos cargados. Usa «Subir documentos» para importar apuntes, libros o guías (PDF, DOCX, MD, TXT).",
                    fr="Aucun document importé. Utilisez « Importer des documents » pour ajouter cours, manuels ou guides (PDF, DOCX, MD, TXT).",
                    de="Noch keine Dokumente hochgeladen. Nutze «Dokumente hochladen» für Skripte, Bücher oder Leitlinien (PDF, DOCX, MD, TXT).",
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

            raw_fn = str(d.get("filename") or "Document")
            chk = QCheckBox()
            chk.setChecked(dh in clean_active)
            chk.setAccessibleName(
                f"{tr(self.lang, it='Attiva documento', en='Enable document', es='Activar documento', fr='Activer le document', de='Dokument aktivieren')}: {raw_fn}"
            )
            chk.toggled.connect(lambda checked, h=dh: self._on_doc_toggled(h, checked))
            row_l.addWidget(chk)

            ch_cnt = len(d.get("chapters") or [])
            tot_pages = int(d.get("total_pages", 1) or 1)
            num_chunks = int(d.get("num_chunks", 1) or 1)
            is_vec = int(d.get("embed_dim", 0) or 0) > 0
            emb_tag = (
                tr(self.lang, it="Ricerca semantica (Gemini)", en="Semantic search (Gemini)", es="Búsqueda semántica (Gemini)", fr="Recherche sémantique (Gemini)", de="Semantische Suche (Gemini)")
                if is_vec
                else tr(self.lang, it="Parole chiave (offline)", en="Keyword search (offline)", es="Palabras clave (sin conexión)", fr="Mots-clés (hors ligne)", de="Stichwortsuche (offline)")
            )
            fname_safe = html.escape(str(d.get("filename") or "Document"))
            sz_safe = html.escape(str(d.get("cache_size_human") or ""))
            sub_px = max(11, int(round(11.5 * self._sf)))
            pg_w = tr(self.lang, it="pag.", en="p.", es="pág.", fr="p.", de="S.")
            sec_w = (
                tr(self.lang, it="sezione", en="section", es="sección", fr="section", de="Abschnitt")
                if is_singular(self.lang, num_chunks)
                else tr(self.lang, it="sezioni", en="sections", es="secciones", fr="sections", de="Abschnitte")
            )
            cap_w = (
                tr(self.lang, it="capitolo", en="chapter", es="capítulo", fr="chapitre", de="Kapitel")
                if is_singular(self.lang, ch_cnt)
                else tr(self.lang, it="capitoli", en="chapters", es="capítulos", fr="chapitres", de="Kapitel")
            )
            lbl = QLabel(
                f"<b>{fname_safe}</b><br>"
                f"<span style='font-size:{sub_px}px;color:{muted_hex};'>{tot_pages} {pg_w} • "
                f"{num_chunks} {sec_w} • {ch_cnt} {cap_w} • {emb_tag} ({sz_safe})</span>"
            )
            set_expanding_label(lbl)
            base_tip = tr(
                self.lang,
                it="Parole chiave (BM25): indice testuale locale pronto anche offline.\nRicerca semantica (Gemini): attiva configurando la tua chiave API Gemini in Impostazioni.",
                en="Keyword search (BM25): instant local offline index.\nSemantic search (Gemini): enabled automatically when a Gemini API key is configured in Settings.",
                es="Palabras clave (BM25): índice textual local disponible sin conexión.\nBúsqueda semántica (Gemini): se activa automáticamente con tu clave API en Ajustes.",
                fr="Mots-clés (BM25) : index textuel local disponible hors ligne.\nRecherche sémantique (Gemini) : activée automatiquement avec une clé API dans Paramètres.",
                de="Stichwortsuche (BM25): lokaler Offline-Textindex.\nSemantische Suche (Gemini): automatisch aktiv mit hinterlegtem Gemini-API-Schlüssel.",
            )
            fb_reason = str(d.get("embed_fallback_reason") or "").strip()
            if not is_vec and fb_reason:
                fb_lbl = tr(
                    self.lang,
                    it="Motivo fallback BM25",
                    en="BM25 fallback reason",
                    es="Motivo de reserva BM25",
                    fr="Motif du repli BM25",
                    de="Grund für BM25-Fallback",
                )
                base_tip = f"{base_tip}\n{fb_lbl}: {fb_reason}"
            lbl.setToolTip(base_tip)
            row_l.addWidget(lbl, 1)

            btn_h = self._ctrl_h
            if ch_cnt > 0:
                ch_lbl = tr(
                    self.lang,
                    it=f"Capitoli ({ch_cnt})",
                    en=f"Chapters ({ch_cnt})",
                    es=f"Capítulos ({ch_cnt})",
                    fr=f"Chapitres ({ch_cnt})",
                    de=f"Kapitel ({ch_cnt})",
                )
                btn_ch = QPushButton(qt_text(ch_lbl))
                btn_ch.setAccessibleName(f"{ch_lbl}: {raw_fn}")
                btn_ch.setMinimumHeight(btn_h)
                btn_ch.clicked.connect(lambda _c=False, doc=d: self._show_chapters(doc))
                row_l.addWidget(btn_ch)

            del_lbl = tr(self.lang, it="Elimina", en="Delete", es="Eliminar", fr="Supprimer", de="Löschen")
            btn_del = QPushButton(qt_text(del_lbl))
            btn_del.setAccessibleName(f"{del_lbl}: {raw_fn}")
            btn_del.setMinimumHeight(btn_h)
            btn_del.setProperty("danger", "true")
            btn_del.clicked.connect(lambda _c=False, h=dh, fn=str(d.get("filename") or ""): self._delete_doc(h, fn))
            row_l.addWidget(btn_del)

            vp_w = vp.width() if hasattr(vp, "width") else 0
            target_w = max(320, vp_w - 8) if vp_w > 120 else 440
            min_floor = max(int(round(72 * self._sf)), btn_h + int(round(34 * self._sf)))
            min_row_h = compute_list_row_height(row_w, target_w, min_floor)
            item.setSizeHint(QSize(0, min_row_h))
            self.list_docs.addItem(item)
            self.list_docs.setItemWidget(item, row_w)

    def _safe_update_settings(self, patch: dict[str, Any], context: str) -> bool:
        try:
            self.settings = update_settings(patch)
            return True
        except OSError as exc:
            log_exception(context, exc)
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
            return False

    def _on_doc_toggled(self, doc_hash: str, active: bool) -> None:
        cur = list(self.settings.get("active_doc_hashes") or [])
        if active and doc_hash not in cur:
            cur.append(doc_hash)
        elif not active and doc_hash in cur:
            cur = [h for h in cur if h != doc_hash]
        if not self._safe_update_settings({"active_doc_hashes": cur}, "sources_dialog._on_doc_toggled"):
            self._reload_list()
            return
        SERVICES.notify_settings_changed(ai_changed=False)

    def _toggle_all(self, enable: bool) -> None:
        if self._indexing:
            return
        svc = get_services()
        assert svc.rag
        docs = svc.rag.list_cached_documents()
        new_active = [str(d["doc_hash"]) for d in docs] if enable else []
        if not self._safe_update_settings({"active_doc_hashes": new_active}, "sources_dialog._toggle_all"):
            self._reload_list()
            return
        SERVICES.notify_settings_changed(ai_changed=False)
        self._reload_list()

    def _show_chapters(self, doc: dict[str, Any]) -> None:
        pg_w = tr(self.lang, it="Pag.", en="p.", es="Pág.", fr="p.", de="S.")
        lines = [f"{pg_w} {c['page']} — {c['title']}" for c in (doc.get("chapters") or [])[:40]]
        doc_name = str(doc.get("filename") or tr(self.lang, it="Documento", en="Document", es="Documento", fr="Document", de="Dokument"))
        showInfo(
            "\n".join(lines) or tr(self.lang, it="Nessun capitolo rilevato.", en="No chapters detected.", es="No se detectaron capítulos.", fr="Aucun chapitre détecté.", de="Keine Kapitel erkannt."),
            title=tr(
                self.lang,
                it=f"ClinSym — Capitoli di {doc_name}",
                en=f"ClinSym — Chapters of {doc_name}",
                es=f"ClinSym — Capítulos de {doc_name}",
                fr=f"ClinSym — Chapitres de {doc_name}",
                de=f"ClinSym — Kapitel von {doc_name}",
            ),
            parent=self,
        )

    def _delete_doc(self, doc_hash: str, filename: str) -> None:
        if self._indexing:
            return
        if not askUser(
            tr(
                self.lang,
                it=f"Vuoi rimuovere il documento «{filename}» dalla libreria locale?",
                en=f"Remove «{filename}» from the local library?",
                es=f"¿Eliminar el documento «{filename}» de la biblioteca local?",
                fr=f"Supprimer le document « {filename} » de la bibliothèque locale ?",
                de=f"Das Dokument «{filename}» aus der lokalen Bibliothek entfernen?",
            ),
            parent=self,
            title="ClinSym",
        ):
            return
        svc = get_services()
        assert svc.rag
        svc.rag.delete_cached_document(doc_hash)
        cur = [h for h in (self.settings.get("active_doc_hashes") or []) if h != doc_hash]
        if self._safe_update_settings({"active_doc_hashes": cur}, "sources_dialog._delete_doc"):
            SERVICES.notify_settings_changed(ai_changed=False)
        self._reload_list()
        tooltip(
            tr(
                self.lang,
                it=f"Documento rimosso: {filename}",
                en=f"Document removed: {filename}",
                es=f"Documento eliminado: {filename}",
                fr=f"Document supprimé : {filename}",
                de=f"Dokument entfernt: {filename}",
            ),
            parent=self,
        )

    def _on_upload(self) -> None:
        if self._indexing:
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr(
                self.lang,
                it="Seleziona documenti clinici (PDF, DOCX, MD, TXT)",
                en="Select clinical documents (PDF, DOCX, MD, TXT)",
                es="Selecciona documentos clínicos (PDF, DOCX, MD, TXT)",
                fr="Sélectionnez des documents cliniques (PDF, DOCX, MD, TXT)",
                de="Klinische Dokumente auswählen (PDF, DOCX, MD, TXT)",
            ),
            "",
            tr(
                self.lang,
                it="Documenti Clinici (*.pdf *.docx *.md *.txt);;Tutti i file (*.*)",
                en="Clinical Documents (*.pdf *.docx *.md *.txt);;All files (*.*)",
                es="Documentos clínicos (*.pdf *.docx *.md *.txt);;Todos los archivos (*.*)",
                fr="Documents cliniques (*.pdf *.docx *.md *.txt);;Tous les fichiers (*.*)",
                de="Klinische Dokumente (*.pdf *.docx *.md *.txt);;Alle Dateien (*.*)",
            ),
        )
        if not paths:
            return
        svc = get_services()
        assert svc.rag
        self.progress_bar.setValue(0)
        self.lbl_prog.setText(
            tr(
                self.lang,
                it="Avvio indicizzazione...",
                en="Starting indexing...",
                es="Iniciando indexación...",
                fr="Démarrage de l'indexation...",
                de="Indexierung wird gestartet...",
            )
        )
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
        saved_ok = self._safe_update_settings({"active_doc_hashes": cur}, "sources_dialog._on_index_done")
        self._reload_list()
        if saved_ok:
            SERVICES.notify_settings_changed(ai_changed=False)
        n = len(new_hashes)
        msg = (
            tr(
                self.lang,
                it="1 documento indicizzato con successo!",
                en="1 document indexed successfully!",
                es="¡1 documento indexado correctamente!",
                fr="1 document indexé avec succès !",
                de="1 Dokument erfolgreich indexiert!",
            )
            if n == 1
            else tr(
                self.lang,
                it=f"{n} documenti indicizzati con successo!",
                en=f"{n} documents indexed successfully!",
                es=f"¡{n} documentos indexados correctamente!",
                fr=f"{n} documents indexés avec succès !",
                de=f"{n} Dokumente erfolgreich indexiert!",
            )
        )
        tooltip(msg, parent=self)

    def _on_index_err(self, err: str) -> None:
        partial_hashes = list(getattr(self._worker, "indexed_hashes", []) or [])
        self._worker = None
        if self._closing:
            return
        self._set_indexing_state(False)
        if partial_hashes:
            cur = list(self.settings.get("active_doc_hashes") or [])
            changed = False
            for h in partial_hashes:
                if h not in cur:
                    cur.append(h)
                    changed = True
            if changed:
                if self._safe_update_settings({"active_doc_hashes": cur}, "sources_dialog._on_index_err"):
                    SERVICES.notify_settings_changed(ai_changed=False)
            else:
                SERVICES.notify_settings_changed(ai_changed=False)
        self._reload_list()
        showWarning(
            tr(
                self.lang,
                it=f"Errore durante l'indicizzazione:\n{err}",
                en=f"Indexing error:\n{err}",
                es=f"Error durante la indexación:\n{err}",
                fr=f"Erreur lors de l'indexation :\n{err}",
                de=f"Fehler bei der Indexierung:\n{err}",
            ),
            title="ClinSym",
            parent=self,
        )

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
