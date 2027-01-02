"""
Hybrid Local RAG Engine for ClinSym for Anki (Zero external dependencies):
- Overlapping medical text chunking with exact page & chapter tracking
- Persistent on-disk SQLite FTS5 BM25 index (`rag_fts5.sqlite3`, stdlib `sqlite3` with Unicode diacritic folding)
- Pure-Python float32 binary embedding storage (`embeddings.bin` via `array('f')`) — NO `numpy` required
- Reciprocal Rank Fusion (RRF) combining SQLite FTS5 BM25 ranking + Google Gemini dense cosine ranking
- In-memory TTL/LRU query embedding cache to eliminate redundant `embedContent` API calls
- Graceful FTS5/BM25-only fallback when offline or without semantic embeddings
- Strict `doc_hash` path-traversal validation, thread-safe locking, and atomic writes.
"""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import operator
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
import time
from typing import Any, Callable, Iterator, Optional, Sequence
import unicodedata

from .document_parser import ParsedDocument, ParsingCancelledError, compute_bytes_hash, parse_document
from .http_client import redact_secrets
from .i18n import DEFAULT_LANGUAGE, tr
from .llm_client import LLMClient, LLMRequestCancelledError
from .logging_utils import log_exception
from .storage import (
    RAG_CACHE_DIR,
    atomic_write_bytes,
    atomic_write_text,
    format_bytes_human,
    get_directory_size_bytes,
    path_is_relative_to as _path_is_relative_to,
)


_DOC_HASH_RE = re.compile(r"^[0-9a-fA-F]{16,64}$")

_FTS_PATH_LOCKS_GUARD = threading.Lock()
_FTS_PATH_LOCKS: dict[str, threading.RLock] = {}
_FTS_WAL_INITIALIZED: set[str] = set()


def _get_fts_path_lock(db_path: Path) -> threading.RLock:
    key = str(db_path.resolve())
    with _FTS_PATH_LOCKS_GUARD:
        lk = _FTS_PATH_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _FTS_PATH_LOCKS[key] = lk
        return lk


def _is_sqlite_corruption_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    return any(tok in low for tok in ("malformed", "corrupt", "not a database", "file is encrypted"))

STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "a", "da", "in",
    "con", "su", "per", "tra", "fra", "del", "dello", "della", "dei", "degli", "delle",
    "al", "allo", "alla", "ai", "agli", "alle", "dal", "dallo", "dalla", "dai", "dagli",
    "dalle", "nel", "nello", "nella", "nei", "nelle", "sul", "sullo", "sulla",
    "sui", "sugli", "sulle", "che", "chi", "cui", "non", "più", "ma", "ed", "od", "se",
    "come", "anche", "sono", "è", "ha", "hanno", "essere", "può", "possono", "questo",
    "questa", "questi", "queste", "quello", "quella", "molto", "quindi", "oppure", "ovvero",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have",
}


@dataclass
class DocumentChunk:
    chunk_id: str
    doc_hash: str
    source_file: str
    page_start: int
    page_end: int
    chapter_hint: str
    text: str


_CLINICAL_COMPOUND_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"[a-z]{1,8}-(?:\d+[a-z0-9]*|[a-z]\d+)"
    r"|(?:k|na|h|ca|mg|fe|cu|zn)\d*\+"
    r"|(?:cl|hco3|oh|no3|po4)\d*-"
    r"|cd\d+\+?"
    r")(?![a-z0-9])"
)
_CLINICAL_SUBTYPE_RE = re.compile(
    r"(?<![a-z0-9])("
    r"epatit\w*|hepatit\w*|vitamin\w*|tipo|type|classe|class|grado|grade|"
    r"stadio|stage|fattor\w*|factor\w*|grupp\w*|group\w*"
    r")\s+([a-z0-9])(?![a-z0-9])"
)
_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?:^|[\s(\[/])(?:pag|pagg|pp?|es|vs|fig|tab|cap|dr|prof|ca|max|min|approx|al|art|vol|nr|n|ecc|etc|[a-z](?:\.[a-z])+)$",
    re.IGNORECASE,
)


def _fold_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _tokenize_medical(text: str) -> list[str]:
    folded = _fold_diacritics(text).lower()
    preserved: list[str] = []
    for m in _CLINICAL_COMPOUND_RE.finditer(folded):
        preserved.append(m.group(0))
    for m in _CLINICAL_SUBTYPE_RE.finditer(folded):
        preserved.append(f"{m.group(1)} {m.group(2)}")
    tokens = [t for t in re.findall(r"[^\W_]{2,}", folded, flags=re.UNICODE) if t not in STOPWORDS]
    return preserved + tokens


def _select_query_tokens(query: str, max_tokens: int = 32) -> list[str]:
    toks = list(dict.fromkeys(_tokenize_medical(query)))
    if len(toks) <= max_tokens:
        return toks
    tail_keep = min(8, max_tokens // 4)
    head_keep = max_tokens - tail_keep
    return toks[:head_keep] + toks[-tail_keep:]


def _norm_heading_key(text: str) -> str:
    stripped = re.sub(r"^[#*\s]+", "", str(text or "")).strip(" #*")
    return re.sub(r"\s+", " ", stripped).lower()


def _is_pipe_table(para: str) -> bool:
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    if len(lines) < 2 or " | " not in lines[0]:
        return False
    pipe_lines = sum(1 for ln in lines if " | " in ln)
    return pipe_lines >= 2


def _split_table_with_header(para: str, chunk_size: int) -> list[str]:
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    if len(lines) < 2:
        return [para]
    header = lines[0]
    out: list[str] = []
    cur_rows = [header]
    cur_len = len(header)
    for row in lines[1:]:
        add_len = len(row) + 1
        if len(cur_rows) > 1 and cur_len + add_len > chunk_size:
            out.append("\n".join(cur_rows))
            cur_rows = [header, row]
            cur_len = len(header) + 1 + len(row)
        else:
            cur_rows.append(row)
            cur_len += add_len
    if len(cur_rows) > 1 or not out:
        out.append("\n".join(cur_rows))
    return out


def _split_sentences_medical(para: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?]\s+", para):
        punct = para[m.start()]
        if punct == ".":
            before = para[start : m.start()]
            if _ABBREV_BEFORE_DOT_RE.search(before):
                continue
        seg = para[start : m.start() + 1].strip()
        if seg:
            sentences.append(seg)
        start = m.end()
    tail = para[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [para]


def _is_toc_or_noise_chunk(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 90:
        return True
    dotted_lines = len(re.findall(r"\.{4,}\s*\d+", stripped))
    total_lines = max(len(stripped.splitlines()), 1)
    return dotted_lines >= 3 and (dotted_lines / total_lines) > 0.35


def chunk_parsed_document(
    doc: ParsedDocument,
    chunk_size: int = 1250,
    chunk_overlap: int = 230,
    lang: str = "en",
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    default_general = tr(lang, it="Sezione Generale", en="General Section", es="Sección General", fr="Section Générale", de="Allgemeiner Abschnitt")
    default_clinical = tr(lang, it="Sezione Clinica", en="Clinical Section", es="Sección Clínica", fr="Section Clinique", de="Klinischer Abschnitt")
    default_full_doc = tr(lang, it="Documento Completo", en="Full Document", es="Documento Completo", fr="Document Complet", de="Gesamtdokument")
    current_chapter = default_general
    para_units: list[tuple[int, str, str]] = []

    for page in doc.pages:
        heading_map = {_norm_heading_key(h): h for h in (page.headings or []) if _norm_heading_key(h)}
        if not page.text:
            if page.headings:
                current_chapter = page.headings[0]
            continue

        raw_paras = [p.strip() for p in page.text.split("\n\n") if p.strip()]
        # Split paragraphs that contain an inline heading line so chapter transitions stay exact
        expanded_paras: list[str] = []
        matched_any_heading = False
        for para in raw_paras:
            if not heading_map or "\n" not in para or _is_pipe_table(para):
                if heading_map and _norm_heading_key(para) in heading_map:
                    matched_any_heading = True
                expanded_paras.append(para)
                continue
            buf_ln: list[str] = []
            for ln in para.splitlines():
                if _norm_heading_key(ln) in heading_map:
                    matched_any_heading = True
                    if buf_ln:
                        expanded_paras.append("\n".join(buf_ln).strip())
                        buf_ln = []
                    expanded_paras.append(ln.strip())
                else:
                    buf_ln.append(ln)
            if buf_ln:
                expanded_paras.append("\n".join(buf_ln).strip())

        if page.headings and not matched_any_heading:
            current_chapter = page.headings[0]

        for para in expanded_paras:
            if not para:
                continue
            p_key = _norm_heading_key(para)
            if p_key in heading_map:
                current_chapter = heading_map[p_key]
            else:
                first_ln = para.splitlines()[0].strip()
                f_key = _norm_heading_key(first_ln)
                if f_key in heading_map:
                    current_chapter = heading_map[f_key]

            if len(para) <= chunk_size:
                para_units.append((page.page_num, current_chapter, para))
            elif _is_pipe_table(para):
                for tbl_chunk in _split_table_with_header(para, chunk_size):
                    para_units.append((page.page_num, current_chapter, tbl_chunk))
            else:
                sentences = _split_sentences_medical(para)
                sub_buf = ""
                for sent in sentences:
                    if len(sub_buf) + len(sent) + 1 <= chunk_size:
                        sub_buf = f"{sub_buf} {sent}".strip() if sub_buf else sent
                    else:
                        if sub_buf:
                            para_units.append((page.page_num, current_chapter, sub_buf))
                        step = max(1, chunk_size - chunk_overlap)
                        while len(sent) > chunk_size:
                            para_units.append((page.page_num, current_chapter, sent[:chunk_size]))
                            sent = sent[step:]
                        sub_buf = sent
                if sub_buf:
                    para_units.append((page.page_num, current_chapter, sub_buf))

    buf_texts: list[str] = []
    buf_pages: list[int] = []
    buf_chapters: list[str] = []
    buf_len = 0
    chunk_counter = 0

    def flush_buffer() -> None:
        nonlocal chunk_counter
        if not buf_texts:
            return
        combined = "\n\n".join(buf_texts).strip()
        if not _is_toc_or_noise_chunk(combined):
            chunk_counter += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.file_hash[:10]}_c{chunk_counter:04d}",
                    doc_hash=doc.file_hash,
                    source_file=doc.filename,
                    page_start=min(buf_pages),
                    page_end=max(buf_pages),
                    chapter_hint=buf_chapters[-1] if buf_chapters else default_clinical,
                    text=combined,
                )
            )

    for p_num, chap, p_text in para_units:
        if buf_texts and buf_chapters and chap != buf_chapters[-1]:
            flush_buffer()
            buf_texts, buf_pages, buf_chapters, buf_len = [], [], [], 0

        added_len = len(p_text) + (2 if buf_texts else 0)
        if buf_texts and (buf_len + added_len > chunk_size):
            flush_buffer()
            if _is_pipe_table(p_text):
                buf_texts, buf_pages, buf_chapters, buf_len = [], [], [], 0
            else:
                ov_t: list[str] = []
                ov_p: list[int] = []
                ov_c: list[str] = []
                ov_len = 0
                for prev_t, prev_p, prev_c in zip(reversed(buf_texts), reversed(buf_pages), reversed(buf_chapters)):
                    if ov_len + len(prev_t) <= chunk_overlap:
                        ov_t.insert(0, prev_t)
                        ov_p.insert(0, prev_p)
                        ov_c.insert(0, prev_c)
                        ov_len += len(prev_t) + 2
                    else:
                        if not ov_t and chunk_overlap > 0:
                            tail = prev_t[-chunk_overlap:].strip()
                            sp = tail.find(" ")
                            if 0 < sp < 40:
                                tail = tail[sp + 1 :]
                            if tail:
                                ov_t.append(tail)
                                ov_p.append(prev_p)
                                ov_c.append(prev_c)
                                ov_len = len(tail)
                        break
                buf_texts, buf_pages, buf_chapters, buf_len = ov_t, ov_p, ov_c, ov_len

        buf_texts.append(p_text)
        buf_pages.append(p_num)
        buf_chapters.append(chap)
        buf_len += len(p_text) + 2

    flush_buffer()

    if not chunks and doc.pages:
        all_txt = "\n\n".join(p.text for p in doc.pages if p.text).strip()
        if all_txt:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.file_hash[:10]}_c0001",
                    doc_hash=doc.file_hash,
                    source_file=doc.filename,
                    page_start=1,
                    page_end=doc.total_pages,
                    chapter_hint=doc.chapters[0]["title"] if doc.chapters else default_full_doc,
                    text=all_txt[:chunk_size],
                )
            )
    return chunks


def _harden_path_mode(path: Path, mode: int) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


class _FlatEmbeddings:
    """Compact float32 embedding matrix backed by a single flat `array('f')` + zero-copy `memoryview` slices."""

    __slots__ = ("_flat", "count", "dim", "_mv")

    def __init__(self, flat: array, count: int, dim: int) -> None:
        self._flat = flat
        self.count = int(count)
        self.dim = int(dim)
        self._mv = memoryview(self._flat)

    @classmethod
    def from_vectors(cls, vectors: Any) -> "_FlatEmbeddings | list[Any]":
        if isinstance(vectors, cls):
            return vectors
        if not vectors:
            return []
        dim = len(vectors[0])
        if dim <= 0:
            return []
        flat = array("f")
        cnt = 0
        for row in vectors:
            flat.extend(float(x) for x in row[:dim])
            cnt += 1
        return cls(flat, cnt, dim)

    def __len__(self) -> int:
        return self.count

    def __bool__(self) -> bool:
        return self.count > 0 and self.dim > 0

    def __getitem__(self, idx: int) -> memoryview:
        if idx < 0:
            idx += self.count
        if idx < 0 or idx >= self.count:
            raise IndexError(idx)
        start = idx * self.dim
        return self._mv[start : start + self.dim]

    def __iter__(self) -> Iterator[memoryview]:
        for i in range(self.count):
            yield self[i]


def _save_embeddings_bin(path: Path, vectors: Any) -> int:
    if not vectors:
        atomic_write_bytes(path, b"", mode=0o600)
        return 0
    if isinstance(vectors, _FlatEmbeddings):
        atomic_write_bytes(path, vectors._flat.tobytes(), mode=0o600)
        return vectors.dim
    dim = len(vectors[0])
    flat = array("f")
    for row in vectors:
        flat.extend(float(x) for x in row[:dim])
    atomic_write_bytes(path, flat.tobytes(), mode=0o600)
    return dim


def _load_embeddings_bin(path: Path, count: int, dim: int) -> _FlatEmbeddings | list[Any]:
    if not path.is_file() or count <= 0 or dim <= 0:
        return []
    try:
        raw = path.read_bytes()
        flat = array("f")
        flat.frombytes(raw)
        if len(flat) < count * dim:
            return []
        return _FlatEmbeddings(flat, count, dim)
    except Exception:
        return []


def _dot(a: Any, b: Any) -> float:
    if hasattr(math, "sumprod"):
        return float(math.sumprod(a, b))
    return float(sum(map(operator.mul, a, b)))


class LocalRAGEngine:
    CACHE_VERSION = "v2_pure_c1250"

    def __init__(self, llm_client: LLMClient, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else RAG_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _harden_path_mode(self.cache_dir, 0o700)
        self.llm = llm_client
        self._lock = threading.RLock()
        self._mem_store: dict[str, tuple[dict[str, Any], list[DocumentChunk], Any]] = {}
        self._query_embed_cache: dict[tuple[str, str], tuple[float, list[float]]] = {}
        self._bm25_token_cache: dict[str, tuple[Counter[str], int]] = {}
        self._fts_db_path = self.cache_dir / "rag_fts5.sqlite3"
        self._fts_lock = _get_fts_path_lock(self._fts_db_path)
        self._fts_available: bool | None = None
        self._fts_synced_docs: set[str] = set()
        self._fts_reset_gen: int = 0

    def _harden_fts_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self._fts_db_path) + suffix)
            if p.is_file():
                _harden_path_mode(p, 0o600)

    def _fts_db_key(self) -> str:
        return str(self._fts_db_path.resolve())

    def _reset_corrupt_fts_db(self) -> None:
        self._fts_synced_docs.clear()
        self._fts_reset_gen += 1
        with _FTS_PATH_LOCKS_GUARD:
            _FTS_WAL_INITIALIZED.discard(self._fts_db_key())
        for suffix in ("", "-wal", "-shm"):
            try:
                Path(str(self._fts_db_path) + suffix).unlink(missing_ok=True)
            except OSError:
                pass

    def _connect_fts(self) -> sqlite3.Connection | None:
        """Open (and initialize if needed) the persistent SQLite FTS5 BM25 index with corruption self-healing."""
        if self._fts_available is False:
            return None
        db_key = self._fts_db_key()
        for attempt in range(2):
            conn: sqlite3.Connection | None = None
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                _harden_path_mode(self.cache_dir, 0o700)
                need_init = (
                    db_key not in _FTS_WAL_INITIALIZED
                    or not self._fts_db_path.is_file()
                    or self._fts_db_path.stat().st_size == 0
                )
                conn = sqlite3.connect(str(self._fts_db_path), timeout=10.0)
                self._harden_fts_files()
                conn.execute("PRAGMA busy_timeout=10000;")
                conn.execute("PRAGMA secure_delete=ON;")
                if need_init:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5("
                        "chunk_id UNINDEXED, doc_hash UNINDEXED, chapter_hint, text, "
                        "tokenize='unicode61 remove_diacritics 2')"
                    )
                    self._harden_fts_files()
                    with _FTS_PATH_LOCKS_GUARD:
                        _FTS_WAL_INITIALIZED.add(db_key)
                self._fts_available = True
                return conn
            except sqlite3.DatabaseError as exc:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                err_low = str(exc).lower()
                if "no such module" in err_low:
                    self._fts_available = False
                    return None
                if attempt == 0 and _is_sqlite_corruption_error(exc):
                    self._reset_corrupt_fts_db()
                    continue
                return None
            except Exception:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                return None
        return None

    def _fts_upsert_doc(self, doc_hash: str, chunks: list[DocumentChunk]) -> None:
        with self._lock, self._fts_lock:
            for attempt in range(2):
                conn = self._connect_fts()
                if conn is None:
                    return
                need_reset = False
                try:
                    with conn:
                        conn.execute("DELETE FROM rag_chunks_fts WHERE doc_hash = ?", (doc_hash,))
                        if chunks:
                            conn.executemany(
                                "INSERT INTO rag_chunks_fts (chunk_id, doc_hash, chapter_hint, text) VALUES (?, ?, ?, ?)",
                                [(c.chunk_id, doc_hash, c.chapter_hint, c.text) for c in chunks],
                            )
                    self._fts_synced_docs.add(doc_hash)
                    return
                except sqlite3.DatabaseError as exc:
                    if attempt == 0 and _is_sqlite_corruption_error(exc):
                        need_reset = True
                    else:
                        return
                except Exception:
                    return
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                # Close handle BEFORE unlinking SQLite files (required on Windows, clean on POSIX)
                if need_reset:
                    self._reset_corrupt_fts_db()

    def _fts_ensure_doc_indexed(self, doc_hash: str, chunks: list[DocumentChunk]) -> None:
        with self._lock, self._fts_lock:
            if doc_hash in self._fts_synced_docs:
                return
            for attempt in range(2):
                conn = self._connect_fts()
                if conn is None:
                    return
                need_reset = False
                try:
                    row = conn.execute("SELECT 1 FROM rag_chunks_fts WHERE doc_hash = ? LIMIT 1", (doc_hash,)).fetchone()
                    if row is not None:
                        self._fts_synced_docs.add(doc_hash)
                        return
                    break
                except sqlite3.DatabaseError as exc:
                    if attempt == 0 and _is_sqlite_corruption_error(exc):
                        need_reset = True
                    else:
                        return
                except Exception:
                    return
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if need_reset:
                    self._reset_corrupt_fts_db()
            self._fts_upsert_doc(doc_hash, chunks)

    def _fts_delete_doc(self, doc_hash: str) -> None:
        with self._lock, self._fts_lock:
            self._fts_synced_docs.discard(doc_hash)
            conn = self._connect_fts()
            if conn is None:
                return
            need_reset = False
            try:
                with conn:
                    cur = conn.execute("DELETE FROM rag_chunks_fts WHERE doc_hash = ?", (doc_hash,))
                    deleted_rows = cur.rowcount
                if deleted_rows != 0:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    conn.execute("VACUUM;")
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.DatabaseError as exc:
                if _is_sqlite_corruption_error(exc):
                    need_reset = True
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                self._harden_fts_files()
            if need_reset:
                self._reset_corrupt_fts_db()

    def _fts_search_ranked(
        self,
        doc_hashes: list[str],
        query: str,
        limit: int = 40,
    ) -> tuple[bool, list[tuple[str, float]]]:
        """
        Query SQLite FTS5 persistent BM25 index across `doc_hashes`.
        Returns `(used_fts, [(chunk_id, positive_bm25_strength), ...])` ordered best-first.
        """
        clean_hashes = [h for h in doc_hashes if _DOC_HASH_RE.fullmatch(str(h or ""))]
        tokens = _select_query_tokens(query)
        if not clean_hashes or not tokens:
            return False, []
        match_expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
        placeholders = ",".join("?" for _ in clean_hashes)
        with self._lock, self._fts_lock:
            conn = self._connect_fts()
            if conn is None:
                return False, []
            need_reset = False
            try:
                sql = (
                    "SELECT chunk_id, bm25(rag_chunks_fts, 0.0, 0.0, 2.5, 1.0) AS score "
                    f"FROM rag_chunks_fts WHERE doc_hash IN ({placeholders}) AND rag_chunks_fts MATCH ? "
                    "ORDER BY score ASC LIMIT ?"
                )
                rows = conn.execute(sql, [*clean_hashes, match_expr, int(limit)]).fetchall()
                ranked = [(str(cid), max(0.0, -float(sc))) for cid, sc in rows]
                return True, ranked
            except sqlite3.DatabaseError as exc:
                if _is_sqlite_corruption_error(exc):
                    need_reset = True
                return False, []
            except Exception:
                return False, []
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                if need_reset:
                    self._reset_corrupt_fts_db()

    def _get_query_embedding_cached(
        self,
        query: str,
        embed_model: str,
        expected_dim: int,
        stop_event: Optional[threading.Event] = None,
    ) -> list[float] | None:
        if stop_event is not None and stop_event.is_set():
            raise LLMRequestCancelledError("RAG query cancelled.")
        norm_q = " ".join(str(query or "").split()).strip().lower()[:600]
        if not norm_q:
            return None
        ckey = (str(embed_model), norm_q)
        now = time.time()
        with self._lock:
            cached = self._query_embed_cache.get(ckey)
            if cached and (now - cached[0]) < 900.0 and len(cached[1]) == expected_dim:
                # Refresh timestamp for true LRU eviction
                self._query_embed_cache[ckey] = (now, cached[1])
                return cached[1]
        try:
            emb_kw: dict[str, Any] = {"model": embed_model, "batch_size": 1, "timeout": 12.0}
            if stop_event is not None:
                emb_kw["stop_event"] = stop_event
            q_vecs = self.llm.embed_texts([query], **emb_kw)
            if q_vecs and len(q_vecs[0]) == expected_dim:
                qv = q_vecs[0]
                with self._lock:
                    if len(self._query_embed_cache) >= 64:
                        oldest_k = min(self._query_embed_cache, key=lambda k: self._query_embed_cache[k][0])
                        self._query_embed_cache.pop(oldest_k, None)
                    self._query_embed_cache[ckey] = (now, qv)
                return qv
        except (ParsingCancelledError, LLMRequestCancelledError):
            raise
        except Exception as exc:
            log_exception("rag_engine._embed_query", exc)
        return None

    @staticmethod
    def _embed_family(model_name: str) -> str:
        low = str(model_name or "").strip().lower()
        if not low or low == "bm25_only":
            return "bm25"
        if "text-embedding-004" in low:
            return "text-embedding-004"
        if low.startswith("gemini::") or "gemini-embedding" in low:
            return "gemini-embedding-001"
        return "other"

    @staticmethod
    def _validate_doc_hash(doc_hash: str) -> str:
        clean = str(doc_hash or "").strip()
        if not _DOC_HASH_RE.fullmatch(clean):
            raise ValueError(f"Invalid document hash: {clean[:32]!r}")
        return clean

    def _doc_folder(self, doc_hash: str) -> Path:
        clean = self._validate_doc_hash(doc_hash)
        folder = (self.cache_dir / f"{self.CACHE_VERSION}_{clean[:24]}").resolve()
        base = self.cache_dir.resolve()
        if not _path_is_relative_to(folder, base) or folder == base:
            raise ValueError("Document path escapes allowed cache directory.")
        return folder

    def is_cached(self, doc_hash: str) -> bool:
        try:
            clean = self._validate_doc_hash(doc_hash)
            folder = self._doc_folder(clean)
        except ValueError:
            return False
        with self._lock:
            if clean in self._mem_store:
                return True
            return (folder / "meta.json").is_file() and (folder / "chunks.json").is_file()

    def get_cache_size_info(self) -> tuple[int, str]:
        with self._lock:
            sz = get_directory_size_bytes(self.cache_dir)
            return sz, format_bytes_human(sz)

    def list_cached_documents(self) -> list[dict[str, Any]]:
        docs: list[dict[str, Any]] = []
        with self._lock:
            if not self.cache_dir.exists():
                return docs
            prefix = f"{self.CACHE_VERSION}_"
            for sub in sorted(self.cache_dir.iterdir()):
                meta_path = sub / "meta.json"
                if sub.is_dir() and sub.name.startswith(prefix) and meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if meta.get("cache_version") != self.CACHE_VERSION:
                            continue
                        dh = self._validate_doc_hash(str(meta.get("doc_hash") or ""))
                        if sub.name != f"{prefix}{dh[:24]}":
                            continue
                        f_bytes = get_directory_size_bytes(sub)
                        meta["cache_size_bytes"] = f_bytes
                        meta["cache_size_human"] = format_bytes_human(f_bytes)
                        docs.append(meta)
                    except Exception:
                        continue
            docs.sort(key=lambda d: float(d.get("indexed_at", 0) or 0), reverse=True)
            return docs

    def delete_cached_document(self, doc_hash: str) -> None:
        try:
            clean = self._validate_doc_hash(doc_hash)
            folder = self._doc_folder(clean)
        except ValueError:
            return
        with self._lock:
            removed = self._mem_store.pop(clean, None)
            if removed is not None:
                for ch in removed[1]:
                    self._bm25_token_cache.pop(ch.chunk_id, None)
            self._fts_delete_doc(clean)
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)

    def clear_local_cache(self) -> None:
        with self._lock, self._fts_lock:
            self._mem_store.clear()
            self._query_embed_cache.clear()
            self._bm25_token_cache.clear()
            self._fts_synced_docs.clear()
            self._fts_available = None
            self._fts_reset_gen += 1
            with _FTS_PATH_LOCKS_GUARD:
                _FTS_WAL_INITIALIZED.discard(self._fts_db_key())
            try:
                if self.cache_dir.exists():
                    shutil.rmtree(self.cache_dir)
            except OSError as exc:
                log_exception("rag_engine.clear_local_cache", exc)
                raise
            finally:
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    _harden_path_mode(self.cache_dir, 0o700)
                except OSError:
                    pass

    def load_document_from_cache(self, doc_hash: str) -> tuple[dict[str, Any], list[DocumentChunk], Any]:
        clean = self._validate_doc_hash(doc_hash)
        folder = self._doc_folder(clean)
        with self._lock:
            if clean in self._mem_store:
                return self._mem_store[clean]
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            raw_chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
            chunks = [DocumentChunk(**c) for c in raw_chunks if isinstance(c, dict)]
            dim = int(meta.get("embed_dim", 0) or 0)
            embeddings = _load_embeddings_bin(folder / "embeddings.bin", len(chunks), dim) if dim > 0 else []
            if len(self._mem_store) >= 8:
                oldest_k = next(iter(self._mem_store))
                self._mem_store.pop(oldest_k, None)
            self._mem_store[clean] = (meta, chunks, embeddings)
            return meta, chunks, embeddings

    def index_file(
        self,
        filename: str,
        file_bytes: bytes,
        embed_model: str = "gemini::gemini-embedding-001",
        status_callback: Optional[Callable[[float, str], None]] = None,
        stop_event: Optional[threading.Event] = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> dict[str, Any]:
        def _check_stop() -> None:
            if stop_event is not None and stop_event.is_set():
                raise ParsingCancelledError("Indexing cancelled.")

        _check_stop()
        doc_hash = compute_bytes_hash(file_bytes)
        if self.is_cached(doc_hash):
            try:
                meta, chunks, _vecs = self.load_document_from_cache(doc_hash)
                # Upgrade a previously offline BM25-only document to semantic embeddings when requested & available
                if (
                    int(meta.get("embed_dim", 0) or 0) == 0
                    and embed_model
                    and embed_model != "bm25_only"
                    and getattr(self.llm, "has_gemini_key", False)
                    and chunks
                ):
                    _check_stop()
                    topic_lbl = tr(lang, it="Argomento", en="Topic", es="Tema", fr="Sujet", de="Thema")
                    texts_up = [f"{topic_lbl}: {c.chapter_hint}\n{c.text}" if c.chapter_hint else c.text for c in chunks]
                    try:
                        up_kw: dict[str, Any] = {"model": embed_model, "batch_size": 24}
                        if stop_event is not None:
                            up_kw["stop_event"] = stop_event
                        new_vecs = self.llm.embed_texts(texts_up, **up_kw)
                        _check_stop()
                        if len(new_vecs) == len(chunks):
                            folder = self._doc_folder(doc_hash)
                            with self._lock:
                                _check_stop()
                                if (folder / "chunks.json").is_file():
                                    flat_up = _FlatEmbeddings.from_vectors(new_vecs)
                                    new_dim = _save_embeddings_bin(folder / "embeddings.bin", flat_up)
                                    meta_up = dict(meta)
                                    meta_up["embed_model"] = embed_model
                                    meta_up["embed_dim"] = new_dim
                                    meta_up["embed_fallback_reason"] = ""
                                    atomic_write_text(
                                        folder / "meta.json",
                                        json.dumps(meta_up, ensure_ascii=False, indent=2),
                                        mode=0o600,
                                    )
                                    self._mem_store[doc_hash] = (meta_up, chunks, flat_up)
                                    meta = meta_up
                    except (ParsingCancelledError, LLMRequestCancelledError):
                        raise
                    except Exception as exc:
                        log_exception("rag_engine.index_file.upgrade_embeddings", exc)
                if status_callback:
                    status_callback(
                        1.0,
                        tr(
                            lang,
                            it=f"Documento già indicizzato in cache: {filename}",
                            en=f"Document already indexed in cache: {filename}",
                            es=f"Documento ya indexado en caché: {filename}",
                            fr=f"Document déjà indexé en cache : {filename}",
                            de=f"Dokument bereits im Cache indiziert: {filename}",
                        ),
                    )
                return meta
            except (ParsingCancelledError, LLMRequestCancelledError):
                raise
            except Exception:
                # Corrupt cache entry -> delete and re-index cleanly
                self.delete_cached_document(doc_hash)

        _check_stop()
        if status_callback:
            status_callback(
                0.05,
                tr(
                    lang,
                    it=f"Lettura pagine da {filename}...",
                    en=f"Reading pages from {filename}...",
                    es=f"Leyendo páginas de {filename}...",
                    fr=f"Lecture des pages de {filename}...",
                    de=f"Lese Seiten aus {filename}...",
                ),
            )

        def _on_parse(done_p: int, tot_p: int) -> None:
            _check_stop()
            if status_callback:
                status_callback(
                    0.05 + 0.20 * (done_p / max(tot_p, 1)),
                    tr(
                        lang,
                        it=f"Estrazione {filename}: pag. {done_p}/{tot_p}...",
                        en=f"Extracting {filename}: p. {done_p}/{tot_p}...",
                        es=f"Extrayendo {filename}: pág. {done_p}/{tot_p}...",
                        fr=f"Extraction de {filename} : p. {done_p}/{tot_p}...",
                        de=f"Extrahiere {filename}: S. {done_p}/{tot_p}...",
                    ),
                )

        parsed = parse_document(filename, file_bytes, progress_callback=_on_parse, stop_event=stop_event, lang=lang)
        _check_stop()
        chunks = chunk_parsed_document(parsed, lang=lang)
        if not chunks:
            raise ValueError(
                tr(
                    lang,
                    it=f"Il file '{filename}' non contiene testo estraibile sufficiente (potrebbe essere un PDF scansionato privo di OCR).",
                    en=f"File '{filename}' does not contain enough extractable text (it may be a scanned PDF without OCR).",
                    es=f"El archivo '{filename}' no contiene suficiente texto extraíble (puede ser un PDF escaneado sin OCR).",
                    fr=f"Le fichier '{filename}' ne contient pas suffisamment de texte extractible (PDF numérisé sans OCR possible).",
                    de=f"Die Datei '{filename}' enthält nicht genügend extrahierbaren Text (möglicherweise eine gescannte PDF ohne OCR).",
                )
            )

        topic_lbl = tr(lang, it="Argomento", en="Topic", es="Tema", fr="Sujet", de="Thema")
        texts_for_embed = [f"{topic_lbl}: {c.chapter_hint}\n{c.text}" if c.chapter_hint else c.text for c in chunks]
        embeddings: list[list[float]] = []
        used_embed_model = "bm25_only"
        embed_fallback_reason = ""

        if embed_model and embed_model != "bm25_only":
            _check_stop()
            try:
                def _on_emb(done_c: int, tot_c: int) -> None:
                    _check_stop()
                    if status_callback:
                        status_callback(
                            0.28 + 0.68 * (done_c / max(tot_c, 1)),
                            tr(
                                lang,
                                it=f"Indicizzazione semantica di {filename}: sezione {done_c}/{tot_c}...",
                                en=f"Semantic indexing of {filename}: section {done_c}/{tot_c}...",
                                es=f"Indexación semántica de {filename}: sección {done_c}/{tot_c}...",
                                fr=f"Indexation sémantique de {filename} : section {done_c}/{tot_c}...",
                                de=f"Semantische Indizierung von {filename}: Abschnitt {done_c}/{tot_c}...",
                            ),
                        )

                emb_kw: dict[str, Any] = {
                    "model": embed_model,
                    "batch_size": 24,
                    "progress_callback": _on_emb,
                }
                if stop_event is not None:
                    emb_kw["stop_event"] = stop_event
                embeddings = self.llm.embed_texts(texts_for_embed, **emb_kw)
                _check_stop()
                if len(embeddings) == len(chunks):
                    used_embed_model = embed_model
                else:
                    embed_fallback_reason = f"embedding count mismatch ({len(embeddings)}/{len(chunks)})"
                    embeddings = []
            except (ParsingCancelledError, LLMRequestCancelledError):
                raise
            except Exception as exc:
                _check_stop()
                log_exception("rag_engine.index_file.embed_fallback_bm25", exc)
                secret_key = str(getattr(self.llm, "gemini_api_key", "") or "")
                embed_fallback_reason = redact_secrets(str(exc), (secret_key,) if secret_key else ())[:220]
                embeddings = []
                used_embed_model = "bm25_only"

        _check_stop()
        folder = self._doc_folder(doc_hash)
        with self._lock:
            _check_stop()
            folder.mkdir(parents=True, exist_ok=True)
            _harden_path_mode(folder, 0o700)
            flat_embeddings = _FlatEmbeddings.from_vectors(embeddings) if embeddings else []
            embed_dim = _save_embeddings_bin(folder / "embeddings.bin", flat_embeddings) if flat_embeddings else 0

            meta: dict[str, Any] = {
                "cache_version": self.CACHE_VERSION,
                "doc_hash": doc_hash,
                "filename": filename,
                "total_pages": parsed.total_pages,
                "num_chunks": len(chunks),
                "chapters": parsed.chapters,
                "embed_model": used_embed_model,
                "embed_dim": embed_dim,
                "embed_fallback_reason": embed_fallback_reason if embed_dim == 0 else "",
                "indexed_at": time.time(),
            }
            atomic_write_text(folder / "chunks.json", json.dumps([asdict(c) for c in chunks], ensure_ascii=False), mode=0o600)
            atomic_write_text(folder / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2), mode=0o600)
            if len(self._mem_store) >= 8 and doc_hash not in self._mem_store:
                oldest_k = next(iter(self._mem_store))
                self._mem_store.pop(oldest_k, None)
            self._mem_store[doc_hash] = (meta, chunks, flat_embeddings)
            self._fts_upsert_doc(doc_hash, chunks)

        if status_callback:
            mode_note = (
                tr(
                    lang,
                    it=f"ricerca semantica ({used_embed_model})",
                    en=f"semantic search ({used_embed_model})",
                    es=f"búsqueda semántica ({used_embed_model})",
                    fr=f"recherche sémantique ({used_embed_model})",
                    de=f"semantische Suche ({used_embed_model})",
                )
                if embed_dim > 0
                else tr(
                    lang,
                    it="ricerca per parole chiave",
                    en="keyword search",
                    es="búsqueda por palabras clave",
                    fr="recherche par mots-clés",
                    de="Stichwortsuche",
                )
            )
            if embed_dim == 0 and embed_fallback_reason:
                mode_note = f"{mode_note} — {embed_fallback_reason}"
            status_callback(
                1.0,
                tr(
                    lang,
                    it=f"Indicizzato {filename} ({len(chunks)} sezioni, {mode_note}).",
                    en=f"Indexed {filename} ({len(chunks)} sections, {mode_note}).",
                    es=f"Indexado {filename} ({len(chunks)} secciones, {mode_note}).",
                    fr=f"Indexé {filename} ({len(chunks)} sections, {mode_note}).",
                    de=f"Indiziert: {filename} ({len(chunks)} Abschnitte, {mode_note}).",
                ),
            )
        return meta

    @staticmethod
    def _compute_bm25_details(
        query: str,
        chunks: list[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
        token_cache: dict[str, tuple[Counter[str], int]] | None = None,
        cache_lock: threading.RLock | None = None,
    ) -> tuple[list[float], list[float], list[int], int]:
        """Return (normalized_scores, raw_scores, matched_unique_counts, unique_query_len)."""
        unique_q = _select_query_tokens(query)
        n_docs = len(chunks)
        if not unique_q or n_docs == 0:
            return [0.0] * n_docs, [0.0] * n_docs, [0] * n_docs, 0

        doc_entries: list[tuple[Counter[str], int]] = []
        df_counter: Counter[str] = Counter()
        total_dl = 0
        for ch in chunks:
            entry = None
            if token_cache is not None:
                if cache_lock is not None:
                    with cache_lock:
                        entry = token_cache.get(ch.chunk_id)
                else:
                    entry = token_cache.get(ch.chunk_id)
            if entry is None:
                toks = _tokenize_medical(f"{ch.chapter_hint} {ch.chapter_hint} {ch.text}")
                entry = (Counter(toks), len(toks))
                if token_cache is not None:
                    if cache_lock is not None:
                        with cache_lock:
                            if len(token_cache) >= 20000:
                                token_cache.clear()
                            token_cache[ch.chunk_id] = entry
                    else:
                        if len(token_cache) >= 20000:
                            token_cache.clear()
                        token_cache[ch.chunk_id] = entry
            doc_entries.append(entry)
            tf, dl = entry
            total_dl += dl
            for ut in tf.keys():
                df_counter[ut] += 1

        avgdl = total_dl / max(n_docs, 1)
        raw_scores: list[float] = [0.0] * n_docs
        matched_counts: list[int] = [0] * n_docs
        for idx, (tf, dl) in enumerate(doc_entries):
            if dl == 0:
                continue
            s = 0.0
            m_cnt = 0
            for qt in unique_q:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                m_cnt += 1
                df = df_counter.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
                s += idf * ((f * (k1 + 1.0)) / denom)
            raw_scores[idx] = s
            matched_counts[idx] = m_cnt

        max_s = max(raw_scores) if raw_scores else 0.0
        norm_scores = [s / max_s for s in raw_scores] if max_s > 0 else [0.0] * n_docs
        return norm_scores, raw_scores, matched_counts, len(unique_q)

    def retrieve_matching_chunks(
        self,
        doc_hashes: list[str],
        query: str,
        embed_model: str = "gemini::gemini-embedding-001",
        top_k: int = 4,
        strict_threshold: bool = True,
        stop_event: Optional[threading.Event] = None,
    ) -> list[DocumentChunk]:
        if stop_event is not None and stop_event.is_set():
            raise LLMRequestCancelledError("RAG retrieval cancelled.")
        all_chunks: list[DocumentChunk] = []
        chunk_vecs: list[Sequence[float] | memoryview | None] = []
        chunk_idx_by_id: dict[str, int] = {}
        valid_hashes: list[str] = []
        loaded_docs: list[tuple[str, list[DocumentChunk]]] = []
        active_fam = self._embed_family(embed_model)
        expected_dim: int | None = None
        with self._lock:
            start_reset_gen = self._fts_reset_gen

        for h in dict.fromkeys(doc_hashes):
            if not self.is_cached(h):
                continue
            try:
                meta, chunks, vecs = self.load_document_from_cache(h)
            except Exception as exc:
                log_exception("rag_engine.retrieve_matching_chunks.load_doc", exc)
                continue
            clean_h = str(meta.get("doc_hash") or h)
            valid_hashes.append(clean_h)
            loaded_docs.append((clean_h, chunks))
            self._fts_ensure_doc_indexed(clean_h, chunks)
            doc_fam = self._embed_family(str(meta.get("embed_model", "bm25_only")))
            has_matching_vecs = (
                active_fam != "bm25"
                and doc_fam == active_fam
                and bool(vecs)
                and len(vecs) == len(chunks)
            )
            if has_matching_vecs:
                dim = len(vecs[0])
                if expected_dim is None:
                    expected_dim = dim
                elif dim != expected_dim:
                    has_matching_vecs = False
            for idx_c, ch in enumerate(chunks):
                pos = len(all_chunks)
                all_chunks.append(ch)
                chunk_vecs.append(vecs[idx_c] if has_matching_vecs else None)
                chunk_idx_by_id[ch.chunk_id] = pos

        with self._lock:
            fts_reset_changed = self._fts_reset_gen != start_reset_gen
        if fts_reset_changed:
            for prev_h, prev_chunks in loaded_docs:
                self._fts_ensure_doc_indexed(prev_h, prev_chunks)

        if not all_chunks or not query.strip():
            return []

        # 1. Persistent SQLite FTS5 BM25 lexical ranking (with transparent pure-Python BM25 fallback)
        used_fts, fts_hits = self._fts_search_ranked(valid_hashes, query, limit=max(40, top_k * 10))
        lex_rank: dict[int, int] = {}
        lex_strength: dict[int, float] = {}
        unique_q = _select_query_tokens(query)
        n_uq = len(unique_q)

        if used_fts:
            for r_pos, (cid, strength) in enumerate(fts_hits, start=1):
                c_idx = chunk_idx_by_id.get(cid)
                if c_idx is not None:
                    lex_rank[c_idx] = r_pos
                    lex_strength[c_idx] = strength
        else:
            _bm25_norm, bm25_raw, _matched_cnt, _n = self._compute_bm25_details(
                query, all_chunks, token_cache=self._bm25_token_cache, cache_lock=self._lock
            )
            lex_sorted = [i for i in sorted(range(len(all_chunks)), key=lambda k: bm25_raw[k], reverse=True) if bm25_raw[i] > 0.0]
            for r_pos, c_idx in enumerate(lex_sorted, start=1):
                lex_rank[c_idx] = r_pos
                lex_strength[c_idx] = bm25_raw[c_idx]

        # 2. Cached Gemini dense semantic embedding ranking (per-chunk eligible)
        dense_scores: list[float | None] = [None] * len(all_chunks)
        sem_rank: dict[int, int] = {}
        if expected_dim and any(v is not None for v in chunk_vecs):
            qv = self._get_query_embedding_cached(query, embed_model, expected_dim, stop_event=stop_event)
            if qv is not None:
                sem_pairs: list[tuple[float, int]] = []
                for i, cv in enumerate(chunk_vecs):
                    if cv is not None:
                        sc = _dot(cv, qv)
                        dense_scores[i] = sc
                        sem_pairs.append((sc, i))
                sem_pairs.sort(key=lambda x: x[0], reverse=True)
                for r_pos, (_sc, c_idx) in enumerate(sem_pairs, start=1):
                    sem_rank[c_idx] = r_pos

        # 3. Reciprocal Rank Fusion (RRF: k = 60)
        rrf_k = 60.0
        candidates = set(lex_rank.keys()) | set(sem_rank.keys())
        if not candidates:
            return []

        def _rrf_score(idx: int) -> float:
            s = 0.0
            if idx in lex_rank:
                s += 1.0 / (rrf_k + lex_rank[idx])
            if idx in sem_rank:
                s += 1.25 / (rrf_k + sem_rank[idx])
            return s

        def _lexical_coverage_ok(idx: int) -> bool:
            if idx not in lex_rank:
                return False
            ch = all_chunks[idx]
            ch_toks = set(_tokenize_medical(f"{ch.chapter_hint} {ch.text}"))
            matched_u = sum(1 for qt in unique_q if qt in ch_toks)
            if matched_u <= 0:
                return False
            cov = matched_u / max(n_uq, 1)
            return cov >= 0.25 or matched_u >= 2

        ranked = sorted(candidates, key=lambda i: (_rrf_score(i), dense_scores[i] or 0.0, lex_strength.get(i, 0.0)), reverse=True)
        best: list[int] = []
        for i in ranked:
            if len(best) >= top_k:
                break
            ds = dense_scores[i]
            if strict_threshold:
                if ds is not None:
                    if ds >= 0.54 or (i in lex_rank and _lexical_coverage_ok(i)):
                        best.append(i)
                elif i in lex_rank and _lexical_coverage_ok(i):
                    best.append(i)
            else:
                if ds is not None:
                    if ds >= 0.35 or i in lex_rank:
                        best.append(i)
                elif i in lex_rank:
                    best.append(i)

        matched = [all_chunks[i] for i in best]
        matched.sort(key=lambda c: (c.source_file, c.page_start, c.chunk_id))
        return matched
