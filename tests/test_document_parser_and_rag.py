"""Tests for document parsing (MD/TXT/DOCX/PDF/CMap/pdftotext) and local RAG engine (BM25/FTS5/RRF/embeddings)."""

from __future__ import annotations

import builtins
import io
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from unittest.mock import MagicMock, patch
import zipfile
import zlib

from clinsym_for_anki.core import document_parser, rag_engine
from clinsym_for_anki.core.document_parser import ParsingCancelledError, parse_document
from clinsym_for_anki.core.llm_client import LLMClient, LLMRequestCancelledError
from clinsym_for_anki.core.rag_engine import (
    DocumentChunk,
    LocalRAGEngine,
    _dot,
    _load_embeddings_bin,
    _save_embeddings_bin,
    _tokenize_medical,
    chunk_parsed_document,
)
from tests._helpers import patch_storage_dirs


def _build_nested_docx_bytes(depth: int) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    open_tags = "<w:sdt><w:sdtContent>" * depth
    close_tags = "</w:sdtContent></w:sdt>" * depth
    xml_doc = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>'
        f"<w:p><w:r><w:t>Titolo iniziale documento</w:t></w:r></w:p>"
        f"<w:sdt><w:sdtContent><w:p><w:r><w:t>Paragrafo annidato superficiale</w:t></w:r></w:p></w:sdtContent></w:sdt>"
        f"{open_tags}<w:p><w:r><w:t>Profondo</w:t></w:r></w:p>{close_tags}"
        f"<w:p><w:r><w:t>Paragrafo finale documento</w:t></w:r></w:p>"
        f"</w:body></w:document>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_doc)
    return buf.getvalue()


def _build_two_font_cmap_pdf() -> bytes:
    cmap_f1 = b"begincmap\n1 beginbfchar\n<0001> <0041>\n<0002> <0043>\nendbfchar\nendcmap\n"
    cmap_f2 = b"begincmap\n1 beginbfchar\n<0001> <0042>\n<0002> <0044>\nendbfchar\nendcmap\n"
    content = b"BT\n/F1 12 Tf\n<00010002> Tj\n/F2 12 Tf\n<00010002> Tj\nET\n"
    c1_z = zlib.compress(cmap_f1)
    c2_z = zlib.compress(cmap_f2)
    ct_z = zlib.compress(content)
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 8 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /FontOne /ToUnicode 6 0 R >>\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type0 /BaseFont /FontTwo /ToUnicode 7 0 R >>\nendobj\n",
        b"6 0 obj\n<< /Length " + str(len(c1_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + c1_z + b"\nendstream\nendobj\n",
        b"7 0 obj\n<< /Length " + str(len(c2_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + c2_z + b"\nendstream\nendobj\n",
        b"8 0 obj\n<< /Length " + str(len(ct_z)).encode() + b" /Filter /FlateDecode >>\nstream\n" + ct_z + b"\nendstream\nendobj\n",
    ]
    return b"%PDF-1.4\n" + b"".join(objs) + b"%%EOF\n"


def _build_large_table_docx_bytes(num_rows: int = 35) -> bytes:
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    header = (
        "<w:tr>"
        "<w:tc><w:p><w:r><w:t>Farmaco</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Meccanismo</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>Indicazione Clinica</w:t></w:r></w:p></w:tc>"
        "</w:tr>"
    )
    rows = [header]
    for i in range(1, num_rows + 1):
        rows.append(
            "<w:tr>"
            f"<w:tc><w:p><w:r><w:t>AgenteClinico{i:02d}</w:t></w:r></w:p></w:tc>"
            f"<w:tc><w:p><w:r><w:t>Inibizione selettiva recettoriale pathway {i:02d} con emivita prolungata</w:t></w:r></w:p></w:tc>"
            f"<w:tc><w:p><w:r><w:t>Trattamento mirato della sindrome metabolica stadio {i:02d}</w:t></w:r></w:p></w:tc>"
            "</w:tr>"
        )
    xml_doc = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{w_ns}"><w:body>'
        f"<w:tbl>{''.join(rows)}</w:tbl>"
        f"</w:body></w:document>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_doc)
    return buf.getvalue()


class TestDocumentParser(unittest.TestCase):
    """Parsing MD, TXT, DOCX, PDF (CMap bombs, per-font CMap, encryption regex, pdftotext safety)."""

    def test_parse_md_txt_docx_and_xxe_rejected(self):
        md_bytes = (
            b"# CAPITOLO 1 - Pancreatite Acuta\n\n"
            b"La pancreatite acuta si manifesta con dolore epigastrico a barra irradiato al dorso e lipasi > 3 volte il limite superiore della norma.\n\n"
            b"## Terapia\nIdratazione con Ringer lattato e analgesia."
        )
        doc_md = parse_document("dispensa.md", md_bytes)
        self.assertGreaterEqual(len(doc_md.pages), 1)
        self.assertIn("pancreatite acuta", doc_md.pages[0].text.lower())

        buf = io.BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>CAPITOLO 2 - Endocardite Infettiva</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Criteri di Duke modificati per endocardite.</w:t></w:r></w:p>'
            "</w:body></w:document>"
        )
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
        doc_docx = parse_document("endocardite.docx", buf.getvalue())
        self.assertIn("Endocardite Infettiva", "\n".join(p.text for p in doc_docx.pages))

        # XXE DOCTYPE rejected
        buf_xxe = io.BytesIO()
        with zipfile.ZipFile(buf_xxe, "w") as zf:
            zf.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "bad">]><w:document/>')
        with self.assertRaises(ValueError):
            parse_document("evil.docx", buf_xxe.getvalue())

        # TXT respects MAX_EXTRACTED_CHARS
        big_txt = ("Paragrafo clinico lungo di prova per limite estrazione.\n\n" * 60).encode("utf-8")
        with patch.object(document_parser, "MAX_EXTRACTED_CHARS", 500):
            parsed_txt = parse_document("big.txt", big_txt)
        self.assertLessEqual(sum(len(p.text) for p in parsed_txt.pages), 500)

        # stop_event cancels parse_document immediately
        ev_now = threading.Event()
        ev_now.set()
        with self.assertRaises(RuntimeError):
            parse_document("notes.txt", b"Testo clinico lungo " * 50, stop_event=ev_now)

    def test_docx_deeply_nested_sdt_and_nested_table_dedup_and_char_cap(self):
        docx_bytes = _build_nested_docx_bytes(1500)
        parsed = parse_document("nested.docx", docx_bytes)
        full_text = "\n".join(p.text for p in parsed.pages)
        self.assertIn("Titolo iniziale documento", full_text)
        self.assertIn("Paragrafo annidato superficiale", full_text)
        self.assertIn("Paragrafo finale documento", full_text)
        self.assertLess(full_text.index("Titolo iniziale documento"), full_text.index("Paragrafo finale documento"))

        # Nested table text must not be duplicated and MAX_EXTRACTED_CHARS is honored
        nested_tbl_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>OuterCell</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>NestedCellUnique</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
            "</w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>" + ("X" * 1200) + "</w:t></w:r></w:p>"
            "</w:body></w:document>"
        )
        bio = io.BytesIO()
        with zipfile.ZipFile(bio, "w") as zf:
            zf.writestr("word/document.xml", nested_tbl_xml.encode("utf-8"))
        tbl_bytes = bio.getvalue()
        joined = "\n".join(p.text for p in parse_document("nested_tbl.docx", tbl_bytes).pages)
        self.assertEqual(joined.count("NestedCellUnique"), 1)

        with patch.object(document_parser, "MAX_EXTRACTED_CHARS", 250):
            capped = parse_document("capped.docx", tbl_bytes)
        self.assertLessEqual(sum(len(p.text) for p in capped.pages), 260)

    def test_pdf_cmap_bomb_bounded_per_font_cmap_and_encrypt_regex(self):
        # 1. CMap bomb bounded
        cmap_stream = zlib.compress(b"begincmap\n1 beginbfchar\n<0001> <" + (b"0041" * 1000) + b">\nendbfchar\nendcmap\n")
        content_stream = zlib.compress(b"BT /F1 12 Tf <" + (b"0001" * 25000) + b"> Tj ET\n")
        pdf_bomb = (
            b"%PDF-1.5\n"
            b"1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + cmap_stream + b"endstream\nendobj\n"
            b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + content_stream + b"endstream\nendobj\n"
            b"%%EOF\n"
        )
        parsed = parse_document("bomb.pdf", pdf_bomb)
        self.assertLess(sum(len(p.text) for p in parsed.pages), 100_000)

        # 2. Valid small CMap glyph still obeys MAX_EXTRACTED_CHARS mid-Tj
        cmap_valid = zlib.compress(b"begincmap\n1 beginbfchar\n<0001> <0041004200430044>\nendbfchar\nendcmap\n")
        content_many = zlib.compress(b"BT /F1 12 Tf <" + (b"0001" * 200) + b"> Tj ET\n")
        pdf_valid = (
            b"%PDF-1.5\n"
            b"1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + cmap_valid + b"endstream\nendobj\n"
            b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + content_many + b"endstream\nendobj\n"
            b"%%EOF\n"
        )
        with patch.object(document_parser, "MAX_EXTRACTED_CHARS", 200):
            parsed_capped = parse_document("capped.pdf", pdf_valid)
        capped_chars = sum(len(p.text) for p in parsed_capped.pages)
        self.assertGreater(capped_chars, 0)
        self.assertLessEqual(capped_chars, 200)

        # 3. Per-font CMap isolation (/F1 vs /F2)
        joined = " ".join(document_parser._extract_pdf_text_pure_python(_build_two_font_cmap_pdf()))
        self.assertIn("AC", joined)
        self.assertIn("BD", joined)

        # 4. /Encrypt regex ignores /EncryptMetadata false positive, rejects real /Encrypt 2 0 R
        false_pos_pdf = b"%PDF-1.4\n1 0 obj\n<< /EncryptMetadata false >>\nstream\nBT (Clinical text ok) Tj ET\nendstream\n%%EOF"
        self.assertIsInstance(document_parser._extract_pdf_text_pure_python(false_pos_pdf), list)
        with self.assertRaises(ValueError):
            document_parser._extract_pdf_text_pure_python(b"%PDF-1.5\n<< /Encrypt 2 0 R >>\n%%EOF")

    def test_pdftotext_absolute_path_stdin_no_tempfile_and_macos_fallback(self):
        with patch.object(document_parser.shutil, "which", return_value="/usr/bin/pdftotext"):
            resolved = document_parser._resolve_pdftotext_bin()
            self.assertTrue(resolved and os.path.isabs(resolved))

        with patch.object(document_parser.shutil, "which", return_value=None), patch.object(
            sys, "platform", "darwin"
        ), patch("os.path.isfile", side_effect=lambda p: str(p) == "/opt/homebrew/bin/pdftotext"), patch(
            "os.access", side_effect=lambda p, m: str(p) == "/opt/homebrew/bin/pdftotext"
        ):
            self.assertEqual(document_parser._resolve_pdftotext_bin(), "/opt/homebrew/bin/pdftotext")

        captured: dict[str, object] = {}
        timer_callbacks: list[object] = []

        class _FakeStdin:
            def __init__(self) -> None:
                self.buf = bytearray()

            def write(self, data: bytes) -> int:
                self.buf.extend(data)
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        class _FakePopen:
            def __init__(self, cmd, **kwargs) -> None:
                captured["cmd"] = cmd
                captured["kwargs"] = kwargs
                self.stdin = _FakeStdin()
                self.stdout = io.BytesIO(b"Paziente con dispnea acuta e febbre\fPagina 2 referto torace")

            def poll(self):
                return None

            def kill(self) -> None:
                raise OSError("No such process")

            def wait(self, timeout=None) -> int:
                return 0

        class _CaptureTimer:
            def __init__(self, interval, fn) -> None:
                self.daemon = False
                timer_callbacks.append(fn)

            def start(self) -> None:
                pass

            def cancel(self) -> None:
                pass

        real_import = builtins.__import__

        def _block_pdf_libs(name, *args, **kwargs):
            if name in ("pymupdf", "fitz", "pypdf", "PyPDF2"):
                raise ImportError(f"blocked {name}")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=_block_pdf_libs), patch.object(
            document_parser, "_resolve_pdftotext_bin", return_value="/opt/homebrew/bin/pdftotext"
        ), patch.object(document_parser.subprocess, "Popen", side_effect=_FakePopen), patch.object(
            document_parser.threading, "Timer", side_effect=_CaptureTimer
        ):
            doc = document_parser._parse_pdf("clinical.pdf", b"%PDF-1.4\nfake", "a" * 64)

        self.assertEqual(captured.get("cmd"), ["/opt/homebrew/bin/pdftotext", "-", "-"])
        self.assertEqual((captured.get("kwargs") or {}).get("stdin"), subprocess.PIPE)
        self.assertGreaterEqual(len(doc.pages), 2)
        self.assertIn("dispnea acuta", doc.pages[0].text)
        self.assertTrue(timer_callbacks)
        timer_callbacks[0]()  # OSError in kill() must not propagate

    def test_pdftotext_cancellation_kills_stalled_subprocess(self):
        kill_ev = threading.Event()

        class _FakeStdin:
            def write(self, data: bytes) -> int:
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        class _BlockingStdout:
            def read(self, _n=65536):
                kill_ev.wait(timeout=5.0)
                return b""

            def close(self):
                pass

        class _CancelProc:
            def __init__(self):
                self.stdin = _FakeStdin()
                self.stdout = _BlockingStdout()

            def poll(self):
                return 0 if kill_ev.is_set() else None

            def kill(self):
                kill_ev.set()

            def wait(self, timeout=None):
                return 0

        pdf_stop = threading.Event()
        th = threading.Thread(target=lambda: (time.sleep(0.1), pdf_stop.set()))
        th.start()
        t0 = time.monotonic()
        with patch.dict(sys.modules, {"fitz": None, "pypdf": None, "PyPDF2": None}), patch.object(
            document_parser, "_resolve_pdftotext_bin", return_value="/usr/bin/pdftotext"
        ), patch("subprocess.Popen", return_value=_CancelProc()):
            with self.assertRaises(ParsingCancelledError):
                parse_document("slow.pdf", b"%PDF-1.4\n%%EOF\n", stop_event=pdf_stop)
        elapsed = time.monotonic() - t0
        th.join(timeout=2.0)
        self.assertTrue(kill_ev.is_set())
        self.assertLess(elapsed, 1.5)


class TestLocalRAGEngine(unittest.TestCase):
    """Chunking, tokenization, FTS5/BM25/RRF retrieval, SQLite hardening, and thread safety."""

    def test_chunking_chapters_abbreviations_and_docx_table_headers(self):
        md_two_headings = (
            "# Capitolo 1 Cardiologia\n\n"
            + ("Lo scompenso cardiaco acuto richiede diuretici dell'ansa e ossigenoterapia mirata. " * 14)
            + "\n\n# Capitolo 2 Nefrologia\n\n"
            + ("La glomerulonefrite post-streptococcica presenta ipocomplementemia C3 ed ematuria glomerulare. " * 14)
        ).encode("utf-8")
        md_chunks = chunk_parsed_document(parse_document("dual.md", md_two_headings), chunk_size=1250, chunk_overlap=100)
        nefro_chunks = [c for c in md_chunks if "glomerulonefrite" in c.text.lower()]
        self.assertTrue(nefro_chunks)
        self.assertEqual(nefro_chunks[0].chapter_hint, "Capitolo 2 Nefrologia")

        long_para = (
            "Come riportato a pag. 42 e in Fig. 3 (es. terapia e.v. vs. terapia orale secondo il Dr. Rossi), "
            + ("il monitoraggio clinico deve proseguire in reparto con controlli seriati degli elettroliti. " * 16)
        )
        parsed_abbr = document_parser.ParsedDocument(
            filename="abbr.md",
            file_hash="b" * 32,
            total_pages=1,
            pages=[document_parser.ParsedPage(page_num=1, text=long_para, headings=["Terapia"])],
            chapters=[{"title": "Terapia", "page": 1}],
        )
        abbr_chunks = chunk_parsed_document(parsed_abbr, chunk_size=260, chunk_overlap=0)
        self.assertFalse(any(c.text.rstrip().endswith(("pag.", "Fig.", "es.", "e.v.", "vs.", "Dr.")) for c in abbr_chunks))

        tbl_chunks = chunk_parsed_document(
            parse_document("tables.docx", _build_large_table_docx_bytes(35)), chunk_size=800, chunk_overlap=0
        )
        self.assertGreaterEqual(len(tbl_chunks), 3)
        for ch in tbl_chunks:
            self.assertTrue(ch.text.startswith("Farmaco | Meccanismo | Indicazione Clinica"))

    def test_medical_tokenization_and_strict_fts5_retrieval(self):
        self.assertTrue(any("il-6" in t for t in _tokenize_medical("IL-6")))
        self.assertTrue(any("k+" in t for t in _tokenize_medical("K+")))
        self.assertNotEqual(_tokenize_medical("Epatite B"), _tokenize_medical("Epatite C"))
        self.assertNotEqual(_tokenize_medical("Vitamina D"), _tokenize_medical("Vitamina K"))
        self.assertNotEqual(_tokenize_medical("Diabete tipo 1"), _tokenize_medical("Diabete tipo 2"))

        with tempfile.TemporaryDirectory() as td:
            llm = MagicMock(spec=LLMClient)
            llm.has_gemini_key = False
            rag = LocalRAGEngine(llm_client=llm, cache_dir=Path(td) / "rag")

            # Path traversal guard
            self.assertFalse(rag.is_cached("../sessions"))
            with self.assertRaises(ValueError):
                rag._doc_folder("../sessions")
            rag.delete_cached_document("../sessions")

            m_il6 = rag.index_file(
                "cytokines.md",
                b"# Citochine\n\nLa tempesta citochinica comporta incremento di IL-6 sierica e PCR elevata.",
                embed_model="bm25_only",
            )
            m_k = rag.index_file(
                "electrolytes.md",
                b"# Elettroliti\n\nNell'iperkaliemia grave con K+ 6.5 mEq/L compaiono onde T appuntite a tenda.",
                embed_model="bm25_only",
            )
            m_hepb = rag.index_file(
                "hep_b.md",
                b"# Epatologia B\n\nEpatite B cronica attiva con HBsAg positivo e HBV-DNA elevato, terapia con entecavir.",
                embed_model="bm25_only",
            )
            m_hepc = rag.index_file(
                "hep_c.md",
                b"# Epatologia C\n\nEpatite C cronica con HCV-RNA rilevabile trattata con sofosbuvir e velpatasvir.",
                embed_model="bm25_only",
            )
            m_pheo = rag.index_file(
                "endocrino.md",
                b"# Surrene\n\nIl feocromocitoma viene diagnosticato tramite metanefrine libere plasmatiche.",
                embed_model="bm25_only",
            )
            all_hashes = [m_il6["doc_hash"], m_k["doc_hash"], m_hepb["doc_hash"], m_hepc["doc_hash"], m_pheo["doc_hash"]]

            hits_il6 = rag.retrieve_matching_chunks(all_hashes, "IL-6", embed_model="bm25_only", strict_threshold=True)
            self.assertEqual([h.source_file for h in hits_il6], ["cytokines.md"])

            hits_k = rag.retrieve_matching_chunks(all_hashes, "K+", embed_model="bm25_only", strict_threshold=True)
            self.assertEqual([h.source_file for h in hits_k], ["electrolytes.md"])

            hits_hepb = rag.retrieve_matching_chunks(
                [m_hepb["doc_hash"], m_hepc["doc_hash"]], "Epatite B", embed_model="bm25_only", top_k=1, strict_threshold=True
            )
            self.assertEqual([h.source_file for h in hits_hepb], ["hep_b.md"])

            long_filler = " ".join(f"sintomo{i:02d}" for i in range(1, 23))
            hits_long = rag.retrieve_matching_chunks(
                all_hashes, f"{long_filler} feocromocitoma metanefrine", embed_model="bm25_only", strict_threshold=True
            )
            self.assertTrue(any(h.source_file == "endocrino.md" for h in hits_long))

    def test_flat_embeddings_memory_dot_and_bm25_token_cache(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "embeddings.bin"
            count, dim = 200, 768
            vectors = [[float(((i + j) % 17) - 8) / 10.0 for j in range(dim)] for i in range(count)]
            self.assertEqual(_save_embeddings_bin(bin_path, vectors), dim)
            disk_bytes = bin_path.stat().st_size

            tracemalloc.start()
            try:
                snap_before = tracemalloc.take_snapshot()
                loaded = _load_embeddings_bin(bin_path, count, dim)
                snap_after = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()

            self.assertNotIsInstance(loaded, list)
            self.assertEqual(len(loaded), count)
            self.assertIsInstance(loaded[0], memoryview)
            diff_bytes = sum(s.size_diff for s in snap_after.compare_to(snap_before, "lineno") if s.size_diff > 0)
            self.assertLess(diff_bytes, disk_bytes * 3)

            qv = [float((j % 5) - 2) / 10.0 for j in range(dim)]
            self.assertAlmostEqual(_dot(loaded[7], qv), sum(a * b for a, b in zip(vectors[7], qv)), places=4)

            chunks = [
                DocumentChunk(
                    chunk_id=f"c_{i}",
                    doc_hash="a" * 32,
                    source_file="doc.md",
                    page_start=1,
                    page_end=1,
                    chapter_hint="Cardiologia",
                    text=f"Troponina elevata e sopraslivellamento ST nel caso clinico numero {i}.",
                )
                for i in range(10)
            ]
            cache: dict = {}
            orig_tok = rag_engine._tokenize_medical
            with patch.object(rag_engine, "_tokenize_medical", wraps=orig_tok) as spy_tok:
                LocalRAGEngine._compute_bm25_details("troponina", chunks, token_cache=cache)
                first_calls = spy_tok.call_count
                LocalRAGEngine._compute_bm25_details("sopraslivellamento", chunks, token_cache=cache)
                second_delta = spy_tok.call_count - first_calls
            self.assertGreaterEqual(first_calls, 11)
            self.assertEqual(second_delta, 1)

    def test_index_cancel_aborts_before_commit_and_sqlite_permissions_vacuum(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            fake_llm = MagicMock()
            fake_llm.has_gemini_key = True
            ev = threading.Event()

            def _embed_and_cancel(texts, model="", batch_size=24, progress_callback=None, **kw):
                ev.set()
                if kw.get("stop_event") is not None and kw["stop_event"].is_set():
                    raise LLMRequestCancelledError("cancelled")
                return [[0.5] * 8 for _ in texts]

            fake_llm.embed_texts.side_effect = _embed_and_cancel
            rag = LocalRAGEngine(llm_client=fake_llm, cache_dir=tp / "cancel_cache")
            payload = ("Capitolo 1\n\n" + ("La terapia include ACE-inibitori e beta-bloccanti. " * 25)).encode("utf-8")
            with self.assertRaises(RuntimeError):
                rag.index_file("manuale.txt", payload, embed_model="gemini::gemini-embedding-001", stop_event=ev)
            self.assertEqual(rag.list_cached_documents(), [])
            if rag._fts_db_path.is_file():
                conn = sqlite3.connect(str(rag._fts_db_path))
                try:
                    self.assertEqual(conn.execute("SELECT COUNT(*) FROM rag_chunks_fts").fetchone()[0], 0)
                finally:
                    conn.close()

            # Distinct embedding families prevent comparing incompatible vector spaces
            self.assertNotEqual(
                LocalRAGEngine._embed_family("gemini::gemini-embedding-001"),
                LocalRAGEngine._embed_family("text-embedding-004"),
            )

            # SQLite 0600, secure_delete + VACUUM, clear_local_cache OSError propagation
            cache_dir = tp / "rag_sec"
            rag2_llm = LLMClient(gemini_api_key="")
            try:
                rag2 = LocalRAGEngine(rag2_llm, cache_dir=cache_dir)
                secret_token = "TOKEN_SEGRETO_CLINICO_AUD028"
                meta = rag2.index_file(
                    "manuale.md",
                    f"# Cardio\n\nPaziente con {secret_token} e scompenso acuto.\n".encode("utf-8"),
                    embed_model="bm25_only",
                )
                doc_hash = meta["doc_hash"]
                self.assertTrue(rag2.retrieve_matching_chunks([doc_hash], secret_token, embed_model="bm25_only"))
                if os.name == "posix":
                    self.assertEqual(stat.S_IMODE(cache_dir.stat().st_mode), 0o700)
                    fts_path = cache_dir / "rag_fts5.sqlite3"
                    self.assertEqual(stat.S_IMODE(fts_path.stat().st_mode), 0o600)

                rag2.delete_cached_document(doc_hash)
                for suf in ("", "-wal", "-shm"):
                    p = Path(str(cache_dir / "rag_fts5.sqlite3") + suf)
                    if p.is_file():
                        self.assertNotIn(secret_token.encode("utf-8"), p.read_bytes())

                with patch_storage_dirs(tp), patch.object(rag_engine.shutil, "rmtree", side_effect=PermissionError("locked")):
                    with self.assertRaises(OSError):
                        rag2.clear_local_cache()
            finally:
                rag2_llm.close()

    def test_fts5_readonly_preserves_db_and_corruption_self_heals_all_docs(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            llm_mock = MagicMock()
            llm_mock.has_gemini_key = False
            rag1 = LocalRAGEngine(llm_client=llm_mock, cache_dir=cache_dir)
            rag2 = LocalRAGEngine(llm_client=llm_mock, cache_dir=cache_dir)
            self.assertIs(rag1._fts_lock, rag2._fts_lock)

            m1 = rag1.index_file(
                "cardio.txt",
                ("Capitolo 1\n\nLa troponina e NT-proBNP confermano infarto e scompenso acuto. " * 6).encode("utf-8"),
                embed_model="bm25_only",
            )
            m2 = rag1.index_file(
                "chirurgia.txt",
                b"# Appendicite\n\nIl segno di Blumberg indica irritazione peritoneale in fossa iliaca destra.\n",
                embed_model="bm25_only",
            )
            h1, h2 = m1["doc_hash"], m2["doc_hash"]
            db_path = rag1._fts_db_path
            used_before, hits_before = rag1._fts_search_ranked([h1], "troponina infarto")
            self.assertTrue(used_before and len(hits_before) > 0)

            if os.name == "posix":
                orig_ino = db_path.stat().st_ino
                doc_ro = DocumentChunk("d_ro", "b" * 32, "other.txt", 1, 1, "Cap 2", "Polmonite acquisita")
                os.chmod(db_path, 0o444)
                try:
                    rag1._fts_upsert_doc("b" * 32, [doc_ro])
                finally:
                    os.chmod(db_path, 0o644)
                self.assertEqual(db_path.stat().st_ino, orig_ino)
                used_after, hits_after = rag1._fts_search_ranked([h1], "troponina infarto")
                self.assertTrue(used_after and len(hits_after) == len(hits_before))

            # Mid-query corruption reset re-indexes ALL requested docs (including previously synced doc1)
            rag1._fts_synced_docs = {h1}
            for suf in ("-wal", "-shm"):
                aux = Path(str(db_path) + suf)
                if aux.exists():
                    aux.unlink()
            db_path.write_bytes(b"CORRUPT_SQLITE_HEADER_DATA!" * 256)

            hits = rag1.retrieve_matching_chunks([h1, h2], "NT-proBNP troponina scompenso", embed_model="bm25_only")
            self.assertTrue(any(h.doc_hash == h1 for h in hits))

    def test_bm25_token_cache_and_fts_reset_gen_thread_safety(self):
        with tempfile.TemporaryDirectory() as td:
            llm = LLMClient(gemini_api_key="")
            rag = LocalRAGEngine(llm, cache_dir=Path(td))
            meta = rag.index_file(
                "cardio.txt",
                b"STEMI anteriore richiede coronarografia e PCI primaria urgente entro 90 minuti.\n",
                embed_model="bm25_only",
            )
            dh = str(meta["doc_hash"])
            rag._fts_available = False
            errors: list[BaseException] = []

            def _reader():
                try:
                    for _ in range(25):
                        rag.retrieve_matching_chunks([dh], "STEMI PCI primaria", embed_model="bm25_only", top_k=2)
                except BaseException as exc:
                    errors.append(exc)

            def _mutator():
                try:
                    for _ in range(15):
                        with rag._lock:
                            rag._bm25_token_cache.clear()
                            rag._fts_reset_gen += 1
                        time.sleep(0.001)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_reader), threading.Thread(target=_reader), threading.Thread(target=_mutator)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=5.0)
            self.assertEqual(errors, [])
            llm.close()

    def test_pdf_nested_parens_tj_strict_ooxml_redos_and_rag_mixed_semantic_cache(self):
        nested_stream = zlib.compress(
            b"BT /F1 12 Tf (Patient (age 54) with (STEMI)) Tj [(Ref [12-16]) -200 (normal)] TJ ET\n"
            b"BT /F1 12 Tf (La PET-TC torace mostra METASTASI e DIABETE MELLITO) Tj ET"
        )
        bfrange_edge = zlib.compress(b"begincmap\n1 beginbfrange\n<00> <0100> <0020>\n<01> <02> <D800>\nendbfrange\nendcmap\n")
        pdf_nested = (
            b"%PDF-1.5\n1 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + bfrange_edge + b"endstream\nendobj\n"
            b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n" + nested_stream + b"endstream\nendobj\n%%EOF"
        )
        doc_nested = parse_document("nested.pdf", pdf_nested)
        self.assertIn("Patient (age 54) with (STEMI)", doc_nested.pages[0].text)
        self.assertIn("Ref [12-16] normal", doc_nested.pages[0].text)
        self.assertIn("PET-TC torace mostra METASTASI e DIABETE MELLITO", doc_nested.pages[0].text)

        buf_strict = io.BytesIO()
        strict_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://purl.oclc.org/ooxml/wordprocessingml/main">'
            '<w:body><w:sdt><w:sdtContent><w:p><w:r><w:t>Sindrome di Meniere e terapia</w:t></w:r></w:p></w:sdtContent></w:sdt></w:body>'
            "</w:document>"
        ).encode("utf-8")
        with zipfile.ZipFile(buf_strict, "w") as zf:
            zf.writestr("word/document.xml", strict_xml)
        self.assertIn("Sindrome di Meniere", parse_document("strict.docx", buf_strict.getvalue()).pages[0].text)

        t0 = time.perf_counter()
        try:
            parse_document("redos.pdf", b"%PDF-1.5\n" + (b"stream\n" * 4000) + b"%%EOF")
        except ValueError:
            pass
        self.assertLess(time.perf_counter() - t0, 0.5)

        with tempfile.TemporaryDirectory() as td:
            rag_llm = MagicMock(spec=LLMClient)
            rag_llm.embed_texts.side_effect = lambda texts, model="", **kw: [
                [1.0, 0.0] if ("troponina" in t.lower() or "ipertension" in t.lower()) else [0.0, 1.0] for t in texts
            ]
            rag = LocalRAGEngine(llm_client=rag_llm, cache_dir=Path(td))
            m_bm25 = rag.index_file("doc_bm25.md", b"# Nefro\n\nGlomerulonefrite con ematuria e cilindri.", embed_model="bm25_only")
            m_sem = rag.index_file(
                "doc_sem.md",
                "# Cardio\n\nElevazione della troponina nell'infarto e ipertensióne polmonare (Ménière).".encode("utf-8"),
                embed_model="gemini::gemini-embedding-001",
            )
            hits1 = rag.retrieve_matching_chunks(
                [m_bm25["doc_hash"], m_sem["doc_hash"]],
                "troponina ipertensione meniere",
                embed_model="gemini::gemini-embedding-001",
                top_k=2,
            )
            self.assertEqual(hits1[0].source_file, "doc_sem.md")
            calls_after_q1 = rag_llm.embed_texts.call_count
            hits2 = rag.retrieve_matching_chunks(
                [m_bm25["doc_hash"], m_sem["doc_hash"]],
                "troponina ipertensione meniere",
                embed_model="gemini::gemini-embedding-001",
                top_k=2,
            )
            self.assertEqual(len(hits2), len(hits1))
            self.assertEqual(rag_llm.embed_texts.call_count, calls_after_q1)
            hits_op = rag.retrieve_matching_chunks(
                [m_sem["doc_hash"]], 'NOT "troponina" NEAR/3 (infarto) AND OR', embed_model="bm25_only", top_k=2
            )
            self.assertGreaterEqual(len(hits_op), 1)


if __name__ == "__main__":
    unittest.main()
