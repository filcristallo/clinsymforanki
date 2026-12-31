"""
Multi-format document parser for ClinSym for Anki (Zero mandatory external dependencies):
- `.txt` & `.md`: pure Python stdlib
- `.docx`: pure Python stdlib `zipfile` + `xml.etree.ElementTree` (paragraphs, headings, tables)
- `.pdf`: uses `pymupdf` (`fitz`) or `pypdf` if available, then `pdftotext` if on PATH,
  then a native pure-Python FlateDecode PDF text-stream extractor as universal fallback!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Optional
import xml.etree.ElementTree as ET
import zipfile
import zlib

from .i18n import DEFAULT_LANGUAGE, tr


BOILERPLATE_TITLES = {
    "indice", "sommario", "bibliografia", "prefazione", "introduzione", "appendice",
    "ringraziamenti", "appunti", "sbobine", "pagina", "note", "eziologia", "epidemiologia",
    "patogenesi", "fisiopatologia", "clinica", "quadro clinico", "presentazione clinica",
    "sintomatologia", "diagnosi", "iter diagnostico", "esami di laboratorio",
    "diagnosi differenziale", "diagnosi differenziali", "terapia", "trattamento",
    "prognosi", "complicanze", "conclusioni",
}

CHAPTER_PATTERNS = [
    re.compile(
        r"^(?:CAPITOLO|LEZIONE|MODULO|PARTE|SEZIONE|ARGOMENTO)\s+\d+[\s.:\-–—]+([A-ZÀ-Úa-zà-ú0-9][^\n]{3,85})$",
        re.IGNORECASE,
    ),
    re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\s+[A-ZÀ-Ú][^\n]{4,80}$"),
    re.compile(r"^[A-ZÀÈÉÌÒÙ][A-ZÀÈÉÌÒÙ0-9\s,'/\-()]{6,72}$"),
]


@dataclass
class ParsedPage:
    page_num: int
    text: str
    headings: list[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    filename: str
    file_hash: str
    total_pages: int
    pages: list[ParsedPage]
    chapters: list[dict[str, int | str]]


MAX_DOCUMENT_BYTES = 100 * 1024 * 1024  # 100 MB ceiling
MAX_DOCX_XML_BYTES = 50 * 1024 * 1024  # 50 MB uncompressed word/document.xml cap
MAX_PDF_STREAM_BYTES = 2 * 1024 * 1024  # 2 MB cap per decompressed PDF stream
MAX_TOTAL_PDF_DECOMPRESSED_BYTES = 48 * 1024 * 1024  # 48 MB aggregate RAM cap across all streams
MAX_PDF_PAGES = 3000
MAX_EXTRACTED_CHARS = 20_000_000
MAX_PDF_CMAP_HEX_LEN = 64
MAX_PDF_CMAP_GLYPH_CHARS = 16


class ParsingCancelledError(RuntimeError):
    """Raised when document parsing is cancelled via stop_event."""


def _check_parse_stop(stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None and stop_event.is_set():
        raise ParsingCancelledError("Document parsing cancelled.")


def compute_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_page_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"([a-zà-ú])-\n([a-zà-ú])", r"\1\2", text)
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if re.fullmatch(r"(?:pag\.?|pagina|p\.)?\s*\d{1,4}\s*(?:di\s*\d{1,4})?", stripped, flags=re.IGNORECASE):
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _is_valid_chapter_title(candidate: str) -> bool:
    cand = re.sub(r"\s+", " ", candidate).strip(" .:-–—\t")
    if len(cand) < 5 or len(cand) > 90:
        return False
    if "...." in cand or re.search(r"\.\s*\.\s*\.", cand):
        return False
    if not re.search(r"[A-Za-zÀ-ú]{4,}", cand):
        return False
    if cand.endswith((".", ";", ",", "?")):
        return False
    lower_clean = re.sub(r"^[\d.\s\-–:]+", "", cand).strip().lower()
    return lower_clean not in BOILERPLATE_TITLES and len(lower_clean) >= 4


def _detect_headings_in_lines(text: str) -> list[str]:
    found: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line or len(line) > 90 or len(line) < 5:
            continue
        for pat in CHAPTER_PATTERNS:
            if pat.match(line) and _is_valid_chapter_title(line):
                found.append(re.sub(r"\s+", " ", line).strip())
                break
    return found


def _deduplicate_chapters(raw_chapters: list[dict[str, int | str]], max_chapters: int = 80) -> list[dict[str, int | str]]:
    seen: set[str] = set()
    unique: list[dict[str, int | str]] = []
    for item in raw_chapters:
        title = str(item["title"]).strip()
        norm = re.sub(r"[^a-zà-ú0-9]+", " ", title.lower()).strip()
        if not norm or norm in seen or norm in BOILERPLATE_TITLES:
            continue
        seen.add(norm)
        unique.append({"title": title, "page": int(item["page"])})
        if len(unique) >= max_chapters:
            break
    return unique


def _decode_pdf_literal(raw_bytes: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw_bytes)
    while i < n:
        b = raw_bytes[i]
        if b == 92 and i + 1 < n:  # backslash
            nxt = raw_bytes[i + 1]
            # Line continuation \r\n, \n, or \r inside PDF literal strings
            if nxt == 13:  # \r
                i += 3 if (i + 2 < n and raw_bytes[i + 2] == 10) else 2
                continue
            if nxt == 10:  # \n
                i += 2
                continue
            esc_map = {110: 10, 114: 13, 116: 9, 98: 8, 102: 12, 40: 40, 41: 41, 92: 92}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            # Octal escape \ddd
            oct_digits = []
            j = i + 1
            while j < min(i + 4, n) and 48 <= raw_bytes[j] <= 55:
                oct_digits.append(chr(raw_bytes[j]))
                j += 1
            if oct_digits:
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
                continue
            # Per PDF spec, backslash before any other character is ignored (keep the character)
            out.append(nxt)
            i += 2
        else:
            out.append(b)
            i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="ignore")


def _decompress_pdf_stream(header_bytes: bytes, raw_stream: bytes) -> bytes:
    """
    Cross-platform pure-Python PDF stream decoder:
    Supports /ASCIIHexDecode, /ASCII85Decode, /FlateDecode (zlib & raw deflate),
    and PNG row predictors (Predictor 10-15).
    """
    data = raw_stream
    if b"/ASCIIHexDecode" in header_bytes:
        try:
            clean_hex = re.sub(rb"[^0-9A-Fa-f]", b"", data.strip().split(b">", 1)[0])
            if len(clean_hex) % 2 == 1:
                clean_hex += b"0"
            data = bytes.fromhex(clean_hex.decode("ascii"))
        except Exception:
            pass
    if b"/ASCII85Decode" in header_bytes:
        try:
            data = base64.a85decode(data.strip(), adobe=True)
        except Exception:
            try:
                data = base64.a85decode(data.strip(), adobe=False)
            except Exception:
                pass
    if b"/FlateDecode" in header_bytes or b"/Filter" not in header_bytes:
        try:
            data = zlib.decompressobj().decompress(data, MAX_PDF_STREAM_BYTES)
        except Exception:
            try:
                data = zlib.decompressobj(-zlib.MAX_WBITS).decompress(data, MAX_PDF_STREAM_BYTES)
            except Exception:
                pass
    # Handle PNG predictors (Predictor >= 10) for PDF 1.5+ object/text streams
    pred_m = re.search(rb"/Predictor\s+(\d+)", header_bytes)
    if pred_m and int(pred_m.group(1)) >= 10:
        cols_m = re.search(rb"/Columns\s+(\d+)", header_bytes)
        cols = max(1, int(cols_m.group(1))) if cols_m else 1
        row_sz = cols + 1
        if len(data) >= row_sz and len(data) % row_sz == 0:
            out = bytearray()
            prev = bytearray(cols)
            for off in range(0, len(data), row_sz):
                filt = data[off]
                row = bytearray(data[off + 1 : off + row_sz])
                if filt == 1:
                    for i in range(1, cols):
                        row[i] = (row[i] + row[i - 1]) & 0xFF
                elif filt == 2:
                    for i in range(cols):
                        row[i] = (row[i] + prev[i]) & 0xFF
                elif filt == 3:
                    for i in range(cols):
                        left = row[i - 1] if i > 0 else 0
                        row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
                elif filt == 4:
                    for i in range(cols):
                        a = row[i - 1] if i > 0 else 0
                        b = prev[i]
                        c = prev[i - 1] if i > 0 else 0
                        p = a + b - c
                        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                        row[i] = (row[i] + pr) & 0xFF
                out.extend(row)
                prev = row
            data = bytes(out)
    return data


def _hex_to_unicode(hex_str: bytes) -> str:
    clean = re.sub(rb"[^0-9A-Fa-f]", b"", hex_str)
    if not clean:
        return ""
    if len(clean) % 2 == 1:
        clean += b"0"
    raw = bytes.fromhex(clean.decode("ascii"))
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="ignore")
    if len(raw) >= 2 and len(raw) % 2 == 0 and raw[0] == 0:
        return raw.decode("utf-16-be", errors="ignore")
    try:
        return raw.decode("utf-16-be") if len(raw) >= 2 and len(raw) % 2 == 0 else raw.decode("cp1252", errors="ignore")
    except Exception:
        return raw.decode("latin-1", errors="ignore")


def _iter_bytes_blocks(data: bytes, start_tok: bytes, end_tok: bytes) -> list[bytes]:
    """Linear O(N) block extractor using `bytes.find()` (immune to ReDoS quadratic backtracking)."""
    out: list[bytes] = []
    pos = 0
    s_len = len(start_tok)
    e_len = len(end_tok)
    while True:
        s_idx = data.find(start_tok, pos)
        if s_idx == -1:
            break
        body_start = s_idx + s_len
        e_idx = data.find(end_tok, body_start)
        if e_idx == -1:
            break
        out.append(data[body_start:e_idx])
        pos = e_idx + e_len
    return out


_CMAP_PAIR_RE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>")
_CMAP_RANGE_RE = re.compile(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[([^\]]+)\])")


def _parse_single_tounicode_cmap(st: bytes) -> tuple[dict[bytes, str], dict[bytes, str]]:
    cmap_2: dict[bytes, str] = {}
    cmap_1: dict[bytes, str] = {}
    if b"begincmap" not in st and b"beginbfchar" not in st and b"beginbfrange" not in st:
        return cmap_2, cmap_1
    for block in _iter_bytes_blocks(st, b"beginbfchar", b"endbfchar"):
        for pm in _CMAP_PAIR_RE.finditer(block):
            src_h, dst_h = pm.group(1), pm.group(2)
            if len(src_h) > 4 or len(dst_h) > MAX_PDF_CMAP_HEX_LEN:
                continue
            if len(src_h) % 2 == 1:
                src_h = b"0" + src_h
            src_b = bytes.fromhex(src_h.decode("ascii"))
            dst_s = _hex_to_unicode(dst_h)
            if dst_s and len(dst_s) <= MAX_PDF_CMAP_GLYPH_CHARS and not any(0xD800 <= ord(c) <= 0xDFFF for c in dst_s):
                if len(src_b) == 2:
                    cmap_2.setdefault(src_b, dst_s)
                elif len(src_b) == 1:
                    cmap_1.setdefault(src_b, dst_s)
    for block in _iter_bytes_blocks(st, b"beginbfrange", b"endbfrange"):
        for rm in _CMAP_RANGE_RE.finditer(block):
            lo_h, hi_h, start_dst, arr_dst = rm.group(1), rm.group(2), rm.group(3), rm.group(4)
            if len(lo_h) > 4 or len(hi_h) > 4:
                continue
            lo_v = int(lo_h, 16)
            hi_v = int(hi_h, 16)
            if hi_v < lo_v or (hi_v - lo_v) > 512:
                continue
            byte_len = max(1, (max(len(lo_h), len(hi_h)) + 1) // 2)
            if byte_len > 2:
                continue
            max_code = (1 << (8 * byte_len)) - 1
            if start_dst is not None:
                if len(start_dst) > MAX_PDF_CMAP_HEX_LEN:
                    continue
                base_cp = int(start_dst, 16)
                for offset in range(hi_v - lo_v + 1):
                    val = lo_v + offset
                    if val > max_code:
                        break
                    code_b = val.to_bytes(byte_len, "big")
                    cp = base_cp + offset
                    if 0x20 <= cp <= 0x10FFFF and not (0xD800 <= cp <= 0xDFFF):
                        ch = chr(cp)
                        if byte_len == 2:
                            cmap_2.setdefault(code_b, ch)
                        elif byte_len == 1:
                            cmap_1.setdefault(code_b, ch)
            elif arr_dst is not None:
                dst_items = re.findall(rb"<([0-9A-Fa-f]+)>", arr_dst)
                for offset, dh in enumerate(dst_items[: hi_v - lo_v + 1]):
                    if len(dh) > MAX_PDF_CMAP_HEX_LEN:
                        continue
                    val = lo_v + offset
                    if val > max_code:
                        break
                    code_b = val.to_bytes(byte_len, "big")
                    ch = _hex_to_unicode(dh)
                    if ch and len(ch) <= MAX_PDF_CMAP_GLYPH_CHARS and not any(0xD800 <= ord(c) <= 0xDFFF for c in ch):
                        if byte_len == 2:
                            cmap_2.setdefault(code_b, ch)
                        elif byte_len == 1:
                            cmap_1.setdefault(code_b, ch)
    return cmap_2, cmap_1


def _extract_pdf_tounicode_cmaps(decoded_streams: list[bytes]) -> tuple[dict[bytes, str], dict[bytes, str]]:
    """
    Parse `/ToUnicode` CMap tables (`beginbfchar`/`beginbfrange`) across all PDF streams in O(N) time.
    Enables accurate cross-platform UTF-8 text extraction from subsetted academic/medical CID fonts.
    """
    cmap_2: dict[bytes, str] = {}
    cmap_1: dict[bytes, str] = {}
    for st in decoded_streams:
        c2, c1 = _parse_single_tounicode_cmap(st)
        for k, v in c2.items():
            cmap_2.setdefault(k, v)
        for k, v in c1.items():
            cmap_1.setdefault(k, v)
    return cmap_2, cmap_1


def _extract_pdf_font_cmaps(file_bytes: bytes) -> dict[bytes, tuple[dict[bytes, str], dict[bytes, str]]]:
    """
    Map PDF font resource names (e.g. `b'F1'`, `b'F2'`) to their isolated `/ToUnicode` CMap tables
    so subsetted multi-font PDFs do not suffer glyph collisions across fonts.
    """
    font_obj_to_tu: dict[int, int] = {}
    obj_spans: dict[int, tuple[int, int]] = {}
    ref_candidates: list[tuple[bytes, int]] = []

    obj_re = re.compile(rb"(?<![0-9])(\d+)\s+\d+\s+obj\b")
    tu_re = re.compile(rb"/ToUnicode\s+(\d+)\s+\d+\s+R\b")
    name_ref_re = re.compile(rb"/([A-Za-z0-9_.\-+]+)\s+(\d+)\s+\d+\s+R\b")

    for m in obj_re.finditer(file_bytes):
        obj_num = int(m.group(1))
        body_start = m.end()
        end_idx = file_bytes.find(b"endobj", body_start)
        if end_idx == -1:
            break
        obj_spans[obj_num] = (body_start, end_idx)
        st_idx = file_bytes.find(b"stream", body_start, end_idx)
        dict_part = file_bytes[body_start : (st_idx if st_idx != -1 else end_idx)]
        m_tu = tu_re.search(dict_part)
        if m_tu:
            font_obj_to_tu[obj_num] = int(m_tu.group(1))
        if b"/Font" in dict_part or b"/F" in dict_part:
            for nm in name_ref_re.finditer(dict_part):
                ref_candidates.append((nm.group(1), int(nm.group(2))))

    if not font_obj_to_tu:
        return {}

    tu_cache: dict[int, tuple[dict[bytes, str], dict[bytes, str]]] = {}
    font_cmaps: dict[bytes, tuple[dict[bytes, str], dict[bytes, str]]] = {}
    for font_name, target_obj in ref_candidates:
        tu_obj = font_obj_to_tu.get(target_obj)
        if tu_obj is None:
            continue
        if tu_obj not in tu_cache:
            span = obj_spans.get(tu_obj)
            if span is None:
                continue
            b_start, b_end = span
            s_idx = file_bytes.find(b"stream", b_start, b_end)
            if s_idx == -1:
                continue
            cur = s_idx + 6
            while cur < b_end and file_bytes[cur] in (32, 9):
                cur += 1
            if file_bytes[cur : cur + 2] == b"\r\n":
                st_start = cur + 2
            elif cur < b_end and file_bytes[cur] in (10, 13):
                st_start = cur + 1
            else:
                continue
            e_idx = file_bytes.find(b"endstream", st_start, b_end)
            if e_idx == -1:
                continue
            st_end = e_idx
            if st_end >= st_start + 2 and file_bytes[st_end - 2 : st_end] == b"\r\n":
                st_end -= 2
            elif st_end >= st_start + 1 and file_bytes[st_end - 1] in (10, 13):
                st_end -= 1
            raw_st = file_bytes[st_start:st_end]
            if len(raw_st) > MAX_PDF_STREAM_BYTES * 2:
                continue
            hdr = file_bytes[b_start:s_idx]
            dec = _decompress_pdf_stream(hdr, raw_st)
            if not dec:
                continue
            c2, c1 = _parse_single_tounicode_cmap(dec)
            if c2 or c1:
                tu_cache[tu_obj] = (c2, c1)
        if tu_obj in tu_cache:
            font_cmaps[font_name] = tu_cache[tu_obj]
    return font_cmaps


def _decode_pdf_hex_string(
    hex_bytes: bytes,
    cmap_2: dict[bytes, str],
    cmap_1: dict[bytes, str],
    max_chars: int = MAX_EXTRACTED_CHARS,
) -> str:
    budget = max(0, int(max_chars))
    if budget <= 0:
        return ""
    clean = re.sub(rb"[^0-9A-Fa-f]", b"", hex_bytes)
    if not clean:
        return ""
    if len(clean) % 2 == 1:
        clean += b"0"
    raw = bytes.fromhex(clean.decode("ascii"))
    if raw.startswith(b"\xfe\xff"):
        return raw[2 : 2 + budget * 2].decode("utf-16-be", errors="ignore")[:budget]
    if cmap_2 and len(raw) >= 2 and len(raw) % 2 == 0:
        out2: list[str] = []
        acc2 = 0
        hits = 0
        for i in range(0, len(raw), 2):
            if acc2 >= budget:
                break
            pair = raw[i : i + 2]
            if pair in cmap_2:
                val = cmap_2[pair]
                rem = budget - acc2
                if len(val) > rem:
                    val = val[:rem]
                out2.append(val)
                acc2 += len(val)
                hits += 1
            elif pair[0] == 0 and 32 <= pair[1] <= 126:
                out2.append(chr(pair[1]))
                acc2 += 1
        if hits > 0:
            return "".join(out2)
    if cmap_1:
        out1: list[str] = []
        acc1 = 0
        hits1 = 0
        for i in range(len(raw)):
            if acc1 >= budget:
                break
            b1 = raw[i : i + 1]
            if b1 in cmap_1:
                val1 = cmap_1[b1]
                rem1 = budget - acc1
                if len(val1) > rem1:
                    val1 = val1[:rem1]
                out1.append(val1)
                acc1 += len(val1)
                hits1 += 1
            elif 32 <= raw[i] <= 126:
                out1.append(chr(raw[i]))
                acc1 += 1
        if hits1 > 0:
            return "".join(out1)
    return raw[:budget].decode("cp1252", errors="ignore")[:budget]


def _tokenize_pdf_bt_block(
    block: bytes,
    cmap_2: dict[bytes, str],
    cmap_1: dict[bytes, str],
    start_idx: int = 0,
    max_chars: int = MAX_EXTRACTED_CHARS,
    font_cmaps: Optional[dict[bytes, tuple[dict[bytes, str], dict[bytes, str]]]] = None,
) -> tuple[list[str], int]:
    """
    Balanced-parenthesis PDF text-block tokenizer supporting nested parentheses in literal strings,
    brackets inside TJ literal strings (e.g. `[(Ref [12-16]) -200 (normal)] TJ`), hex strings,
    per-font CMap switching on `Tf`, kerning-aware word spacing, and context-aware `ET` termination.
    """
    n = len(block)
    i = max(0, int(start_idx))
    budget = max(0, int(max_chars))
    chars_used = 0
    operands: list[tuple[str, Any]] = []
    parts: list[str] = []
    cur_cmap_2 = cmap_2
    cur_cmap_1 = cmap_1

    def _read_literal(pos: int) -> tuple[bytes, int]:
        depth = 1
        pos += 1
        start = pos
        while pos < n and depth > 0:
            c = block[pos]
            if c == 92 and pos + 1 < n:
                pos += 2
                continue
            if c == 40:  # '('
                depth += 1
            elif c == 41:  # ')'
                depth -= 1
                if depth == 0:
                    return block[start:pos], pos + 1
            pos += 1
        return block[start:pos], pos

    def _read_hex(pos: int) -> tuple[bytes, int]:
        end = block.find(b">", pos + 1)
        if end == -1:
            return block[pos + 1 :], n
        return block[pos + 1 : end], end + 1

    while i < n and chars_used < budget:
        b = block[i]
        if b in (32, 9, 10, 13, 12, 0):
            i += 1
            continue
        if b == 37:  # '%' comment to EOL
            nl = block.find(b"\n", i + 1)
            i = n if nl == -1 else nl + 1
            continue
        if b == 40:  # '(' literal string
            raw_lit, i = _read_literal(i)
            rem_b = max(0, budget - chars_used)
            operands.append(("str", _decode_pdf_literal(raw_lit)[:rem_b]))
            continue
        if b == 47:  # '/' PDF name literal (e.g. /F1 for Tf font switch)
            j = i + 1
            while j < n and block[j] not in (32, 9, 10, 13, 12, 40, 41, 60, 62, 91, 93, 47, 37):
                j += 1
            operands.append(("name", block[i + 1 : j]))
            i = j
            continue
        if b == 60:  # '<' hex string or '<<' dict
            if i + 1 < n and block[i + 1] == 60:
                i += 2
                continue
            raw_hex, i = _read_hex(i)
            rem_b = max(0, budget - chars_used)
            operands.append(("str", _decode_pdf_hex_string(raw_hex, cur_cmap_2, cur_cmap_1, max_chars=rem_b)))
            continue
        if b == 91:  # '[' TJ array
            i += 1
            arr_items: list[tuple[str, Any]] = []
            arr_chars = 0
            arr_budget = max(0, budget - chars_used)
            while i < n:
                cb = block[i]
                if cb in (32, 9, 10, 13, 12, 0):
                    i += 1
                    continue
                if cb == 93:  # ']'
                    i += 1
                    break
                if cb == 40:
                    rl, i = _read_literal(i)
                    rem_arr = max(0, arr_budget - arr_chars)
                    if rem_arr > 0:
                        lit_s = _decode_pdf_literal(rl)[:rem_arr]
                        arr_items.append(("str", lit_s))
                        arr_chars += len(lit_s)
                elif cb == 60:
                    rh, i = _read_hex(i)
                    rem_arr = max(0, arr_budget - arr_chars)
                    if rem_arr > 0:
                        hex_s = _decode_pdf_hex_string(rh, cur_cmap_2, cur_cmap_1, max_chars=rem_arr)
                        arr_items.append(("str", hex_s))
                        arr_chars += len(hex_s)
                else:
                    j = i
                    while j < n and block[j] not in (32, 9, 10, 13, 12, 93, 40, 60):
                        j += 1
                    tok = block[i:j]
                    try:
                        arr_items.append(("num", float(tok)))
                    except ValueError:
                        pass
                    i = max(j, i + 1)
            operands.append(("arr", arr_items))
            continue
        # Identifier / operator / number
        j = i
        while j < n and block[j] not in (32, 9, 10, 13, 12, 40, 41, 60, 62, 91, 93, 47, 37):
            j += 1
        if j == i:
            i += 1
            continue
        word = block[i:j]
        i = j
        if word == b"ET":
            return parts, i
        if word in (b"Tj", b"'", b'"'):
            if operands and operands[-1][0] == "str":
                txt_v = operands[-1][1]
                if txt_v:
                    rem_b = max(0, budget - chars_used)
                    if len(txt_v) > rem_b:
                        txt_v = txt_v[:rem_b]
                    if txt_v:
                        parts.append(txt_v)
                        chars_used += len(txt_v)
            operands.clear()
        elif word == b"TJ":
            if operands and operands[-1][0] == "arr":
                seg_out: list[str] = []
                seg_len = 0
                rem_b = max(0, budget - chars_used)
                for kind, val in operands[-1][1]:
                    if seg_len >= rem_b:
                        break
                    if kind == "str":
                        piece = val[: rem_b - seg_len]
                        seg_out.append(piece)
                        seg_len += len(piece)
                    elif kind == "num" and val < -140.0 and seg_out and not seg_out[-1].endswith(" "):
                        seg_out.append(" ")
                        seg_len += 1
                if seg_out:
                    joined_seg = "".join(seg_out)
                    parts.append(joined_seg)
                    chars_used += len(joined_seg)
            operands.clear()
        elif word in (b"T*", b"Td", b"TD"):
            if parts and not parts[-1].endswith(" ") and chars_used < budget:
                parts.append(" ")
                chars_used += 1
            operands.clear()
        elif word == b"Tf":
            if font_cmaps:
                for kind, val in reversed(operands):
                    if kind == "name":
                        if val in font_cmaps:
                            cur_cmap_2, cur_cmap_1 = font_cmaps[val]
                        else:
                            cur_cmap_2, cur_cmap_1 = cmap_2, cmap_1
                        break
            operands.clear()
        elif word in (b"Tm", b"TL", b"Tc", b"Tw", b"Tz", b"Tr", b"Ts", b"rg", b"RG", b"g", b"G", b"cm", b"q", b"Q"):
            operands.clear()
        else:
            if len(operands) > 12:
                operands = operands[-6:]
    return parts, i


def _extract_pdf_text_pure_python(
    file_bytes: bytes,
    stop_event: Optional[threading.Event] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> list[str]:
    """
    Universal cross-platform pure-Python PDF text extractor (macOS, Windows, Linux — zero external dependencies):
    - Multi-filter decompression (/FlateDecode, /ASCII85Decode, /ASCIIHexDecode, PNG predictors)
    - /ToUnicode CMap decoding (beginbfchar / beginbfrange) for modern subsetted CID fonts
    - Balanced-parenthesis literal strings, hex strings, UTF-16BE, and kerning-aware TJ spacing
    - Aggregate decompression RAM ceiling (48 MB) and encrypted PDF detection.
    """
    _check_parse_stop(stop_event)
    if re.search(rb"/Encrypt\s+(?:\d+\s+\d+\s+R|<<|/Standard\b)", file_bytes):
        raise ValueError(
            tr(
                lang,
                it="Il file PDF è protetto da password/crittografia e non può essere letto.",
                en="The PDF file is password-protected or encrypted and cannot be read.",
                es="El archivo PDF está protegido con contraseña o cifrado y no se puede leer.",
                fr="Le fichier PDF est protégé par mot de passe ou chiffré et ne peut pas être lu.",
                de="Die PDF-Datei ist passwortgeschützt oder verschlüsselt und kann nicht gelesen werden.",
            )
        )

    pages_text: list[str] = []

    # Pass 1: O(N) linear scan for stream..endstream (immune to ReDoS) under 48 MB aggregate RAM cap
    decoded_streams: list[bytes] = []
    total_decompressed = 0
    pos = 0
    n_bytes = len(file_bytes)
    while pos < n_bytes and total_decompressed < MAX_TOTAL_PDF_DECOMPRESSED_BYTES:
        _check_parse_stop(stop_event)
        s_idx = file_bytes.find(b"stream", pos)
        if s_idx == -1:
            break
        # Ensure `stream` is not part of `endstream`
        if s_idx >= 3 and file_bytes[s_idx - 3 : s_idx] == b"end":
            pos = s_idx + 6
            continue
        cur = s_idx + 6
        while cur < n_bytes and file_bytes[cur] in (32, 9):
            cur += 1
        if cur < n_bytes and file_bytes[cur : cur + 2] == b"\r\n":
            body_start = cur + 2
        elif cur < n_bytes and file_bytes[cur] in (10, 13):
            body_start = cur + 1
        else:
            pos = s_idx + 6
            continue
        e_idx = file_bytes.find(b"endstream", body_start)
        if e_idx == -1:
            break
        pos = e_idx + 9
        body_end = e_idx
        if body_end >= 2 and file_bytes[body_end - 2 : body_end] == b"\r\n":
            body_end -= 2
        elif body_end >= 1 and file_bytes[body_end - 1] in (10, 13):
            body_end -= 1

        header_window = file_bytes[max(0, s_idx - 340) : s_idx]
        if b"/Subtype" in header_window and any(
            skip_tag in header_window for skip_tag in (b"/Image", b"/Type1C", b"/OpenType", b"/XML")
        ):
            continue
        if b"/Length1" in header_window or b"/Metadata" in header_window:
            continue
        raw_stream = file_bytes[body_start:body_end]
        if len(raw_stream) > MAX_PDF_STREAM_BYTES * 2:
            continue
        data = _decompress_pdf_stream(header_window, raw_stream)
        if data:
            total_decompressed += len(data)
            decoded_streams.append(data)

    _check_parse_stop(stop_event)
    cmap_2, cmap_1 = _extract_pdf_tounicode_cmaps(decoded_streams)
    font_cmaps = _extract_pdf_font_cmaps(file_bytes)

    # Pass 2: O(N) linear scan for BT..ET blocks using balanced tokenizer + per-font CMaps
    buf_chunks: list[str] = []
    total_chars = 0
    for data in decoded_streams:
        _check_parse_stop(stop_event)
        if total_chars >= MAX_EXTRACTED_CHARS or len(buf_chunks) >= MAX_PDF_PAGES:
            break
        if b"BT" not in data or (b"Tj" not in data and b"TJ" not in data and b"'" not in data):
            continue
        stream_lines: list[str] = []
        d_len = len(data)
        b_pos = 0
        while b_pos < d_len and total_chars < MAX_EXTRACTED_CHARS:
            _check_parse_stop(stop_event)
            bt_idx = data.find(b"BT", b_pos)
            if bt_idx == -1:
                break
            prev_ok = bt_idx == 0 or data[bt_idx - 1] in (32, 9, 10, 13, 12, 47, 93, 41)
            next_ok = (bt_idx + 2 < d_len) and data[bt_idx + 2] in (32, 9, 10, 13, 12, 47)
            if not (prev_ok and next_ok):
                b_pos = bt_idx + 2
                continue
            rem_chars = max(0, MAX_EXTRACTED_CHARS - total_chars)
            parts, next_pos = _tokenize_pdf_bt_block(
                data,
                cmap_2,
                cmap_1,
                start_idx=bt_idx + 2,
                max_chars=rem_chars,
                font_cmaps=font_cmaps,
            )
            b_pos = max(next_pos, bt_idx + 2)
            line = " ".join(p.strip() for p in parts if p.strip()).strip()
            if line and len(re.findall(r"[A-Za-zÀ-ú0-9]", line)) >= 2:
                if len(line) > rem_chars:
                    line = line[:rem_chars]
                stream_lines.append(line)
                total_chars += len(line)
        if stream_lines:
            joined = "\n".join(stream_lines)
            buf_chunks.append(joined)

    if buf_chunks:
        pages_text = buf_chunks
    return pages_text


def _resolve_pdftotext_bin() -> str | None:
    """Resolve an absolute path to `pdftotext` (with macOS Homebrew/usr-local fallback)."""
    found = shutil.which("pdftotext")
    if found:
        try:
            return str(Path(found).resolve())
        except OSError:
            return os.path.abspath(found)
    if sys.platform == "darwin":
        for candidate in ("/opt/homebrew/bin/pdftotext", "/usr/local/bin/pdftotext"):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def _parse_pdf(
    filename: str,
    file_bytes: bytes,
    file_hash: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> ParsedDocument:
    _check_parse_stop(stop_event)
    pages: list[ParsedPage] = []
    raw_chapters: list[dict[str, int | str]] = []

    # 1. Try PyMuPDF (fitz) if present
    pymupdf = None
    try:
        import pymupdf as _pm  # type: ignore

        pymupdf = _pm
    except ImportError:
        try:
            import fitz as _pm  # type: ignore

            pymupdf = _pm
        except ImportError:
            pymupdf = None

    if pymupdf is not None:
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                if getattr(doc, "needs_pass", False):
                    raise ValueError(
                        tr(
                            lang,
                            it=f"Il file PDF '{filename}' è protetto da password e non può essere importato.",
                            en=f"The PDF file '{filename}' is password-protected and cannot be imported.",
                            es=f"El archivo PDF '{filename}' está protegido con contraseña y no se puede importar.",
                            fr=f"Le fichier PDF '{filename}' est protégé par mot de passe et ne peut pas être importé.",
                            de=f"Die PDF-Datei '{filename}' ist passwortgeschützt und kann nicht importiert werden.",
                        )
                    )
                total_pages = min(len(doc), MAX_PDF_PAGES)
                try:
                    for level, title, page_num in (doc.get_toc(simple=True) or []):
                        if level <= 3 and 1 <= page_num <= total_pages and _is_valid_chapter_title(title):
                            raw_chapters.append({"title": re.sub(r"\s+", " ", title).strip(), "page": int(page_num)})
                except Exception:
                    pass
                acc_chars = 0
                for idx in range(total_pages):
                    _check_parse_stop(stop_event)
                    if acc_chars >= MAX_EXTRACTED_CHARS:
                        break
                    cleaned = _clean_page_text(doc.load_page(idx).get_text("text") or "")
                    acc_chars += len(cleaned)
                    headings = _detect_headings_in_lines(cleaned)
                    if len(raw_chapters) < 5:
                        for h in headings:
                            raw_chapters.append({"title": h, "page": idx + 1})
                    pages.append(ParsedPage(page_num=idx + 1, text=cleaned, headings=headings))
                    if progress_callback and ((idx + 1) % 10 == 0 or (idx + 1) == total_pages):
                        progress_callback(idx + 1, total_pages)
            if any(p.text for p in pages):
                return ParsedDocument(filename, file_hash, max(len(pages), 1), pages, _deduplicate_chapters(raw_chapters))
            pages.clear()
            raw_chapters.clear()
        except (ValueError, ParsingCancelledError):
            raise
        except Exception:
            pages.clear()
            raw_chapters.clear()

    # 2. Try pypdf / PyPDF2 if installed (bounded by MAX_PDF_PAGES & MAX_EXTRACTED_CHARS)
    raw_page_texts: list[str] = []
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            _check_parse_stop(stop_event)
            mod = __import__(mod_name)
            reader = mod.PdfReader(io.BytesIO(file_bytes))
            if getattr(reader, "is_encrypted", False):
                raise ValueError(
                    tr(
                        lang,
                        it=f"Il file PDF '{filename}' è protetto da password e non può essere importato.",
                        en=f"The PDF file '{filename}' is password-protected and cannot be imported.",
                        es=f"El archivo PDF '{filename}' está protegido con contraseña y no se puede importar.",
                        fr=f"Le fichier PDF '{filename}' est protégé par mot de passe et ne peut pas être importé.",
                        de=f"Die PDF-Datei '{filename}' ist passwortgeschützt und kann nicht importiert werden.",
                    )
                )
            acc_p = 0
            for p_idx, p in enumerate(reader.pages):
                _check_parse_stop(stop_event)
                if p_idx >= MAX_PDF_PAGES or acc_p >= MAX_EXTRACTED_CHARS:
                    break
                txt_p = p.extract_text() or ""
                acc_p += len(txt_p)
                raw_page_texts.append(txt_p)
            break
        except (ValueError, ParsingCancelledError):
            raise
        except Exception:
            continue

    # 3. Try system `pdftotext` CLI via stdin streaming (zero tempfiles, absolute binary path, bounded stdout & deadline)
    pdftotext_bin = _resolve_pdftotext_bin() if not any(t.strip() for t in raw_page_texts) else None
    if not any(t.strip() for t in raw_page_texts) and pdftotext_bin:
        _check_parse_stop(stop_event)
        proc = None
        stdin_thread: threading.Thread | None = None
        try:
            import time as _time

            popen_kwargs: dict[str, Any] = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.DEVNULL,
            }
            no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if no_win:
                popen_kwargs["creationflags"] = no_win
            proc = subprocess.Popen([pdftotext_bin, "-", "-"], **popen_kwargs)

            def _safe_kill() -> None:
                try:
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                except OSError:
                    pass

            def _feed_stdin() -> None:
                assert proc is not None and proc.stdin is not None
                try:
                    view = memoryview(file_bytes)
                    step = 65536
                    for off in range(0, len(view), step):
                        if stop_event is not None and stop_event.is_set():
                            break
                        proc.stdin.write(view[off : off + step])
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass

            stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
            stdin_thread.start()

            kill_timer = threading.Timer(30.0, _safe_kill)
            kill_timer.daemon = True
            kill_timer.start()
            stop_done = threading.Event()
            stop_watcher: threading.Thread | None = None
            if stop_event is not None:

                def _watch_stop() -> None:
                    while not stop_done.is_set():
                        if stop_event.wait(0.1):
                            _safe_kill()
                            break

                stop_watcher = threading.Thread(target=_watch_stop, daemon=True)
                stop_watcher.start()
            out_buf = bytearray()
            dl = _time.monotonic() + 30.0
            try:
                assert proc.stdout is not None
                while len(out_buf) < MAX_EXTRACTED_CHARS:
                    if stop_event is not None and stop_event.is_set():
                        _safe_kill()
                        raise ParsingCancelledError("Document parsing cancelled.")
                    if _time.monotonic() > dl:
                        _safe_kill()
                        break
                    chunk = proc.stdout.read(65536)
                    if stop_event is not None and stop_event.is_set():
                        _safe_kill()
                        raise ParsingCancelledError("Document parsing cancelled.")
                    if not chunk:
                        break
                    out_buf.extend(chunk[: MAX_EXTRACTED_CHARS - len(out_buf)])
                if len(out_buf) >= MAX_EXTRACTED_CHARS:
                    _safe_kill()
            finally:
                stop_done.set()
                kill_timer.cancel()
                if stop_watcher is not None:
                    stop_watcher.join(timeout=0.5)
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    _safe_kill()
                    try:
                        proc.wait(timeout=1)
                    except Exception:
                        pass
                if stdin_thread is not None:
                    stdin_thread.join(timeout=1.0)
            if out_buf:
                decoded = out_buf.decode("utf-8", errors="replace")
                raw_page_texts = [seg for seg in decoded.split("\f") if seg.strip()][:MAX_PDF_PAGES]
        except ParsingCancelledError:
            raise
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass

    # 4. Pure-Python PDF text stream extractor fallback
    if not any(t.strip() for t in raw_page_texts):
        raw_page_texts = _extract_pdf_text_pure_python(file_bytes, stop_event=stop_event, lang=lang)

    total = max(len(raw_page_texts), 1)
    for idx, raw_t in enumerate(raw_page_texts):
        _check_parse_stop(stop_event)
        cleaned = _clean_page_text(raw_t)
        headings = _detect_headings_in_lines(cleaned)
        for h in headings:
            raw_chapters.append({"title": h, "page": idx + 1})
        pages.append(ParsedPage(page_num=idx + 1, text=cleaned, headings=headings))
        if progress_callback:
            progress_callback(idx + 1, total)

    if not pages:
        pages.append(ParsedPage(page_num=1, text="", headings=[]))
    return ParsedDocument(filename, file_hash, len(pages), pages, _deduplicate_chapters(raw_chapters))


def _extract_docx_elem_text(elem: ET.Element) -> str:
    parts: list[str] = []
    for node in elem.iter():
        local = node.tag.split("}")[-1]
        if local == "t" and node.text:
            parts.append(node.text)
        elif local in ("br", "cr"):
            parts.append("\n")
        elif local == "tab":
            parts.append(" ")
    return "".join(parts)


def _parse_docx(
    filename: str,
    file_bytes: bytes,
    file_hash: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> ParsedDocument:
    """Zero-dependency native DOCX parser via stdlib zipfile + XML ElementTree."""
    _check_parse_stop(stop_event)
    blocks: list[tuple[str, Optional[str]]] = []
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(
                tr(
                    lang,
                    it=f"File DOCX non valido: '{filename}' non contiene word/document.xml.",
                    en=f"Invalid DOCX file: '{filename}' does not contain word/document.xml.",
                    es=f"Archivo DOCX no válido: '{filename}' no contiene word/document.xml.",
                    fr=f"Fichier DOCX invalide : '{filename}' ne contient pas word/document.xml.",
                    de=f"Ungültige DOCX-Datei: '{filename}' enthält kein word/document.xml.",
                )
            )
        info = zf.getinfo("word/document.xml")
        docx_limit_msg = tr(
            lang,
            it=f"Il documento DOCX '{filename}' supera il limite massimo di contenuto estraibile.",
            en=f"The DOCX document '{filename}' exceeds the maximum extractable content limit.",
            es=f"El documento DOCX '{filename}' supera el límite máximo de contenido extraíble.",
            fr=f"Le document DOCX '{filename}' dépasse la limite maximale de contenu extractible.",
            de=f"Das DOCX-Dokument '{filename}' überschreitet das maximale Limit für extrahierbare Inhalte.",
        )
        if info.file_size > MAX_DOCX_XML_BYTES:
            raise ValueError(docx_limit_msg)
        with zf.open(info, "r") as zfp:
            xml_bytes = zfp.read(MAX_DOCX_XML_BYTES + 1)
        if len(xml_bytes) > MAX_DOCX_XML_BYTES:
            raise ValueError(docx_limit_msg)

    # Block XML DOCTYPE/ENTITY at any offset and in any XML encoding (UTF-8, UTF-16, etc.) via stdlib Expat
    from xml.parsers import expat

    expat_parser = expat.ParserCreate()

    def _reject_dtd(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError(
            tr(
                lang,
                it=f"File DOCX '{filename}' rifiutato: dichiarazioni XML DOCTYPE/ENTITY non consentite.",
                en=f"DOCX file '{filename}' rejected: XML DOCTYPE/ENTITY declarations are not allowed.",
                es=f"Archivo DOCX '{filename}' rechazado: no se permiten declaraciones XML DOCTYPE/ENTITY.",
                fr=f"Fichier DOCX '{filename}' refusé : les déclarations XML DOCTYPE/ENTITY ne sont pas autorisées.",
                de=f"DOCX-Datei '{filename}' abgelehnt: XML-DOCTYPE/ENTITY-Deklarationen sind nicht zulässig.",
            )
        )

    expat_parser.StartDoctypeDeclHandler = _reject_dtd
    expat_parser.EntityDeclHandler = _reject_dtd
    expat_parser.UnparsedEntityDeclHandler = _reject_dtd
    expat_parser.NotationDeclHandler = _reject_dtd
    expat_parser.ExternalEntityRefHandler = lambda *_a, **_kw: _reject_dtd()
    try:
        expat_parser.Parse(xml_bytes, True)
    except expat.ExpatError:
        pass

    root = ET.fromstring(xml_bytes)
    # Detect WordprocessingML namespace dynamically (supports both Transitional and Strict OOXML!)
    w_ns = root.tag[1 : root.tag.index("}")] if root.tag.startswith("{") and "}" in root.tag else ns["w"]
    dyn_ns = {"w": w_ns}
    body = root.find("w:body", dyn_ns)
    if body is None:
        body = root

    MAX_DOCX_NESTING_DEPTH = 64
    total_chars = 0
    stack: list[tuple[ET.Element, int]] = [(child, 1) for child in reversed(list(body))]
    while stack and total_chars < MAX_EXTRACTED_CHARS:
        _check_parse_stop(stop_event)
        child, depth = stack.pop()
        tag_local = child.tag.split("}")[-1]
        if tag_local == "p":
            txt = _extract_docx_elem_text(child).strip()
            if not txt:
                continue
            rem_chars = MAX_EXTRACTED_CHARS - total_chars
            if len(txt) > rem_chars:
                txt = txt[:rem_chars]
            p_style = child.find("./w:pPr/w:pStyle", dyn_ns)
            style_val = ""
            if p_style is not None:
                style_val = (
                    p_style.attrib.get(f"{{{w_ns}}}val")
                    or p_style.attrib.get("val")
                    or ""
                ).lower()
            heading_title: Optional[str] = None
            if "heading" in style_val or "titolo" in style_val or style_val in ("title", "subtitle"):
                if _is_valid_chapter_title(txt):
                    heading_title = txt
            else:
                detected = _detect_headings_in_lines(txt)
                if detected:
                    heading_title = detected[0]
            blocks.append((txt, heading_title))
            total_chars += len(txt)
        elif tag_local == "tbl":
            rows_txt: list[str] = []
            for tr_elem in child.findall("./w:tr", dyn_ns):
                cells: list[str] = []
                for tc in tr_elem.findall("./w:tc", dyn_ns):
                    c_txt = " ".join(_extract_docx_elem_text(tc).split()).strip()
                    if c_txt:
                        cells.append(c_txt)
                if cells:
                    rows_txt.append(" | ".join(cells))
            if rows_txt:
                tbl_txt = "\n".join(rows_txt)
                rem_chars = MAX_EXTRACTED_CHARS - total_chars
                if len(tbl_txt) > rem_chars:
                    tbl_txt = tbl_txt[:rem_chars]
                if tbl_txt:
                    blocks.append((tbl_txt, None))
                    total_chars += len(tbl_txt)
        elif tag_local in ("sdt", "sdtContent"):
            if depth < MAX_DOCX_NESTING_DEPTH:
                for sub in reversed(list(child)):
                    stack.append((sub, depth + 1))

    pages: list[ParsedPage] = []
    raw_chapters: list[dict[str, int | str]] = []
    curr_lines: list[str] = []
    curr_headings: list[str] = []
    curr_len = 0
    page_num = 1

    for txt, heading in blocks:
        _check_parse_stop(stop_event)
        if heading:
            curr_headings.append(heading)
            raw_chapters.append({"title": heading, "page": page_num})
        curr_lines.append(txt)
        curr_len += len(txt) + 1
        if curr_len >= 2800:
            pages.append(ParsedPage(page_num=page_num, text="\n\n".join(curr_lines), headings=curr_headings))
            page_num += 1
            curr_lines, curr_headings, curr_len = [], [], 0

    if curr_lines or not pages:
        pages.append(ParsedPage(page_num=page_num, text="\n\n".join(curr_lines), headings=curr_headings))
    if progress_callback:
        progress_callback(len(pages), len(pages))

    return ParsedDocument(filename, file_hash, len(pages), pages, _deduplicate_chapters(raw_chapters))


def _decode_text_bytes(file_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def _parse_text_or_markdown(
    filename: str,
    file_bytes: bytes,
    file_hash: str,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> ParsedDocument:
    _check_parse_stop(stop_event)
    full_text = _decode_text_bytes(file_bytes).replace("\r\n", "\n").replace("\r", "\n")
    if len(full_text) > MAX_EXTRACTED_CHARS:
        full_text = full_text[:MAX_EXTRACTED_CHARS]
    if "\f" in full_text:
        raw_segments = full_text.split("\f")
    else:
        raw_segments = []
        buf: list[str] = []
        buf_len = 0
        for p in full_text.split("\n\n"):
            if not p.strip():
                continue
            buf.append(p.strip())
            buf_len += len(p) + 2
            if buf_len >= 2800:
                raw_segments.append("\n\n".join(buf))
                buf, buf_len = [], 0
        if buf or not raw_segments:
            raw_segments.append("\n\n".join(buf))

    pages: list[ParsedPage] = []
    raw_chapters: list[dict[str, int | str]] = []
    md_heading_re = re.compile(r"^#{1,3}\s+(.+)$")

    for idx, seg in enumerate(raw_segments):
        _check_parse_stop(stop_event)
        page_num = idx + 1
        headings: list[str] = []
        for line in seg.split("\n"):
            m_md = md_heading_re.match(line.strip())
            if m_md:
                h_title = m_md.group(1).strip(" #*")
                if _is_valid_chapter_title(h_title):
                    headings.append(h_title)
                    raw_chapters.append({"title": h_title, "page": page_num})
        if not headings:
            for h in _detect_headings_in_lines(seg):
                headings.append(h)
                raw_chapters.append({"title": h, "page": page_num})
        pages.append(ParsedPage(page_num=page_num, text=_clean_page_text(seg), headings=headings))

    if progress_callback:
        progress_callback(len(pages), len(pages))
    return ParsedDocument(filename, file_hash, len(pages), pages, _deduplicate_chapters(raw_chapters))


def parse_document(
    filename: str,
    file_bytes: bytes,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_event: Optional[threading.Event] = None,
    lang: str = DEFAULT_LANGUAGE,
) -> ParsedDocument:
    _check_parse_stop(stop_event)
    if len(file_bytes) > MAX_DOCUMENT_BYTES:
        max_mb = MAX_DOCUMENT_BYTES // (1024 * 1024)
        raise ValueError(
            tr(
                lang,
                it=f"Il file '{filename}' supera la dimensione massima supportata ({max_mb} MB).",
                en=f"File '{filename}' exceeds the maximum supported size ({max_mb} MB).",
                es=f"El archivo '{filename}' supera el tamaño máximo admitido ({max_mb} MB).",
                fr=f"Le fichier '{filename}' dépasse la taille maximale prise en charge ({max_mb} Mo).",
                de=f"Die Datei '{filename}' überschreitet die maximal unterstützte Größe ({max_mb} MB).",
            )
        )
    file_hash = compute_bytes_hash(file_bytes)
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(filename, file_bytes, file_hash, progress_callback, stop_event=stop_event, lang=lang)
    if ext == ".docx":
        return _parse_docx(filename, file_bytes, file_hash, progress_callback, stop_event=stop_event, lang=lang)
    if ext in {".txt", ".md", ".markdown"}:
        return _parse_text_or_markdown(filename, file_bytes, file_hash, progress_callback, stop_event=stop_event)
    raise ValueError(
        tr(
            lang,
            it=f"Formato file non supportato: '{ext}'. Formati ammessi: PDF, DOCX, TXT, MD.",
            en=f"Unsupported file format: '{ext}'. Allowed formats: PDF, DOCX, TXT, MD.",
            es=f"Formato de archivo no admitido: '{ext}'. Formatos permitidos: PDF, DOCX, TXT, MD.",
            fr=f"Format de fichier non pris en charge : '{ext}'. Formats autorisés : PDF, DOCX, TXT, MD.",
            de=f"Nicht unterstütztes Dateiformat: '{ext}'. Zulässige Formate: PDF, DOCX, TXT, MD.",
        )
    )
