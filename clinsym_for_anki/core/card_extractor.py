"""
Smart Anki Flashcard & Note Extractor for ClinSym for Anki.
Reads selected cards/notes from Anki's Browser (`browser.selectedCards()` / `browser.selectedNotes()`),
cleanly strips HTML/sound/LaTeX noise, preserves Cloze deletion targets, deduplicates sibling cards,
and supports board-style filtering & smart sampling for Qbank sessions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import html
import random
import re
from typing import Any

from .logging_utils import log_exception


CLOZE_RE = re.compile(r"\{\{c(\d+)::((?:[^{}:]|:(?!:)|\{[^{}]*\})*?)(?:::((?:[^{}]|\{[^{}]*\})*?))?\}\}", re.DOTALL)
SOUND_RE = re.compile(r"\[sound:[^\]]+\]", re.IGNORECASE)
IMG_RE = re.compile(r"<img[^>]+>", re.IGNORECASE)
STYLE_SCRIPT_RE = re.compile(r"<(?:style|script)[^>]*>.*?</(?:style|script)>", re.DOTALL | re.IGNORECASE)
BR_BLOCK_RE = re.compile(r"<(?:/?(?:br|p|div|li|tr|h[1-6]|hr)[^>]*)>", re.IGNORECASE)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


_CLOZE_OPEN_RE = re.compile(r"\{\{c(\d+)::")


def _iter_cloze_spans(text: str) -> list[tuple[int, int, int, str]]:
    """Find all Anki cloze spans (including nested AnKing clozes) via balanced-brace scanning.

    Returns list of `(start, end, cloze_index, body_without_hint)`.
    """
    spans: list[tuple[int, int, int, str]] = []
    if not text or "{{c" not in text:
        return spans
    n = len(text)
    for m in _CLOZE_OPEN_RE.finditer(text):
        start = m.start()
        c_idx = int(m.group(1))
        body_start = m.end()
        pos = body_start
        brace_depth = 2
        top_hint_sep: int | None = None
        while pos < n:
            ch = text[pos]
            if brace_depth == 2 and top_hint_sep is None and ch == ":" and pos + 1 < n and text[pos + 1] == ":":
                top_hint_sep = pos
                pos += 2
                continue
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth == 0:
                    end = pos + 1
                    close_start = pos - 1
                    body_end = top_hint_sep if top_hint_sep is not None else close_start
                    spans.append((start, end, c_idx, text[body_start:body_end]))
                    break
            pos += 1
    return spans


def _unwrap_nested_clozes(text: str) -> str:
    """Resolve arbitrarily nested `{{cN::answer[::hint]}}` markup to clean answer text."""
    cur = text
    for _ in range(12):
        if "{{c" not in cur:
            break
        nxt = CLOZE_RE.sub(lambda m: (m.group(2) or "").strip(), cur)
        if nxt == cur:
            spans = _iter_cloze_spans(cur)
            if not spans:
                break
            # Replace innermost-first (largest start index with no nested span inside it)
            replaced = False
            for st, en, _ci, body in sorted(spans, key=lambda x: (x[1] - x[0], x[0])):
                if "{{c" not in body:
                    cur = cur[:st] + body.strip() + cur[en:]
                    replaced = True
                    break
            if not replaced:
                break
        else:
            cur = nxt
    return cur


def strip_anki_html(raw: str) -> str:
    """Convert Anki field HTML to clean clinical text while resolving Cloze markup."""
    if not raw:
        return ""
    txt = str(raw)
    txt = STYLE_SCRIPT_RE.sub(" ", txt)
    txt = COMMENT_RE.sub(" ", txt)
    txt = SOUND_RE.sub(" ", txt)
    txt = IMG_RE.sub(" ", txt)
    txt = BR_BLOCK_RE.sub("\n", txt)
    txt = TAG_RE.sub(" ", txt)
    txt = html.unescape(txt)
    # Resolve Cloze syntax (including nested AnKing clozes) {{c1::answer::hint}} -> answer
    txt = _unwrap_nested_clozes(txt)
    # Clean whitespace preserving paragraph breaks
    lines = [" ".join(ln.split()).strip() for ln in txt.splitlines()]
    cleaned = "\n".join(ln for ln in lines if ln)
    return cleaned.strip()


def extract_cloze_targets(raw_fields: dict[str, str], active_ord: int | None = None) -> list[str]:
    """Extract the exact clozed medical facts (`{{cN::target}}`) being tested by this card."""
    all_targets: list[str] = []
    ord_targets: list[str] = []
    target_ord = (active_ord + 1) if (active_ord is not None and active_ord >= 0) else None

    for val in raw_fields.values():
        if not val or "{{c" not in val:
            continue
        for _st, _en, c_idx, raw_body in _iter_cloze_spans(val):
            ans = strip_anki_html(raw_body)
            if not ans or len(ans) < 2:
                continue
            if ans not in all_targets:
                all_targets.append(ans)
            if target_ord is not None and c_idx == target_ord and ans not in ord_targets:
                ord_targets.append(ans)

    return ord_targets if ord_targets else all_targets[:6]


def classify_card_state(queue: int, card_type: int, ivl: int, lapses: int) -> str:
    """Classify underlying card maturity strictly from `(card_type, ivl)` orthogonal to suspended/buried queue flags."""
    _ = (queue, lapses)
    if card_type == 0:
        return "new"
    if card_type in (1, 3):
        return "learning"
    if ivl >= 21:
        return "mature"
    return "young"


@dataclass
class ExtractedCard:
    cid: int
    nid: int
    deck_name: str
    model_name: str
    tags: list[str] = field(default_factory=list)
    front_text: str = ""
    back_text: str = ""
    extra_text: str = ""
    cloze_targets: list[str] = field(default_factory=list)
    full_text: str = ""
    topic_hint: str = ""
    card_state: str = "new"  # new | learning | young | mature (orthogonal to is_suspended/is_buried)
    is_suspended: bool = False
    is_buried: bool = False
    lapses: int = 0
    reps: int = 0
    ivl: int = 0

    def __post_init__(self) -> None:
        if self.card_state == "suspended":
            self.is_suspended = True
            self.card_state = "mature" if self.ivl >= 21 else ("young" if self.ivl > 0 else ("learning" if self.reps > 0 else "new"))
        elif self.card_state == "buried":
            self.is_buried = True
            self.card_state = "mature" if self.ivl >= 21 else ("young" if self.ivl > 0 else ("learning" if self.reps > 0 else "new"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExtractedCard":
        src = d if isinstance(d, dict) else {}
        def _si(val: Any, default: int = 0) -> int:
            try:
                return int(val)
            except (ValueError, TypeError):
                return default
        raw_state = str(src.get("card_state") or "new")
        is_susp = bool(src["is_suspended"]) if "is_suspended" in src else (raw_state == "suspended")
        is_bur = bool(src["is_buried"]) if "is_buried" in src else (raw_state == "buried")
        ivl_v = _si(src.get("ivl"), 0)
        reps_v = _si(src.get("reps"), 0)
        if raw_state in ("suspended", "buried"):
            raw_state = "mature" if ivl_v >= 21 else ("young" if ivl_v > 0 else ("learning" if reps_v > 0 else "new"))
        return cls(
            cid=_si(src.get("cid"), 0),
            nid=_si(src.get("nid"), 0),
            deck_name=str(src.get("deck_name") or ""),
            model_name=str(src.get("model_name") or "Basic"),
            tags=[str(t) for t in (src.get("tags") or [])] if isinstance(src.get("tags"), list) else [],
            front_text=str(src.get("front_text") or ""),
            back_text=str(src.get("back_text") or ""),
            extra_text=str(src.get("extra_text") or ""),
            cloze_targets=[str(c) for c in (src.get("cloze_targets") or [])] if isinstance(src.get("cloze_targets"), list) else [],
            full_text=str(src.get("full_text") or ""),
            topic_hint=str(src.get("topic_hint") or "Medicina Clinica"),
            card_state=raw_state,
            is_suspended=is_susp,
            is_buried=is_bur,
            lapses=_si(src.get("lapses"), 0),
            reps=reps_v,
            ivl=ivl_v,
        )


def _infer_topic_hint(deck_name: str, tags: list[str], front: str, cloze_targets: list[str]) -> str:
    # Prefer the most specific medical tag (e.g. "SSM::Cardiologia::STEMI" -> "STEMI")
    for tg in tags:
        low = tg.lower()
        if low.startswith(("clinsym::", "leech", "marked", "anki", "flag")):
            continue
        parts = [p.replace("_", " ").strip() for p in tg.split("::") if p.strip()]
        if parts:
            leaf = parts[-1]
            if len(leaf) >= 3:
                return leaf[:80]
    # Otherwise use deepest subdeck name if meaningful
    deck_parts = [p.strip() for p in deck_name.split("::") if p.strip()]
    if deck_parts and deck_parts[-1].lower() not in ("default", "predefinito"):
        return deck_parts[-1][:80]
    if cloze_targets:
        return cloze_targets[0][:80]
    first_line = (front.splitlines()[0] if front else "").strip()
    return first_line[:80] or "Medicina Clinica"


def _extract_fields_structured(
    field_names: list[str],
    field_values: list[str],
    card_ord: int = 0,
) -> tuple[str, str, str, list[str], str]:
    raw_map: dict[str, str] = {}
    clean_map: dict[str, str] = {}
    for name, val in zip(field_names, field_values):
        raw_map[name] = str(val or "")
        c_txt = strip_anki_html(str(val or ""))
        if c_txt:
            clean_map[name] = c_txt

    cloze_targets = extract_cloze_targets(raw_map, active_ord=card_ord)

    front_keys = ("front", "fronte", "text", "testo", "question", "domanda", "header", "cloze")
    back_keys = ("back", "retro", "answer", "risposta", "back extra", "extra", "spiegazione")
    skip_keys = ("amboss", "first aid", "sketchy", "pixorize", "id", "nid", "cid", "image", "occlusion", "masks", "svg")

    front_parts: list[str] = []
    back_parts: list[str] = []
    extra_parts: list[str] = []

    for name, val in clean_map.items():
        nl = name.lower().strip()
        if any(sk == nl or nl.startswith(sk + " ") for sk in skip_keys):
            continue
        if any(fk in nl for fk in front_keys) and not any(bk in nl for bk in ("back extra", "extra")):
            front_parts.append(val)
        elif any(bk in nl for bk in back_keys):
            back_parts.append(val)
        else:
            extra_parts.append(f"{name}: {val}")

    # Fallback if custom note type uses non-standard field names
    if not front_parts and clean_map:
        vals = list(clean_map.values())
        front_parts = [vals[0]]
        if len(vals) > 1 and not back_parts:
            back_parts = vals[1:3]
        if len(vals) > 3 and not extra_parts:
            extra_parts = vals[3:5]

    front_text = "\n".join(front_parts).strip()
    back_text = "\n".join(back_parts).strip()
    extra_text = "\n".join(extra_parts[:4]).strip()

    full_blocks: list[str] = []
    if front_text:
        full_blocks.append(f"Fronte / Testo: {front_text}")
    if back_text:
        full_blocks.append(f"Retro / Extra: {back_text}")
    if extra_text:
        full_blocks.append(f"Note aggiuntive: {extra_text}")
    if cloze_targets:
        full_blocks.append("Concetti chiave (Cloze): " + " | ".join(cloze_targets))

    full_text = "\n".join(full_blocks).strip()[:3200]
    return front_text[:1400], back_text[:1400], extra_text[:900], cloze_targets, full_text


def extract_cards_from_anki_collection(
    col: Any,
    card_ids: list[int] | None = None,
    note_ids: list[int] | None = None,
    deduplicate_notes: bool = True,
) -> list[ExtractedCard]:
    """
    Extract structured clinical flashcards from Anki's `mw.col` using selected `card_ids`
    (or `note_ids` when in Notes mode in the Browser).
    """
    if col is None:
        return []

    resolved_cids: list[int] = list(card_ids or [])
    if not resolved_cids and note_ids:
        for nid in note_ids:
            try:
                note = col.get_note(nid)
                note_cids = note.card_ids() if hasattr(note, "card_ids") else [c.id for c in note.cards()]
                if not note_cids:
                    continue
                if deduplicate_notes:
                    resolved_cids.extend(int(c) for c in note_cids)
                else:
                    # Pick first non-suspended sibling when not deduplicating
                    chosen_cid = int(note_cids[0])
                    for cand_cid in note_cids:
                        try:
                            if int(getattr(col.get_card(cand_cid), "queue", 0) or 0) != -1:
                                chosen_cid = int(cand_cid)
                                break
                        except Exception:
                            continue
                    resolved_cids.append(chosen_cid)
            except Exception:
                continue

    extracted: list[ExtractedCard] = []
    by_nid: dict[int, ExtractedCard] = {}
    deck_name_cache: dict[int, str] = {}
    model_cache: dict[Any, tuple[str, list[str]]] = {}

    for cid in resolved_cids:
        try:
            card = col.get_card(cid)
            note = card.note()
            nid = int(note.id)

            lapses = int(getattr(card, "lapses", 0) or 0)
            reps = int(getattr(card, "reps", 0) or 0)
            ivl = int(getattr(card, "ivl", 0) or 0)
            queue = int(getattr(card, "queue", 0) or 0)
            ctype = int(getattr(card, "type", 0) or 0)
            is_susp = queue == -1
            is_bur = queue in (-2, -3)
            c_state = classify_card_state(queue, ctype, ivl, lapses)

            mid = getattr(note, "mid", None)
            if mid is not None and mid in model_cache:
                model_name, field_names = model_cache[mid]
            else:
                model = note.note_type() if hasattr(note, "note_type") else note.model()
                model_name = str((model or {}).get("name") or "Basic")
                field_names = [str(f.get("name") or f"Field{i}") for i, f in enumerate((model or {}).get("flds") or [])]
                if mid is not None:
                    model_cache[mid] = (model_name, field_names)

            if deduplicate_notes and nid in by_nid:
                existing = by_nid[nid]
                field_values = list(note.fields)
                if any("{{c" in str(v or "") for v in field_values):
                    raw_map = {fn: str(fv or "") for fn, fv in zip(field_names, field_values)}
                    clozes = extract_cloze_targets(raw_map, active_ord=int(getattr(card, "ord", 0)))
                else:
                    clozes = []
                added_clozes: list[str] = []
                for ct in clozes:
                    if ct not in existing.cloze_targets:
                        existing.cloze_targets.append(ct)
                        added_clozes.append(ct)
                if added_clozes:
                    extra_cl = " | ".join(added_clozes)
                    if "Concetti chiave (Cloze):" in existing.full_text:
                        existing.full_text = f"{existing.full_text} | {extra_cl}"[:3200]
                    else:
                        existing.full_text = f"{existing.full_text}\nConcetti chiave (Cloze): {extra_cl}"[:3200]
                # Order-independent sibling aggregation: note is suspended only if ALL selected siblings are suspended;
                # prefer active siblings' maturity/lapses/reps/ivl when any active sibling exists
                _state_rank = {"new": 0, "learning": 1, "young": 2, "mature": 3}
                if existing.is_suspended and not is_susp:
                    existing.cid = int(cid)
                    existing.card_state = c_state
                    existing.lapses = lapses
                    existing.reps = reps
                    existing.ivl = ivl
                elif not is_susp:
                    if _state_rank.get(c_state, 0) > _state_rank.get(existing.card_state, 0):
                        existing.card_state = c_state
                    existing.lapses = max(existing.lapses, lapses)
                    existing.reps = max(existing.reps, reps)
                    existing.ivl = max(existing.ivl, ivl)
                elif existing.is_suspended and is_susp:
                    if _state_rank.get(c_state, 0) > _state_rank.get(existing.card_state, 0):
                        existing.card_state = c_state
                    existing.lapses = max(existing.lapses, lapses)
                    existing.reps = max(existing.reps, reps)
                    existing.ivl = max(existing.ivl, ivl)
                existing.is_suspended = existing.is_suspended and is_susp
                existing.is_buried = existing.is_buried and is_bur
                continue

            # Deck name resolution across Anki 2.1.50 - 25.x (memoized by did)
            did = getattr(card, "did", None)
            if did in deck_name_cache:
                deck_name = deck_name_cache[did]
            else:
                try:
                    deck_name = str(col.decks.name(did))
                except Exception:
                    deck_name = "Default"
                if did is not None:
                    deck_name_cache[did] = deck_name

            field_values = list(note.fields)
            front, back, extra, clozes, full_text = _extract_fields_structured(
                field_names, field_values, card_ord=int(getattr(card, "ord", 0))
            )
            raw_content_len = len(f"{front} {back} {extra} {' '.join(clozes)}".strip())
            if not full_text or raw_content_len < 6:
                continue

            tags = [str(t) for t in (getattr(note, "tags", None) or [])]

            item = ExtractedCard(
                cid=int(cid),
                nid=nid,
                deck_name=deck_name,
                model_name=model_name,
                tags=tags,
                front_text=front,
                back_text=back,
                extra_text=extra,
                cloze_targets=clozes,
                full_text=full_text,
                topic_hint=_infer_topic_hint(deck_name, tags, front, clozes),
                card_state=c_state,
                is_suspended=is_susp,
                is_buried=is_bur,
                lapses=lapses,
                reps=reps,
                ivl=ivl,
            )
            extracted.append(item)
            by_nid[nid] = item
        except Exception as exc:
            log_exception("card_extractor.extract_cards_from_anki", exc)
            continue

    return extracted


def is_card_suspended(card: ExtractedCard) -> bool:
    return bool(card.is_suspended or card.card_state == "suspended")


def filter_extracted_cards(
    cards: list[ExtractedCard],
    filter_mode: str = "all",
    exclude_suspended: bool = True,
) -> list[ExtractedCard]:
    """
    Filter extracted cards by review maturity with an orthogonal `exclude_suspended` toggle
    so suspended cards can be excluded OR included alongside ANY filter (`all`, `lapsed`, `new_learning`, `mature`).
    """
    fm = str(filter_mode or "all").lower()
    if fm == "unsuspended":
        exclude_suspended = True
        fm = "all"
    pool = [c for c in cards if not is_card_suspended(c)] if exclude_suspended else list(cards)
    if fm == "lapsed":
        return [c for c in pool if c.lapses > 0 or any("da_ripassare" in t.lower() or "leech" in t.lower() for t in c.tags)]
    if fm == "new_learning":
        return [c for c in pool if c.card_state in ("new", "learning")]
    if fm == "mature":
        return [c for c in pool if c.card_state in ("mature", "young")]
    return pool


_GENERIC_ANKI_TAGS = {
    "marked", "leech", "suspended", "flagged", "highyield", "high_yield", "review", "exam", "anki",
}


_META_TAG_PREFIXES = (
    "clinsym::", "#ak_", "anki", "flag", "leech", "marked", "suspended", "buried",
)


_BROAD_SPECIALTY_TAGS = {
    "cardiologia", "cardiology", "malattie_cardiovascolari", "cardiovascular",
    "pneumologia", "pulmonology", "respiratory",
    "neurologia", "neurology",
    "gastroenterologia", "gastroenterology",
    "nefrologia", "nephrology", "renal",
    "endocrinologia", "endocrinology",
    "ematologia", "hematology",
    "reumatologia", "rheumatology",
    "dermatologia", "dermatology",
    "pediatria", "pediatrics",
    "psichiatria", "psychiatry",
    "oncologia", "oncology",
    "infettivologia", "infectious_disease", "infectious_diseases",
    "microbiologia", "microbiology",
    "immunologia", "immunology",
    "chirurgia", "surgery",
    "medicina_interna", "internal_medicine",
    "medicina_clinica", "clinical_medicine",
    "medicina_durgenza", "medicina_d_urgenza", "emergency_medicine",
    "ginecologia", "ostetricia", "obgyn", "ob_gyn",
    "urologia", "urology",
    "ortopedia", "orthopedics",
    "oculistica", "ophthalmology",
    "otorinolaringoiatria", "ent",
    "farmacologia", "pharmacology",
    "patologia", "pathology",
    "fisiologia", "physiology",
    "anatomia", "anatomy",
    "biochimica", "biochemistry",
    "genetica", "genetics",
    "medicina", "medicine",
    "step1", "step2", "step2ck", "ssm", "usmle", "clinical", "clinica",
}


def _norm_tag_token(raw: str) -> str:
    s = str(raw or "").strip().lower()
    s = s.replace("'", "")
    return re.sub(r"[\s\-]+", "_", s).strip("_")


def _deck_leaf_keys(deck_name: str) -> set[str]:
    raw = str(deck_name or "").strip().lower()
    if not raw:
        return set()
    out = {raw, _norm_tag_token(raw)}
    for p in raw.split("::"):
        part = p.strip()
        if part:
            out.add(part)
            out.add(_norm_tag_token(part))
    out.discard("")
    return out


def _is_deck_name_topic_hint(card: ExtractedCard) -> bool:
    th = str(card.topic_hint or "").strip().lower()
    if not th or th in ("medicina clinica", "clinical medicine", "default", "predefinito"):
        return True
    th_norm = _norm_tag_token(th)
    return th in _deck_leaf_keys(card.deck_name) or th_norm in _BROAD_SPECIALTY_TAGS


def _specific_tag_keys(tags: list[str], deck_name: str = "") -> set[str]:
    deck_keys = _deck_leaf_keys(deck_name)
    out: set[str] = set()
    for raw in tags or []:
        t = str(raw or "").strip().lower()
        if len(t) < 2 or t in _GENERIC_ANKI_TAGS or t.startswith(_META_TAG_PREFIXES):
            continue
        t_norm = _norm_tag_token(t)
        if "::" not in t:
            if t in deck_keys or t_norm in deck_keys or t_norm in _GENERIC_ANKI_TAGS or t_norm in _BROAD_SPECIALTY_TAGS:
                continue
            out.add(t)
            continue
        parts = [p.strip() for p in t.split("::") if p.strip()]
        if not parts:
            continue
        leaf = parts[-1]
        leaf_norm = _norm_tag_token(leaf)
        if (
            len(leaf) < 3
            or leaf in _GENERIC_ANKI_TAGS
            or leaf_norm in _GENERIC_ANKI_TAGS
            or leaf in deck_keys
            or leaf_norm in deck_keys
            or leaf_norm in _BROAD_SPECIALTY_TAGS
        ):
            continue
        out.add(t)
        out.add(leaf)
    return out


def _cards_share_specific_topic(a: ExtractedCard, b: ExtractedCard) -> bool:
    a_tags = _specific_tag_keys(a.tags, a.deck_name)
    b_tags = _specific_tag_keys(b.tags, b.deck_name)
    if a_tags and b_tags and (a_tags & b_tags):
        return True
    if _is_deck_name_topic_hint(a) or _is_deck_name_topic_hint(b):
        return False
    th_a = str(a.topic_hint or "").strip().lower()
    th_b = str(b.topic_hint or "").strip().lower()
    if len(th_a) >= 4 and th_a == th_b:
        return True
    return False


def build_question_seeds(
    cards: list[ExtractedCard],
    num_questions: int,
    strategy: str = "spread",  # "spread" | "lapses_first" | "random" | "order"
    combine_related: bool = True,
    seed: int | None = None,
) -> list[list[ExtractedCard]]:
    """
    Build `num_questions` question seeds (each seed is 1 to 3 Anki cards).
    - If `len(cards) == 1` and `num_questions > 1`: reuses the card with varying clinical angles.
    - If `len(cards) >= num_questions`: picks diverse cards across decks/tags (or prioritized by lapses),
      and optionally attaches up to 1-2 closely related cards (same deck/tag) as supporting clinical context!
    """
    if not cards:
        return []
    n_q = max(1, min(50, int(num_questions)))
    rng = random.Random(seed)
    pool = list(cards)

    if strategy == "lapses_first":
        pool.sort(key=lambda c: (-c.lapses, 0 if c.card_state in ("new", "learning") else 1, c.ivl))
        chosen_primary = pool[:n_q]
    elif strategy == "random":
        rng.shuffle(pool)
        chosen_primary = pool[:n_q]
    elif strategy == "order":
        chosen_primary = pool[:n_q]
    else:
        # "spread": round-robin across decks/topic_hints so the Qbank session covers all selected subjects!
        raw_buckets: dict[str, list[ExtractedCard]] = {}
        for c in pool:
            b_key = c.deck_name or c.topic_hint or "default"
            raw_buckets.setdefault(b_key, []).append(c)
        buckets: dict[str, deque[ExtractedCard]] = {}
        for bk, b_list in raw_buckets.items():
            rng.shuffle(b_list)
            buckets[bk] = deque(b_list)
        b_keys = list(buckets.keys())
        rng.shuffle(b_keys)
        chosen_primary: list[ExtractedCard] = []
        while len(chosen_primary) < n_q and any(buckets.values()):
            for bk in b_keys:
                if buckets[bk] and len(chosen_primary) < n_q:
                    chosen_primary.append(buckets[bk].popleft())

    # If user requested more questions than unique cards, cycle cleanly
    idx_cyc = 0
    while len(chosen_primary) < n_q:
        chosen_primary.append(pool[idx_cyc % len(pool)])
        idx_cyc += 1

    # Optionally attach up to 1 closely related companion card from the unused pool (shared specific tag or topic_hint)
    used_nids = {c.nid for c in chosen_primary}
    unused = [c for c in pool if c.nid not in used_nids]

    seeds: list[list[ExtractedCard]] = []
    for primary in chosen_primary:
        group = [primary]
        if combine_related and unused:
            match_indices = [i for i, cand in enumerate(unused) if _cards_share_specific_topic(primary, cand)]
            if match_indices:
                pick_idx = rng.choice(match_indices)
                group.append(unused.pop(pick_idx))
        seeds.append(group)

    return seeds


def pick_next_card_seed(
    all_cards: list[ExtractedCard],
    filter_mode: str = "all",
    strategy: str = "spread",
    used_nids: list[int] | None = None,
    combine_related: bool = True,
    seed: int | None = None,
    exclude_suspended: bool = True,
) -> tuple[list[ExtractedCard], bool]:
    """
    Pick the next 1-2 Anki flashcards on-demand for continuous one-at-a-time question generation.
    Respects `filter_mode`, independent `exclude_suspended`, and `strategy`, avoids repeating
    cards already in `used_nids`, and cleanly starts a new cycle (returning `cycled=True`) once covered.
    """
    filtered = filter_extracted_cards(all_cards, filter_mode, exclude_suspended=exclude_suspended)
    if not filtered:
        return [], False

    used_set = set(int(n) for n in (used_nids or []))
    remaining = [c for c in filtered if c.nid not in used_set]
    cycled = False
    if not remaining:
        remaining = list(filtered)
        used_set = set()
        cycled = True

    rng = random.Random(seed)
    if strategy == "lapses_first":
        remaining.sort(key=lambda c: (-c.lapses, 0 if c.card_state in ("new", "learning") else 1, c.ivl))
        primary = remaining[0]
    elif strategy == "random":
        primary = rng.choice(remaining)
    elif strategy == "order":
        primary = remaining[0]
    else:
        # "spread": prefer a deck/topic least represented among used cards
        used_deck_counts: dict[str, int] = {}
        for c in filtered:
            if c.nid in used_set:
                dk = c.deck_name or c.topic_hint or "default"
                used_deck_counts[dk] = used_deck_counts.get(dk, 0) + 1
        min_used = min(used_deck_counts.get(c.deck_name or c.topic_hint or "default", 0) for c in remaining)
        least_used_pool = [
            c for c in remaining
            if used_deck_counts.get(c.deck_name or c.topic_hint or "default", 0) == min_used
        ]
        primary = rng.choice(least_used_pool)

    group = [primary]
    if combine_related and len(remaining) > 2:
        companions = [
            c for c in remaining
            if c.nid != primary.nid and _cards_share_specific_topic(primary, c)
        ]
        if companions:
            group.append(rng.choice(companions))

    return group, cycled
