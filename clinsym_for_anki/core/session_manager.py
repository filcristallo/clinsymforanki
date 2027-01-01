"""
On-Demand Continuous Session State Machine for ClinSym for Anki.
- Generates clinical questions ONE AT A TIME on demand while the student answers, with NO upfront question count limit.
- Keeps the full selected Anki card pool (`pool_cards`) and live editable `quiz_params`:
  card_filter, independent exclude_suspended (default True), difficulty, question_type,
  strategy, source_mode, question_language, and open_access_media_enabled.
- Supports direct solution reveal (`reveal_solution`) without forcing an answer.
- Auto-persists every action to `user_files/sessions/<id>.json` (bounded to the last 10 sessions).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any
import uuid

from .card_extractor import ExtractedCard, filter_extracted_cards, is_card_suspended, pick_next_card_seed
from .i18n import DEFAULT_LANGUAGE, is_singular, normalize_lang, normalize_question_lang, tr
from .logging_utils import log_exception
from .storage import (
    delete_session_snapshot,
    load_session_snapshot,
    save_session_snapshot,
    session_pool_exists,
    session_snapshot_exists,
)


DEFAULT_QUIZ_PARAMS: dict[str, Any] = {
    "card_filter": "all",
    "exclude_suspended": True,
    "difficulty": "Intermedio",
    "question_type": "mixed",
    "strategy": "spread",
    "source_mode": "hybrid",
    "question_language": "auto",
    "open_access_media_enabled": True,
}


@dataclass
class SessionQuestionSlot:
    index: int
    status: str = "pending"  # pending | generating | ready | error
    status_message: str = ""
    error_message: str = ""
    seed_cards: list[dict[str, Any]] = field(default_factory=list)
    used_params: dict[str, Any] = field(default_factory=dict)
    question: dict[str, Any] | None = None
    selected_letter: str | None = None
    submitted: bool = False
    revealed_without_answer: bool = False
    is_correct: bool | None = None
    strikethrough: list[str] = field(default_factory=list)
    show_key_clues: bool = False
    show_attending_tip: bool = False
    user_highlights: list[Any] = field(default_factory=list)
    tutor_chat: list[dict[str, Any]] = field(default_factory=list)


def _normalize_quiz_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_QUIZ_PARAMS)
    if isinstance(raw, dict):
        src = dict(raw)
        if str(src.get("card_filter") or "").strip().lower() == "unsuspended":
            src["card_filter"] = "all"
            src.setdefault("exclude_suspended", True)
        for k in DEFAULT_QUIZ_PARAMS:
            if k in src:
                merged[k] = src[k]
    if str(merged["card_filter"]) not in ("all", "lapsed", "new_learning", "mature"):
        merged["card_filter"] = "all"
    merged["exclude_suspended"] = bool(merged["exclude_suspended"])
    if str(merged["difficulty"]) not in ("Principiante", "Intermedio", "Esperto"):
        merged["difficulty"] = "Intermedio"
    if str(merged["question_type"]) not in ("mixed", "diagnosis", "workup", "therapy", "mechanism"):
        merged["question_type"] = "mixed"
    if str(merged["strategy"]) not in ("spread", "lapses_first", "random", "order"):
        merged["strategy"] = "spread"
    if str(merged["source_mode"]) not in ("hybrid", "cards_only", "cards_rag"):
        merged["source_mode"] = "hybrid"
    merged["question_language"] = normalize_question_lang(merged.get("question_language", "auto"))
    merged["open_access_media_enabled"] = bool(merged["open_access_media_enabled"])
    return merged


class QBankSession:
    """Persistent continuous one-at-a-time ClinSym session."""

    def __init__(
        self,
        session_id: str | None = None,
        title: str = "ClinSym Session",
        pool_cards: list[dict[str, Any]] | None = None,
        quiz_params: dict[str, Any] | None = None,
        used_nids: list[int] | None = None,
        slots: list[SessionQuestionSlot] | None = None,
        created_at: float | None = None,
        current_index: int = 0,
        completed: bool = False,
        ui_language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.session_id = session_id or f"sess_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        self.title = title
        self.pool_cards: list[dict[str, Any]] = list(pool_cards or [])
        self.quiz_params: dict[str, Any] = _normalize_quiz_params(quiz_params)
        self.used_nids: list[int] = [int(n) for n in (used_nids or [])]
        self.slots: list[SessionQuestionSlot] = list(slots or [])
        self.created_at = float(created_at or time.time())
        self.current_index = int(current_index)
        self.completed = bool(completed)
        self.ui_language = normalize_lang(ui_language)
        self._pool_persisted_id: str | None = None
        self._pool_cards_cache: list[ExtractedCard] | None = None
        self._pool_cards_cache_sig: tuple[int, int] | None = None
        self._pool_stats_cache: dict[bool, tuple[int, int, dict[str, Any]]] = {}

    @classmethod
    def create_from_cards(
        cls,
        cards: list[ExtractedCard],
        title: str = "",
        settings: dict[str, Any] | None = None,
    ) -> "QBankSession":
        cfg = settings or {}
        ui_lang = normalize_lang(cfg.get("ui_language", DEFAULT_LANGUAGE))
        decks = sorted({c.deck_name for c in cards if c.deck_name})
        n_cards = len(cards)
        card_w = (
            tr(ui_lang, it="carta", en="card", es="tarjeta", fr="carte", de="Karte")
            if is_singular(ui_lang, n_cards)
            else tr(ui_lang, it="carte", en="cards", es="tarjetas", fr="cartes", de="Karten")
        )
        if title and title.strip():
            auto_title = title.strip()
        elif len(decks) == 1:
            auto_title = decks[0].split("::")[-1]
        elif len(decks) > 1:
            auto_title = tr(
                ui_lang,
                it=f"{len(decks)} mazzi ({n_cards} {card_w})",
                en=f"{len(decks)} decks ({n_cards} {card_w})",
                es=f"{len(decks)} mazos ({n_cards} {card_w})",
                fr=f"{len(decks)} paquets ({n_cards} {card_w})",
                de=f"{len(decks)} Stapel ({n_cards} {card_w})",
            )
        else:
            auto_title = tr(
                ui_lang,
                it=f"Sessione ClinSym ({n_cards} {card_w})",
                en=f"ClinSym Session ({n_cards} {card_w})",
                es=f"Sesión ClinSym ({n_cards} {card_w})",
                fr=f"Session ClinSym ({n_cards} {card_w})",
                de=f"ClinSym-Sitzung ({n_cards} {card_w})",
            )

        params = {
            "card_filter": str(cfg.get("default_card_filter", "all")),
            "exclude_suspended": bool(cfg.get("exclude_suspended", True)),
            "difficulty": str(cfg.get("default_difficulty", "Intermedio")),
            "question_type": str(cfg.get("default_question_type", "mixed")),
            "strategy": str(cfg.get("default_sampling_strategy", "spread")),
            "source_mode": str(cfg.get("default_source_mode", "hybrid")),
            "question_language": normalize_question_lang(cfg.get("question_language", "auto")),
            "open_access_media_enabled": bool(cfg.get("open_access_media_enabled", True)),
        }
        return cls(
            title=auto_title,
            pool_cards=[c.to_dict() for c in cards],
            quiz_params=params,
            used_nids=[],
            slots=[],
            current_index=0,
            completed=False,
            ui_language=ui_lang,
        )

    def get_pool_extracted_cards(self) -> list[ExtractedCard]:
        sig = (id(self.pool_cards), len(self.pool_cards))
        if self._pool_cards_cache is None or self._pool_cards_cache_sig != sig:
            self._pool_cards_cache = [ExtractedCard.from_dict(d) for d in self.pool_cards]
            self._pool_cards_cache_sig = sig
            self._pool_stats_cache.clear()
        return self._pool_cards_cache

    def get_pool_stats(self) -> dict[str, int]:
        cards = self.get_pool_extracted_cards()
        f_mode = str(self.quiz_params.get("card_filter", "all") or "all").lower()
        excl_susp = bool(self.quiz_params.get("exclude_suspended", True))
        if f_mode == "unsuspended":
            excl_susp = True
            f_mode = "all"
        sig = (id(self.pool_cards), len(self.pool_cards))
        cached_entry = self._pool_stats_cache.get(excl_susp)
        if cached_entry is not None and cached_entry[0] == sig[0] and cached_entry[1] == sig[1]:
            base = cached_entry[2]
        else:
            suspended_count = 0
            all_nids: list[int] = []
            lapsed_nids: list[int] = []
            new_learning_nids: list[int] = []
            mature_nids: list[int] = []
            for c in cards:
                is_s = is_card_suspended(c)
                if is_s:
                    suspended_count += 1
                    if excl_susp:
                        continue
                all_nids.append(c.nid)
                if c.lapses > 0 or any("da_ripassare" in t.lower() or "leech" in t.lower() for t in c.tags):
                    lapsed_nids.append(c.nid)
                if c.card_state in ("new", "learning"):
                    new_learning_nids.append(c.nid)
                if c.card_state in ("mature", "young"):
                    mature_nids.append(c.nid)
            base = {
                "total_raw": len(cards),
                "suspended_count": suspended_count,
                "total": len(all_nids),
                "lapsed": len(lapsed_nids),
                "new_learning": len(new_learning_nids),
                "mature": len(mature_nids),
                "nids_by_mode": {
                    "all": all_nids,
                    "lapsed": lapsed_nids,
                    "new_learning": new_learning_nids,
                    "mature": mature_nids,
                },
            }
            self._pool_stats_cache[excl_susp] = (sig[0], sig[1], base)

        matching_nids = base["nids_by_mode"].get(f_mode, base["nids_by_mode"]["all"])
        used_set = set(self.used_nids)
        remaining = sum(1 for nid in matching_nids if nid not in used_set)
        return {
            "total_raw": base["total_raw"],
            "suspended_count": base["suspended_count"],
            "total": base["total"],
            "matching": len(matching_nids),
            "remaining": remaining,
            "lapsed": base["lapsed"],
            "new_learning": base["new_learning"],
            "mature": base["mature"],
        }

    def update_quiz_params(self, patch: dict[str, Any]) -> None:
        allowed_filter = {"all", "lapsed", "new_learning", "mature"}
        allowed_diff = {"Principiante", "Intermedio", "Esperto"}
        allowed_qtype = {"mixed", "diagnosis", "workup", "therapy", "mechanism"}
        allowed_strat = {"spread", "lapses_first", "random", "order"}
        allowed_src = {"hybrid", "cards_only", "cards_rag"}

        if "card_filter" in patch and str(patch["card_filter"]) in allowed_filter:
            self.quiz_params["card_filter"] = str(patch["card_filter"])
        if "exclude_suspended" in patch:
            self.quiz_params["exclude_suspended"] = bool(patch["exclude_suspended"])
        if "difficulty" in patch and str(patch["difficulty"]) in allowed_diff:
            self.quiz_params["difficulty"] = str(patch["difficulty"])
        if "question_type" in patch and str(patch["question_type"]) in allowed_qtype:
            self.quiz_params["question_type"] = str(patch["question_type"])
        if "strategy" in patch and str(patch["strategy"]) in allowed_strat:
            self.quiz_params["strategy"] = str(patch["strategy"])
        if "source_mode" in patch and str(patch["source_mode"]) in allowed_src:
            self.quiz_params["source_mode"] = str(patch["source_mode"])
        if "question_language" in patch:
            self.quiz_params["question_language"] = normalize_question_lang(patch["question_language"])
        if "open_access_media_enabled" in patch:
            self.quiz_params["open_access_media_enabled"] = bool(patch["open_access_media_enabled"])
        if self.slots:
            self.save()

    def append_next_question_slot(self, seed: int | None = None, lang: str | None = None) -> SessionQuestionSlot | None:
        """Create and append ONE new question slot using the current live `quiz_params`."""
        all_cards = self.get_pool_extracted_cards()
        if not all_cards:
            return None
        f_mode = str(self.quiz_params.get("card_filter", "all"))
        excl_susp = bool(self.quiz_params.get("exclude_suspended", True))
        chosen, cycled = pick_next_card_seed(
            all_cards=all_cards,
            filter_mode=f_mode,
            strategy=str(self.quiz_params.get("strategy", "spread")),
            used_nids=self.used_nids,
            combine_related=True,
            seed=seed,
            exclude_suspended=excl_susp,
        )
        if not chosen:
            return None
        if cycled:
            subset_nids = {c.nid for c in filter_extracted_cards(all_cards, f_mode, exclude_suspended=excl_susp)}
            self.used_nids = [n for n in self.used_nids if n not in subset_nids]
        for c in chosen:
            if c.nid not in self.used_nids:
                self.used_nids.append(c.nid)

        eff_lang = normalize_lang(lang or self.ui_language)
        new_idx = len(self.slots)
        slot_params = dict(self.quiz_params)
        if cycled:
            slot_params["cycled"] = True
        slot = SessionQuestionSlot(
            index=new_idx,
            status="pending",
            status_message=tr(
                eff_lang,
                it="Preparazione del quesito clinico...",
                en="Preparing clinical question...",
                es="Preparando pregunta clínica...",
                fr="Préparation de la question clinique...",
                de="Klinische Frage wird vorbereitet...",
            ),
            seed_cards=[c.to_dict() for c in chosen],
            used_params=slot_params,
        )
        self.slots.append(slot)
        self.current_index = new_idx
        self.completed = False
        self.save()
        return slot

    def discard_error_slot(self, idx: int) -> bool:
        """Remove a failed/error slot, release its unused seed NIDs, re-index, and clean empty snapshots."""
        slot = self.get_slot(idx)
        if not slot or slot.status != "error":
            return False
        removed = self.slots.pop(idx)
        for new_i, s in enumerate(self.slots):
            s.index = new_i
        def _sc_nid(sc: Any) -> int:
            if not isinstance(sc, dict):
                return 0
            try:
                return int(sc.get("nid") or 0)
            except (ValueError, TypeError):
                return 0

        # Release NIDs belonging solely to the failed slot so those cards can be picked again
        kept_nids = {_sc_nid(sc) for s in self.slots for sc in (s.seed_cards or [])} - {0}
        removed_nids = {_sc_nid(sc) for sc in (removed.seed_cards or [])} - {0}
        release_nids = removed_nids - kept_nids
        if release_nids:
            self.used_nids = [n for n in self.used_nids if n not in release_nids]

        if not self.slots:
            self.current_index = 0
            try:
                if session_snapshot_exists(self.session_id):
                    delete_session_snapshot(self.session_id)
            except OSError:
                pass
        else:
            self.current_index = min(max(0, idx - 1 if idx >= len(self.slots) else idx), len(self.slots) - 1)
            self.save()
        return True

    @property
    def total_questions(self) -> int:
        return len(self.slots)

    def get_slot(self, idx: int) -> SessionQuestionSlot | None:
        if 0 <= idx < len(self.slots):
            return self.slots[idx]
        return None

    def current_slot(self) -> SessionQuestionSlot | None:
        return self.get_slot(self.current_index)

    def select_option(self, idx: int, letter: str) -> None:
        slot = self.get_slot(idx)
        ltr = str(letter or "").strip().upper()
        if not slot or slot.status != "ready" or slot.submitted or ltr not in ("A", "B", "C", "D", "E"):
            return
        slot.selected_letter = ltr
        if slot.selected_letter in slot.strikethrough:
            slot.strikethrough.remove(slot.selected_letter)
        self.save()

    def toggle_strikethrough(self, idx: int, letter: str) -> None:
        slot = self.get_slot(idx)
        ltr = str(letter or "").strip().upper()
        if not slot or slot.status != "ready" or slot.submitted or ltr not in ("A", "B", "C", "D", "E"):
            return
        if ltr in slot.strikethrough:
            slot.strikethrough.remove(ltr)
        else:
            slot.strikethrough.append(ltr)
            if slot.selected_letter == ltr:
                slot.selected_letter = None
        self.save()

    def toggle_key_clues(self, idx: int) -> None:
        slot = self.get_slot(idx)
        if not slot:
            return
        slot.show_key_clues = not slot.show_key_clues
        self.save()

    def reveal_attending_tip(self, idx: int) -> None:
        slot = self.get_slot(idx)
        if not slot:
            return
        slot.show_attending_tip = True
        self.save()

    def submit_answer(self, idx: int, selected_letter: str | None = None) -> bool:
        slot = self.get_slot(idx)
        if not slot or slot.status != "ready" or not slot.question or slot.submitted:
            return False
        if selected_letter is not None:
            ltr = str(selected_letter).strip().upper()
            if ltr not in ("A", "B", "C", "D", "E"):
                return False
            slot.selected_letter = ltr
            if ltr in slot.strikethrough:
                slot.strikethrough.remove(ltr)
        if not slot.selected_letter or slot.selected_letter not in ("A", "B", "C", "D", "E"):
            return False
        correct_ltr = str(slot.question.get("correct_letter") or "A").upper()
        slot.submitted = True
        slot.revealed_without_answer = False
        slot.is_correct = slot.selected_letter == correct_ltr
        self.save()
        return bool(slot.is_correct)

    def reveal_solution(self, idx: int) -> bool:
        """Reveal the clinical solution, full A-E rationales, sources, and Tutor AI without forcing an answer."""
        slot = self.get_slot(idx)
        if not slot or slot.status != "ready" or not slot.question or slot.submitted:
            return False
        slot.submitted = True
        slot.revealed_without_answer = True
        slot.selected_letter = None
        slot.is_correct = None
        self.save()
        return True

    def finish_session(self) -> None:
        self.completed = True
        self.save()

    def compute_summary(self, lang: str | None = None) -> dict[str, Any]:
        eff_lang = normalize_lang(lang or self.ui_language)
        spec_fallback = tr(
            eff_lang,
            it="Medicina Clinica",
            en="Clinical Medicine",
            es="Medicina Clínica",
            fr="Médecine Clinique",
            de="Klinische Medizin",
        )
        gen_fallback = tr(
            eff_lang,
            it="In generazione",
            en="Generating",
            es="Generando",
            fr="En génération",
            de="Wird erstellt",
        )
        case_word = tr(
            eff_lang,
            it="Caso",
            en="Case",
            es="Caso",
            fr="Cas",
            de="Fall",
        )
        total = len(self.slots)
        answered = 0
        correct = 0
        wrong = 0
        revealed_only = 0
        unanswered = 0
        by_specialty: dict[str, dict[str, int]] = {}
        missed_nids: list[int] = []
        missed_questions: list[dict[str, Any]] = []

        for s in self.slots:
            spec = str((s.question or {}).get("specialita") or spec_fallback) if s.question else gen_fallback
            if s.submitted and s.selected_letter:
                answered += 1
                st_row = by_specialty.setdefault(spec, {"total": 0, "correct": 0, "wrong": 0})
                st_row["total"] += 1
                if s.is_correct:
                    correct += 1
                    st_row["correct"] += 1
                else:
                    wrong += 1
                    st_row["wrong"] += 1
                    for sc in (s.question or {}).get("source_cards") or s.seed_cards:
                        if not isinstance(sc, dict):
                            continue
                        try:
                            nid = int(sc.get("nid") or 0)
                        except (ValueError, TypeError):
                            nid = 0
                        if nid and nid not in missed_nids:
                            missed_nids.append(nid)
                    missed_questions.append(
                        {
                            "index": s.index,
                            "title": str((s.question or {}).get("titolo_catalogo") or f"{case_word} #{s.index + 1}"),
                            "specialty": spec,
                            "selected": s.selected_letter,
                            "correct": str((s.question or {}).get("correct_letter") or ""),
                            "correct_text": str((s.question or {}).get("correct_text") or ""),
                        }
                    )
            elif s.submitted and s.revealed_without_answer:
                revealed_only += 1
            else:
                unanswered += 1

        accuracy_pct = round((100.0 * correct / answered), 1) if answered > 0 else 0.0
        specialty_rows = [
            {
                "specialty": sp,
                "total": vals["total"],
                "correct": vals["correct"],
                "wrong": vals["wrong"],
                "pct": round(100.0 * vals["correct"] / max(vals["total"], 1), 1),
            }
            for sp, vals in sorted(by_specialty.items(), key=lambda kv: kv[1]["wrong"], reverse=True)
        ]

        return {
            "total_questions": total,
            "answered_count": answered,
            "correct_count": correct,
            "wrong_count": wrong,
            "revealed_count": revealed_only,
            "unanswered_count": unanswered,
            "accuracy_pct": accuracy_pct,
            "by_specialty": specialty_rows,
            "missed_nids": missed_nids,
            "missed_questions": missed_questions,
        }

    def to_dict(self, *, include_pool: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "session_id": self.session_id,
            "title": self.title,
            "ui_language": self.ui_language,
            "quiz_params": self.quiz_params,
            "used_nids": self.used_nids,
            "source_cards_count": len(self.pool_cards),
            "created_at": self.created_at,
            "current_index": self.current_index,
            "completed": self.completed,
            "total_questions": len(self.slots),
            "summary_meta": self.compute_summary(),
            "items": [asdict(s) for s in self.slots],
        }
        if include_pool:
            out["pool_cards"] = self.pool_cards
        elif self.pool_cards:
            out["pool_external"] = True
        return out

    def save(self, *, only_if_persisted_or_nonempty: bool = False, raise_on_io_error: bool = False) -> None:
        if only_if_persisted_or_nonempty:
            if not self.slots or not session_snapshot_exists(self.session_id):
                return
        need_pool = bool(self.pool_cards) and (
            self._pool_persisted_id != self.session_id or not session_pool_exists(self.session_id)
        )
        try:
            save_session_snapshot(
                self.session_id,
                self.to_dict(include_pool=need_pool),
                write_pool=need_pool,
            )
            if self.pool_cards:
                self._pool_persisted_id = self.session_id
        except OSError as exc:
            log_exception("session_manager.QBankSession.save", exc)
            if raise_on_io_error:
                raise

    @classmethod
    def load(cls, session_id: str) -> "QBankSession | None":
        raw = load_session_snapshot(session_id)
        if not raw or not isinstance(raw, dict):
            return None
        try:
            raw_items = raw.get("items")
            if not isinstance(raw_items, list):
                raw_items = []
            slots: list[SessionQuestionSlot] = []
            for it in raw_items:
                if not isinstance(it, dict):
                    continue
                status = str(it.get("status") or "pending")
                if status == "generating":
                    status = "pending"
                if status not in ("pending", "ready", "error"):
                    status = "pending"
                q_obj = it.get("question")
                if not isinstance(q_obj, dict) or not q_obj.get("opzioni"):
                    q_obj = None
                    if status == "ready":
                        status = "error"
                sel_l = it.get("selected_letter")
                sel_clean = (
                    str(sel_l).strip().upper()
                    if isinstance(sel_l, str) and str(sel_l).strip().upper() in ("A", "B", "C", "D", "E")
                    else None
                )
                raw_st = it.get("strikethrough")
                st_clean = (
                    [str(x).upper() for x in raw_st if isinstance(x, str) and str(x).upper() in ("A", "B", "C", "D", "E")]
                    if isinstance(raw_st, list)
                    else []
                )
                raw_hl = it.get("user_highlights")
                hl_clean: list[Any] = []
                if isinstance(raw_hl, list):
                    for x in raw_hl:
                        if isinstance(x, str) and x.strip():
                            hl_clean.append(x)
                        elif isinstance(x, dict):
                            fld = str(x.get("field") or "").strip()
                            try:
                                st_i = int(x.get("start", -1))
                                en_i = int(x.get("end", -1))
                            except (ValueError, TypeError):
                                continue
                            if fld in ("pres", "eo") and 0 <= st_i < en_i <= 30000:
                                hl_clean.append({"field": fld, "start": st_i, "end": en_i, "text": str(x.get("text") or "")[:160]})
                raw_chat = it.get("tutor_chat")
                chat_clean: list[dict[str, Any]] = []
                if isinstance(raw_chat, list):
                    for c in raw_chat:
                        if not isinstance(c, dict):
                            continue
                        entry: dict[str, Any] = {"q": str(c.get("q") or ""), "a": str(c.get("a") or "")}
                        raw_vurls = c.get("verified_urls")
                        if isinstance(raw_vurls, list):
                            vurls: list[str] = []
                            for raw_u in raw_vurls:
                                u_str = str(raw_u or "").strip()
                                if u_str.startswith("https://") and not any(ch in u_str for ch in (" ", "\t", "\r", "\n")):
                                    if u_str not in vurls:
                                        vurls.append(u_str)
                            if vurls:
                                entry["verified_urls"] = vurls
                        chat_clean.append(entry)
                raw_seeds = it.get("seed_cards")
                seeds_clean = [sc for sc in raw_seeds if isinstance(sc, dict)] if isinstance(raw_seeds, list) else []
                raw_up = it.get("used_params")
                up_clean = dict(raw_up) if isinstance(raw_up, dict) else {}

                slots.append(
                    SessionQuestionSlot(
                        index=len(slots),
                        status=status,
                        status_message=str(it.get("status_message") or ""),
                        error_message=str(it.get("error_message") or ""),
                        seed_cards=seeds_clean,
                        used_params=up_clean,
                        question=q_obj,
                        selected_letter=sel_clean,
                        submitted=bool(it.get("submitted", False)),
                        revealed_without_answer=bool(it.get("revealed_without_answer", False)),
                        is_correct=it.get("is_correct") if isinstance(it.get("is_correct"), bool) else None,
                        strikethrough=st_clean,
                        show_key_clues=bool(it.get("show_key_clues", False)),
                        show_attending_tip=bool(it.get("show_attending_tip", False)),
                        user_highlights=hl_clean,
                        tutor_chat=chat_clean,
                    )
                )

            raw_pool = raw.get("pool_cards")
            pool_cards = [c for c in raw_pool if isinstance(c, dict)] if isinstance(raw_pool, list) else []
            if not pool_cards:
                seen_nids: set[int] = set()
                for s in slots:
                    for sc in s.seed_cards:
                        try:
                            nid = int(sc.get("nid") or 0)
                        except (ValueError, TypeError):
                            nid = 0
                        if nid not in seen_nids:
                            seen_nids.add(nid)
                            pool_cards.append(sc)

            raw_used = raw.get("used_nids")
            used_nids: list[int] = []
            if isinstance(raw_used, list):
                for x in raw_used:
                    try:
                        used_nids.append(int(x))
                    except (ValueError, TypeError):
                        continue

            try:
                cur_idx = int(raw.get("current_index") or 0)
            except (ValueError, TypeError):
                cur_idx = 0
            cur_idx = max(0, min(cur_idx, max(len(slots) - 1, 0)))

            try:
                created_at = float(raw.get("created_at") or time.time())
            except (ValueError, TypeError):
                created_at = time.time()

            raw_sid = "".join(c for c in str(raw.get("session_id") or "") if c.isalnum() or c in ("_", "-"))[:64]
            safe_sid = raw_sid or "".join(c for c in str(session_id or "") if c.isalnum() or c in ("_", "-"))[:64]
            loaded = cls(
                session_id=safe_sid or "clinsym_session",
                title=str(raw.get("title") or "ClinSym Session"),
                pool_cards=pool_cards,
                quiz_params=raw.get("quiz_params") if isinstance(raw.get("quiz_params"), dict) else {},
                used_nids=used_nids,
                slots=slots,
                created_at=created_at,
                current_index=cur_idx,
                completed=bool(raw.get("completed", False)),
                ui_language=normalize_lang(raw.get("ui_language") or DEFAULT_LANGUAGE),
            )
            if pool_cards and session_pool_exists(loaded.session_id):
                loaded._pool_persisted_id = loaded.session_id
            return loaded
        except Exception:
            return None
