"""Tests for card extraction (HTML/cloze, dedup, filtering, memoization, topic pairing) and session management."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from clinsym_for_anki.core import card_extractor, session_manager, storage
from clinsym_for_anki.core.card_extractor import (
    ExtractedCard,
    _cards_share_specific_topic,
    build_question_seeds,
    extract_cards_from_anki_collection,
    extract_cloze_targets,
    filter_extracted_cards,
    pick_next_card_seed,
    strip_anki_html,
)
from clinsym_for_anki.core.session_manager import QBankSession, SessionQuestionSlot
from tests._helpers import (
    MockCard,
    MockCollection,
    MockNote,
    make_sample_card,
    make_valid_mcq_payload,
    patch_storage_dirs,
)


class TestCardExtractor(unittest.TestCase):
    """HTML/cloze stripping, deduplication, suspension filtering, memoization, and topic pairing."""

    def test_strip_html_and_cloze_including_nested(self):
        raw = "<div>La <b>{{c1::Sindrome di Wiskott-Aldrich::X-linked}}</b> si manifesta con {{c2::piastrinopenia microcitica}}.[sound:clip.mp3]</div>"
        clean = strip_anki_html(raw)
        self.assertIn("Sindrome di Wiskott-Aldrich", clean)
        self.assertIn("piastrinopenia microcitica", clean)
        self.assertNotIn("sound:", clean)
        self.assertNotIn("<b>", clean)

        ineq = strip_anki_html("Se K+ < 3.3 mEq/L e pH > 7.35, correggi il potassio")
        self.assertIn("K+ < 3.3", ineq)
        self.assertIn("pH > 7.35", ineq)

        self.assertEqual(extract_cloze_targets({"Text": raw}, active_ord=0), ["Sindrome di Wiskott-Aldrich"])
        self.assertEqual(extract_cloze_targets({"Text": raw}, active_ord=1), ["piastrinopenia microcitica"])

        # Nested cloze deletions
        nested = "First-line for {{c1::Heart failure {{c2::with reduced EF}}}} is ACEi + BB."
        self.assertEqual(strip_anki_html(nested), "First-line for Heart failure with reduced EF is ACEi + BB.")
        self.assertEqual(extract_cloze_targets({"Text": nested}, active_ord=0), ["Heart failure with reduced EF"])
        self.assertEqual(extract_cloze_targets({"Text": nested}, active_ord=1), ["with reduced EF"])

        ec = ExtractedCard.from_dict({"front_text": "Solo testo"})
        self.assertEqual(ec.nid, 0)
        self.assertEqual(ec.front_text, "Solo testo")

    def test_dedup_independent_exclude_suspended_and_picker(self):
        nt = [0]
        n1 = MockNote(101, 1, ["{{c1::STEMI inferiore}} mostra ST in {{c2::DII, DIII, aVF}}.", "Angioplastica entro 120 min"], ["Cardiologia::STEMI"], nt)
        n2 = MockNote(102, 2, ["Glomerulonefrite post-streptococcica", "C3 ridotto, cilindri ematici, TAS elevato"], ["Nefrologia::GN"], nt, "Basic")
        n3 = MockNote(103, 2, ["Dissezione aortica tipo A", "Terapia chirurgica d'urgenza + controllo PA/FC"], ["Cardiologia::Aorta"], nt, "Basic")
        n4 = MockNote(104, 2, ["Carta sospesa con errori", "Non deve apparire se escludi sospese è attivo"], ["Cardiologia::Old"], nt, "Basic")

        cards_map = {
            1001: MockCard(1001, 1, n1, ord_val=0, lapses=3, ivl=5, queue=2, ctype=2),
            1002: MockCard(1002, 1, n1, ord_val=1, lapses=1, ivl=10, queue=2, ctype=2),
            1003: MockCard(1003, 2, n2, ord_val=0, lapses=0, ivl=45, queue=2, ctype=2),
            1004: MockCard(1004, 1, n3, ord_val=0, lapses=0, ivl=0, queue=0, ctype=0),
            1005: MockCard(1005, 1, n4, ord_val=0, lapses=5, ivl=2, queue=-1, ctype=2),
        }
        col = MockCollection(cards_map)

        cards = extract_cards_from_anki_collection(col, card_ids=list(cards_map.keys()), deduplicate_notes=True)
        self.assertEqual(len(cards), 4)

        self.assertEqual([c.nid for c in filter_extracted_cards(cards, "lapsed", exclude_suspended=True)], [101])
        self.assertEqual({c.nid for c in filter_extracted_cards(cards, "lapsed", exclude_suspended=False)}, {101, 104})

        all_excl = filter_extracted_cards(cards, "all", exclude_suspended=True)
        self.assertEqual(len(all_excl), 3)
        self.assertNotIn(104, {c.nid for c in all_excl})

        g1, cyc1 = pick_next_card_seed(cards, filter_mode="lapsed", strategy="lapses_first", used_nids=[], combine_related=False, exclude_suspended=True)
        self.assertFalse(cyc1)
        self.assertEqual(g1[0].nid, 101)

        g_incl, _ = pick_next_card_seed(cards, filter_mode="lapsed", strategy="lapses_first", used_nids=[], combine_related=False, exclude_suspended=False)
        self.assertEqual(g_incl[0].nid, 104)

        seeds = build_question_seeds(all_excl, num_questions=2, strategy="lapses_first", combine_related=True, seed=42)
        self.assertEqual(len(seeds), 2)
        self.assertEqual(seeds[0][0].nid, 101)

    def test_memoization_skip_sibling_html_and_cached_pool_stats(self):
        nt_calls = [0]
        cards_map: dict[int, MockCard] = {}
        cids: list[int] = []
        for i in range(10):
            nid = 100 + i
            did = 1 if i < 5 else 2
            note = MockNote(
                nid=nid,
                mid=42,
                fields=[
                    f"<b>Paziente {i}</b> con {{{{c1::embolia polmonare}}}} e {{{{c2::D-dimero}}}} elevato",
                    "<i>Extra clinico</i> su terapia anticoagulante.",
                ],
                tags=["Cardio::EP"],
                nt_counter=nt_calls,
            )
            c1 = MockCard(cid=nid * 10 + 1, did=did, note=note, ord_val=0, queue=-1, ivl=0, lapses=0)
            c2 = MockCard(cid=nid * 10 + 2, did=did, note=note, ord_val=1, queue=2, ivl=30, lapses=2)
            cards_map[c1.id] = c1
            cards_map[c2.id] = c2
            cids.extend([c1.id, c2.id])

        col = MockCollection(cards_map)
        orig_extract_fields = card_extractor._extract_fields_structured
        ef_calls = [0]

        def _counting_extract_fields(*args, **kwargs):
            ef_calls[0] += 1
            return orig_extract_fields(*args, **kwargs)

        with patch.object(card_extractor, "_extract_fields_structured", side_effect=_counting_extract_fields):
            extracted = extract_cards_from_anki_collection(col, card_ids=cids, deduplicate_notes=True)

        self.assertEqual(len(extracted), 10)
        self.assertLessEqual(col.decks.calls, 2)
        self.assertLessEqual(nt_calls[0], 1)
        self.assertEqual(ef_calls[0], 10)
        self.assertIn("embolia polmonare", extracted[0].cloze_targets)
        self.assertIn("D-dimero", extracted[0].cloze_targets)
        self.assertFalse(extracted[0].is_suspended)
        self.assertEqual(extracted[0].card_state, "mature")
        self.assertEqual(extracted[0].lapses, 2)

        seeds = build_question_seeds(extracted, num_questions=6, strategy="spread", seed=42)
        self.assertEqual(len(seeds), 6)

        sess = QBankSession.create_from_cards(extracted, title="PoolPerf")
        from_dict_orig = ExtractedCard.from_dict
        from_dict_calls = [0]

        def _counting_from_dict(d):
            from_dict_calls[0] += 1
            return from_dict_orig(d)

        with patch.object(ExtractedCard, "from_dict", side_effect=_counting_from_dict):
            s1 = sess.get_pool_stats()
            s2 = sess.get_pool_stats()
            s3 = sess.get_pool_stats()
            sess.used_nids.append(extracted[0].nid)
            s4 = sess.get_pool_stats()
            sess.update_quiz_params({"card_filter": "lapsed", "question_language": "en"})
            s5 = sess.get_pool_stats()
            self.assertEqual(sess.quiz_params["question_language"], "en")
            sess.update_quiz_params({"card_filter": "all", "exclude_suspended": False})
            self.assertFalse(sess.quiz_params["exclude_suspended"])

        self.assertEqual(s1["total"], 10)
        self.assertEqual(s2["remaining"], 10)
        self.assertEqual(s3["mature"], 10)
        self.assertEqual(s4["remaining"], 9)
        self.assertEqual(s5["matching"], 10)
        self.assertEqual(from_dict_calls[0], 10)

    def test_extractor_filters_tiny_and_image_occlusion_cards(self):
        fake_note_io = types.SimpleNamespace(
            id=901,
            mid=1,
            tags=["Anatomy"],
            fields=["1", '<img src="occ.png">', "<svg></svg>"],
            note_type=lambda: {"name": "Image Occlusion", "flds": [{"name": "Header"}, {"name": "Image"}, {"name": "Masks"}]},
        )
        fake_note_ok = types.SimpleNamespace(
            id=902,
            mid=2,
            tags=["Cardio"],
            fields=["STEMI anteriore: quale arteria è occlusa?", "Discendente anteriore sinistra (LAD)"],
            note_type=lambda: {"name": "Basic", "flds": [{"name": "Front"}, {"name": "Back"}]},
        )
        c_io = types.SimpleNamespace(id=1, nid=901, did=1, ord=0, queue=2, type=2, ivl=10, lapses=0, reps=3, note=lambda: fake_note_io)
        c_ok = types.SimpleNamespace(id=2, nid=902, did=1, ord=0, queue=2, type=2, ivl=10, lapses=0, reps=3, note=lambda: fake_note_ok)
        col = MockCollection({1: c_io, 2: c_ok})

        extracted = extract_cards_from_anki_collection(col, card_ids=[1, 2])
        self.assertEqual([c.nid for c in extracted], [902])

    def test_topic_pairing_blocks_macro_tags_and_untagged_deck_fusion_allows_leaf_disease(self):
        # Single deck with unrelated tags must not fuse
        unrelated = [
            make_sample_card(cid=i, nid=i, deck_name="MedicinaGenerale", tags=[f"Topic{i}::Sub{i}"], front_text=f"Domanda {i}", back_text=f"Risposta {i}", topic_hint=f"Patologia {i}")
            for i in range(1, 7)
        ]
        for sd in range(10):
            grp, _ = pick_next_card_seed(unrelated, filter_mode="all", strategy="random", used_nids=[], combine_related=True, seed=sd)
            self.assertEqual(len(grp), 1)

        # Untagged / broad-tag cards in same deck must not fuse
        c_peri = make_sample_card(cid=1, nid=10, deck_name="Cardiologia", tags=[], front_text="Pericardite acuta?", back_text="ST diffuso", topic_hint="Cardiologia")
        c_sten = make_sample_card(cid=2, nid=20, deck_name="Cardiologia", tags=[], front_text="Stenosi aortica?", back_text="Soffio sistolico", topic_hint="Cardiologia")
        c_other = make_sample_card(cid=3, nid=30, deck_name="Cardiologia", tags=["Cardiologia"], front_text="Scompenso BNP?", back_text="Elevato", topic_hint="Cardiologia")
        for sd in range(10):
            grp, _ = pick_next_card_seed([c_peri, c_sten, c_other], combine_related=True, seed=sd)
            self.assertEqual(len(grp), 1)

        # Macro-specialty hierarchical tags blocked; leaf disease tags allowed
        a_uni = make_sample_card(cid=1, nid=1, deck_name="Uni::Malattie_cardiovascolari", tags=["Uni::Malattie_cardiovascolari"], topic_hint="Valvola tricuspide")
        b_uni = make_sample_card(cid=2, nid=2, deck_name="Uni::Malattie_cardiovascolari", tags=["Uni::Malattie_cardiovascolari"], topic_hint="Sindrome coronarica cronica")
        self.assertFalse(_cards_share_specific_topic(a_uni, b_uni))

        a_ak = make_sample_card(cid=3, nid=3, deck_name="AnKing", tags=["#AK_Step2_v12::Cardiology"], topic_hint="Tricuspid valve")
        b_ak = make_sample_card(cid=4, nid=4, deck_name="AnKing", tags=["#AK_Step2_v12::Cardiology"], topic_hint="Chronic coronary syndrome")
        self.assertFalse(_cards_share_specific_topic(a_ak, b_ak))

        a_bb = make_sample_card(cid=5, nid=5, deck_name="Step 2", tags=["B&B::Cardiology"], topic_hint="Aortic stenosis")
        b_bb = make_sample_card(cid=6, nid=6, deck_name="Step 2", tags=["B&B::Cardiology"], topic_hint="Atrial fibrillation")
        self.assertFalse(_cards_share_specific_topic(a_bb, b_bb))

        a_spec = make_sample_card(cid=7, nid=7, deck_name="AnKing", tags=["Cardiology::Acute_Pericarditis"], topic_hint="Acute pericarditis")
        b_spec = make_sample_card(cid=8, nid=8, deck_name="AnKing", tags=["Cardiology::Acute_Pericarditis"], topic_hint="Pericarditis ECG")
        self.assertTrue(_cards_share_specific_topic(a_spec, b_spec))

        # Shared leaf tag pairs using RNG (not always deterministic index 0)
        related = [
            make_sample_card(cid=100 + i, nid=100 + i, deck_name="Cardiologia", tags=["Cardio::STEMI"], front_text=f"Aspetto STEMI {i}", back_text=f"Dettaglio {i}", topic_hint=f"Aspetto diverso {i}")
            for i in range(1, 7)
        ]
        second_nids: set[int] = set()
        for sd in range(30):
            grp, _ = pick_next_card_seed(related, filter_mode="all", strategy="order", used_nids=[], combine_related=True, seed=sd)
            self.assertEqual(len(grp), 2)
            second_nids.add(grp[1].nid)
        self.assertGreater(len(second_nids), 1)


class TestSessionManager(unittest.TestCase):
    """Session snapshot capping, external .pool persistence, OSError resilience, and verified_urls roundtrip."""

    def test_session_cache_strictly_capped_to_last_10_sessions(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            storage.clear_all_sessions()
            self.assertEqual(storage.MAX_STORED_SESSIONS, 10)
            for i in range(15):
                sid = f"sess_cap_test_{i:02d}"
                storage.save_session_snapshot(
                    sid,
                    {
                        "session_id": sid,
                        "title": f"Sessione {i}",
                        "created_at": 1700000000.0 + i,
                        "total_questions": 1,
                        "items": [],
                    },
                )
            hist = storage.load_session_history()
            self.assertEqual(len(hist), 10)
            kept_ids = [h["session_id"] for h in hist]
            self.assertIn("sess_cap_test_14", kept_ids)
            self.assertIn("sess_cap_test_05", kept_ids)
            self.assertNotIn("sess_cap_test_04", kept_ids)
            self.assertNotIn("sess_cap_test_00", kept_ids)
            self.assertEqual(len(list(storage.SESSIONS_DIR.glob("*.json"))), 10)
            self.assertFalse(storage.session_snapshot_exists("sess_cap_test_00"))
            self.assertTrue(storage.session_snapshot_exists("sess_cap_test_14"))

    def test_external_pool_no_rewrite_and_no_unlink_on_oserror(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            cards = [make_sample_card(cid=i + 1, nid=i + 1, front_text=f"Carta clinica #{i} " + ("x" * 120)) for i in range(50)]
            sess = QBankSession.create_from_cards(cards, title="Cardio Pool")
            sess.save()

            sid = sess.session_id
            snap_file = storage.SESSIONS_DIR / f"{sid}.json"
            pool_file = storage.SESSIONS_DIR / f"{sid}.pool"
            self.assertTrue(snap_file.is_file())
            self.assertTrue(pool_file.is_file())

            raw_snap = json.loads(snap_file.read_text(encoding="utf-8"))
            self.assertNotIn("pool_cards", raw_snap)
            self.assertTrue(raw_snap.get("pool_external"))
            self.assertEqual(len(list(storage.SESSIONS_DIR.glob("*.json"))), 1)

            loaded = QBankSession.load(sid)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded.pool_cards), 50)

            # Subsequent save does not rewrite immutable .pool
            orig_pool_mtime = pool_file.stat().st_mtime_ns
            orig_save_bytes = storage.atomic_write_bytes
            written_targets: list[Path] = []

            def _track_write(target: Path, data: bytes, *, mode=None):
                written_targets.append(target)
                return orig_save_bytes(target, data, mode=mode)

            with patch.object(storage, "atomic_write_bytes", side_effect=_track_write):
                sess.completed = True
                sess.save()
            self.assertNotIn(pool_file, written_targets)
            self.assertEqual(pool_file.stat().st_mtime_ns, orig_pool_mtime)

            # load_session_history() never reads snapshot JSON bodies
            orig_read_text = Path.read_text

            def _forbid_snap_read(path_self: Path, *args, **kwargs):
                if path_self.parent == storage.SESSIONS_DIR and path_self.suffix == ".json":
                    raise AssertionError(f"load_session_history() must not read {path_self.name}")
                return orig_read_text(path_self, *args, **kwargs)

            with patch.object(Path, "read_text", autospec=True, side_effect=_forbid_snap_read):
                hist = storage.load_session_history()
            self.assertEqual([h["session_id"] for h in hist], [sid])

            # Transient PermissionError on stat() or chmod 0o000 never unlinks valid session
            if os.name == "posix":
                os.chmod(snap_file, 0o000)
                try:
                    hist_locked = storage.load_session_history()
                    self.assertTrue(snap_file.exists())
                    self.assertEqual(len(hist_locked), 1)
                finally:
                    os.chmod(snap_file, 0o600)

            orig_stat = Path.stat

            def _perm_err_stat(path_self: Path, *args, **kwargs):
                if path_self == snap_file:
                    raise PermissionError("Simulated AV lock")
                return orig_stat(path_self, *args, **kwargs)

            with patch.object(Path, "stat", autospec=True, side_effect=_perm_err_stat):
                hist_perm = storage.load_session_history()
            self.assertTrue(snap_file.exists())
            self.assertEqual(len(hist_perm), 1)

            storage.delete_session_snapshot(sid)
            self.assertFalse(snap_file.exists())
            self.assertFalse(pool_file.exists())

    def test_session_save_logs_oserror_and_roundtrip_preserves_verified_urls(self):
        sess = QBankSession.create_from_cards([make_sample_card()], title="Test", settings={"ui_language": "it"})
        with patch.object(session_manager, "save_session_snapshot", side_effect=OSError("ENOSPC")), patch.object(
            session_manager, "log_exception"
        ) as mock_log:
            sess.save(raise_on_io_error=False)
            mock_log.assert_called_once()

        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            slot = SessionQuestionSlot(
                index=0,
                status="ready",
                question=make_valid_mcq_payload(),
                submitted=True,
                selected_letter="A",
                is_correct=True,
                tutor_chat=[
                    {
                        "q": "Q1",
                        "a": "Verified [ESC](https://www.escardio.org/guidelines)",
                        "verified_urls": [
                            "https://www.escardio.org/guidelines",
                            "http://insecure.example/drop-me",
                            "https://bad url with spaces.example/",
                        ],
                    },
                    {"q": "Q2", "a": "No web sources"},
                ],
            )
            s2 = QBankSession(
                session_id="sess_gate_r1_002",
                title="Test",
                pool_cards=[{"nid": 1, "cid": 1, "deck_name": "Med", "full_text": "Card"}],
                slots=[slot],
            )
            s2.save()
            loaded = QBankSession.load("sess_gate_r1_002")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            turns = loaded.slots[0].tutor_chat
            self.assertEqual(len(turns), 2)
            self.assertEqual(turns[0].get("verified_urls"), ["https://www.escardio.org/guidelines"])
            self.assertNotIn("verified_urls", turns[1])

    def test_corrupt_history_recovery_reveal_solution_and_discard_error_slot(self):
        with tempfile.TemporaryDirectory() as td, patch_storage_dirs(Path(td)):
            storage.clear_all_sessions()
            for i in range(4):
                sid = f"sess_recover_{i:02d}"
                storage.save_session_snapshot(
                    sid,
                    {"session_id": sid, "title": f"Rec {i}", "created_at": 1700001000.0 + i, "total_questions": 1, "items": []},
                )
            storage.HISTORY_FILE.write_text("{corrupt-json!!!", encoding="utf-8")
            self.assertEqual(len(storage.load_session_history()), 4)

            c1 = make_sample_card(cid=501, nid=50, deck_name="Endocrino")
            c2 = make_sample_card(cid=502, nid=51, deck_name="Cardio")
            sess = QBankSession.create_from_cards([c1, c2], settings={"ui_language": "en"})
            s0 = sess.append_next_question_slot(seed=1)
            assert s0 is not None
            q = make_valid_mcq_payload()
            q["correct_letter"] = "A"
            q["correct_text"] = "Infarto miocardico anteriore acuto"
            q["opzioni"] = [{"letter": o["lettera"], **o} for o in q["opzioni"]]
            s0.status = "ready"
            s0.question = q
            sess.select_option(0, "A")
            self.assertTrue(sess.submit_answer(0))

            s1 = sess.append_next_question_slot(seed=2)
            assert s1 is not None
            s1.status = "ready"
            s1.question = q
            sess.select_option(1, "B")
            self.assertTrue(sess.reveal_solution(1))
            self.assertTrue(s1.revealed_without_answer)
            self.assertIsNone(s1.selected_letter)
            self.assertFalse(sess.reveal_solution(1))
            summ = sess.compute_summary()
            self.assertEqual((summ["answered_count"], summ["correct_count"], summ["revealed_count"]), (1, 1, 1))

            # discard_error_slot frees used_nids and removes empty snapshot from disk
            sess_err = QBankSession.create_from_cards([c1], settings={"ui_language": "en"})
            se = sess_err.append_next_question_slot(seed=1)
            assert se is not None
            used_nid = se.seed_cards[0]["nid"]
            se.status = "error"
            sess_err.save()
            self.assertTrue(storage.session_snapshot_exists(sess_err.session_id))
            self.assertTrue(sess_err.discard_error_slot(0))
            self.assertNotIn(used_nid, sess_err.used_nids)
            self.assertFalse(storage.session_snapshot_exists(sess_err.session_id))


if __name__ == "__main__":
    unittest.main()
