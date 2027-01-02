"""Tests for Open-Access clinical media retrieval, scoring, caching, licensing, Vision reranking, and sanitization."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core import open_access_media
from clinsym_for_anki.core.http_client import HttpResponse
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import (
    MEDIA_ALLOWED_HOSTS,
    OpenAccessMediaProvider,
    _BLOCKED_LICENSE_RE,
    _NEGATION_RE,
    _OPEN_LICENSE_RE,
    _detect_report_modality,
    _deterministic_eo_plan,
    _has_positive_term,
    _sanitize_spoiler_caption,
    media_to_data_uri,
)
from clinsym_for_anki.core.ssm_generator import SSM_QUESTION_RESPONSE_SCHEMA, generate_ssm_question_from_cards
from tests._helpers import make_sample_card, make_valid_png
from tests.test_ssm_generator_core import _raw_llm_mcq


def _fake_png(size: int = 2000) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + (b"\x00" * max(0, size - 8))


class TestOpenAccessMediaAllowlistAndLicensing(unittest.TestCase):
    """Host allowlists, open/NC license filtering, path traversal protection, and LRU data URI cache."""

    def test_thumb_wikimedia_allowed_unlisted_blocked_and_license_regexes(self):
        self.assertIn("thumb.wikimedia.org", MEDIA_ALLOWED_HOSTS)
        self.assertTrue(_OPEN_LICENSE_RE.search("CC BY-SA 4.0"))
        self.assertTrue(_OPEN_LICENSE_RE.search("Public domain"))
        self.assertTrue(_BLOCKED_LICENSE_RE.search("CC BY-NC 4.0"))
        self.assertTrue(_BLOCKED_LICENSE_RE.search("NonCommercial"))

        png = _fake_png(2200)
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            thumb_url = "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ab/Effusion.jpg/860px-Effusion.jpg"
            with patch.object(prov._session, "get", return_value=HttpResponse(200, png)) as mock_get:
                vis = prov._download_image_bytes_for_vision(thumb_url)
                self.assertIsNotNone(vis)
                assert vis is not None
                self.assertEqual(vis[0], "image/png")
                self.assertEqual(vis[1], png)
                lp = prov._download_image(thumb_url)
                self.assertIsNotNone(lp)
                assert lp is not None
                self.assertTrue(Path(lp).is_file())
                self.assertEqual(mock_get.call_count, 2)
                for c in mock_get.call_args_list:
                    self.assertIn("thumb.wikimedia.org", c.kwargs["allowed_hosts"])

            self.assertIsNone(prov._download_image_bytes_for_vision("https://evil.example.org/image.png"))
            self.assertIsNone(prov._download_image("https://evil.example.org/image.png"))

    def test_sibling_prefix_traversal_blocked_and_data_uri_lru_cache(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "cache"
            evil = Path(td) / "cache_evil"
            img_dir = base / "images"
            img_dir.mkdir(parents=True)
            evil.mkdir()
            evil_img = evil / "escape.png"
            evil_img.write_bytes(_fake_png(600))
            prov = OpenAccessMediaProvider(cache_dir=base)
            self.assertIsNone(prov._resolve_local_image_path(str(evil_img)))
            self.assertEqual(media_to_data_uri({"local_path": str(evil_img)}, allowed_dir=img_dir), "")

            # LRU byte cap & clear_local_cache
            p1, p2, p3 = img_dir / "img1.png", img_dir / "img2.png", img_dir / "img3.png"
            for p in (p1, p2, p3):
                p.write_bytes(make_valid_png(12, 12) + b"\x00" * 1000)

            open_access_media.clear_data_uri_mem_cache()
            with patch.object(open_access_media, "_DATA_URI_MAX_CACHE_BYTES", 3600):
                u1 = media_to_data_uri({"local_path": str(p1)}, allowed_dir=img_dir)
                u2 = media_to_data_uri({"local_path": str(p2)}, allowed_dir=img_dir)
                self.assertTrue(u1.startswith("data:image/png;base64,"))
                self.assertTrue(u2.startswith("data:image/png;base64,"))
                media_to_data_uri({"local_path": str(p1)}, allowed_dir=img_dir)
                media_to_data_uri({"local_path": str(p3)}, allowed_dir=img_dir)
                cached_paths = {k[0] for k in open_access_media._DATA_URI_MEM_CACHE.keys()}
                self.assertEqual(len(cached_paths), 2)
                self.assertIn(str(p1.resolve()), cached_paths)
                self.assertIn(str(p3.resolve()), cached_paths)
                self.assertNotIn(str(p2.resolve()), cached_paths)

            prov.clear_local_cache()
            self.assertEqual(len(open_access_media._DATA_URI_MEM_CACHE), 0)

            with patch.object(Path, "iterdir", side_effect=OSError("evicted")):
                self.assertEqual(prov.get_cache_stats()["cached_images"], 0)
            prov.close()


class TestOpenAccessMediaModalityAndScoring(unittest.TestCase):
    """Modality detection, negation rules, AND-group scoring, laterality/territory keys, and EO rules."""

    def test_schema_requires_media_fields_and_multilingual_view_labels(self):
        top_req = SSM_QUESTION_RESPONSE_SCHEMA["required"]
        self.assertIn("physical_exam_media_query_en", top_req)
        self.assertGreater(top_req.index("physical_exam_media_query_en"), top_req.index("esame_obiettivo"))
        item_req = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["esami_effettuati"]["items"]["required"]
        for key in ("tipo_grafico", "media_modality", "media_query_en", "desired_views"):
            self.assertIn(key, item_req)

        self.assertEqual(open_access_media._format_view_label("frontal", "es"), "Proyección frontal (PA/AP)")
        self.assertEqual(open_access_media._format_view_label("frontal", "fr"), "Incidence de face (PA/AP)")
        self.assertEqual(open_access_media._format_view_label("frontal", "de"), "Frontale Aufnahme (PA/AP)")
        eo_de = _deterministic_eo_plan("Erythema migrans am Oberschenkel", lang="de")
        self.assertIsNotNone(eo_de)
        assert eo_de is not None
        self.assertEqual(eo_de["clinical_subject_neutral"], "Ringförmige erythematöse Hautläsion")

    def test_modality_detection_multilingual_and_negations(self):
        cases = [
            ({"titolo_esame": "Transthoracic Echocardiogram", "categoria": "Imaging"}, "ultrasound"),
            ({"titolo_esame": "IRM cérébrale", "categoria": "Imagerie"}, "mri"),
            ({"titolo_esame": "TDM thoracique", "categoria": "Imagerie"}, "ct"),
            ({"titolo_esame": "Échographie abdominale", "categoria": "Imagerie"}, "ultrasound"),
            ({"titolo_esame": "MRT Schädel", "categoria": "Bildgebung"}, "mri"),
            ({"titolo_esame": "Röntgen Thorax", "categoria": "Radiologie"}, "xray"),
            ({"titolo_esame": "Chest Radiograph", "categoria": "Radiology"}, "xray"),
            ({"titolo_esame": "12-lead Electrocardiogram", "categoria": "Cardiology"}, "ecg"),
            ({"titolo_esame": "CPRM con secretina", "categoria": "Imaging", "tipo_grafico": "imaging_card"}, "mri"),
            ({"titolo_esame": "Esame Istologico Cutaneo", "categoria": "Laboratorio"}, "microscopy"),
            ({"titolo_esame": "Coronary Angiography", "categoria": "Imaging"}, "none"),
            ({"titolo_esame": "Coronarografia urgente", "categoria": "Imaging", "tipo_grafico": "imaging_card"}, "none"),
            ({"titolo_esame": "Colonoscopy", "categoria": "Imaging"}, "none"),
            ({"titolo_esame": "EGDS", "categoria": "Imaging", "tipo_grafico": "imaging_card"}, "none"),
            ({"titolo_esame": "TC Torace con mdc", "categoria": "Imaging", "referto_descrittivo": "Al momento biopsia non indicata."}, "ct"),
        ]
        for rep, exp in cases:
            self.assertEqual(_detect_report_modality(rep), exp, f"Failed modality for {rep}")

        for phrase in ("esente da", "privo di", "libero da", "free of", "clear of"):
            self.assertIsNotNone(_NEGATION_RE.search(phrase))
        self.assertFalse(_has_positive_term("Parenchima polmonare esente da addensamenti focali.", r"\baddensament\w*\b"))
        self.assertFalse(_has_positive_term("Cavo pleurico privo di versamento.", r"\bversamento\b"))
        self.assertFalse(_has_positive_term("Lung parenchyma clear of consolidation.", r"\bconsolidation\b"))

    def test_concept_extraction_scoring_gates_short_stems_laterality_and_eo_rules(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))

            # Short-stem word boundary ("pe" must not match "type")
            self.assertEqual(
                prov.score_candidate({"title": "Chest x-ray type radiograph", "description": "Routine", "meta_blob": "chest x-ray type radiograph routine"}, [["pe"]], [], "xray"),
                -1.0,
            )
            self.assertGreater(
                prov.score_candidate({"title": "Acute PE chest radiograph", "description": "Westermark sign", "meta_blob": "acute pe chest radiograph westermark"}, [["pe"]], [], "xray"),
                0.0,
            )

            # Subdural vs epidural CT, PE vs normal CT, erythema migrans vs nodosum
            plan_sdh, mod_sdh, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "ct", "media_query_en": "subdural hematoma brain CT", "titolo_esame": "TC Encefalo"}, "ct", lang="it"
            )
            assert plan_sdh is not None
            self.assertLess(prov.score_candidate({"title": "Epidural hematoma brain CT.png", "description": "biconvex epidural", "meta_blob": "epidural hematoma brain ct"}, plan_sdh["required_concepts"], plan_sdh["forbidden_terms"], mod_sdh), 0.0)
            self.assertGreater(prov.score_candidate({"title": "Subdural hemorrhage brain CT.png", "description": "crescentic subdural", "meta_blob": "subdural hemorrhage brain ct"}, plan_sdh["required_concepts"], plan_sdh["forbidden_terms"], mod_sdh), 0.0)

            plan_pe, mod_pe, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "ct", "media_query_en": "CT pulmonary embolism", "titolo_esame": "Angio-TC Torace"}, "ct", lang="it"
            )
            assert plan_pe is not None
            self.assertLess(prov.score_candidate({"title": "Normal chest CT.png", "description": "normal parenchyma", "meta_blob": "normal chest ct pulmonary parenchyma"}, plan_pe["required_concepts"], plan_pe["forbidden_terms"], mod_pe), 0.0)

            em_req = open_access_media._build_required_concept_groups(["erythema", "migrans"])
            self.assertLess(prov.score_candidate({"title": "Erythema nodosum legs.jpg", "description": "nodules", "meta_blob": "erythema nodosum legs nodules"}, em_req, [], "clinical_photo"), 0.0)

            # Cross-modality description allowed, wrong title rejected, microscope slide allowed
            self.assertGreater(prov.score_candidate({"title": "Right_pleural_effusion_CXR.jpg", "description": "Chest X-ray confirmed on CT", "meta_blob": "right pleural effusion chest x-ray radiograph ct"}, [["effusi", "fluid"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["xray"]), "xray"), 0.0)
            self.assertLess(prov.score_candidate({"title": "Chest_CT_pleural_effusion.jpg", "description": "Chest X-ray comparison", "meta_blob": "chest ct pleural effusion x-ray"}, [["effusi", "fluid"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["xray"]), "xray"), 0.0)
            self.assertGreater(prov.score_candidate({"title": "Schistocytes_blood_smear.jpg", "description": "High-power microscope slide", "meta_blob": "schistocytes blood smear microscope slide"}, [["schist", "fragment"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["microscopy"]), "microscopy"), 0.0)
            self.assertLess(prov.score_candidate({"title": "Gallstones CT.png", "description": "CT abdomen", "meta_blob": "gallstones ct abdomen"}, [["gallst"]], [], "ultrasound"), 0.0)
            self.assertLess(prov.score_candidate({"title": "Schistocytes diagram.png", "description": "Illustration", "meta_blob": "schistocytes illustration"}, [["schist"]], [], "microscopy"), 0.0)

            # Contralateral side rejection + cache key distinction for side & territory
            plan_rp, mod_rp, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "xray", "media_query_en": "right pneumothorax chest x-ray", "titolo_esame": "RX Torace", "referto_descrittivo": "Falda aerea apico-laterale destra."},
                "xray",
                lang="it",
            )
            plan_lp, _, _ = prov._build_plan_from_ai_media_hint(
                {"media_modality": "xray", "media_query_en": "left pneumothorax chest x-ray", "titolo_esame": "RX Torace", "referto_descrittivo": "Falda aerea apico-laterale sinistra."},
                "xray",
                lang="it",
            )
            assert plan_rp is not None and plan_lp is not None
            self.assertEqual(plan_rp["expected_side"], "right")
            self.assertEqual(plan_lp["expected_side"], "left")
            seen_keys: list[str] = []
            orig_load = prov._load_cached_pattern
            with patch.object(prov, "_load_cached_pattern", side_effect=lambda k: (seen_keys.append(k), orig_load(k))[1]), patch.object(
                prov, "_resolve_plan_multi", return_value=[]
            ):
                prov.fetch_all_for_report({"titolo_esame": "RX Torace", "categoria": "Imaging", "media_modality": "xray", "media_query_en": "pneumothorax chest xray", "referto_descrittivo": "Right pneumothorax."}, lang="en")
                prov.fetch_all_for_report({"titolo_esame": "RX Torace", "categoria": "Imaging", "media_modality": "xray", "media_query_en": "pneumothorax chest xray", "referto_descrittivo": "Left pneumothorax."}, lang="en")
                prov.fetch_all_for_report({"titolo_esame": "ECG", "categoria": "ECG", "media_modality": "ecg", "media_query_en": "stemi 12 lead ecg", "referto_descrittivo": "ST elevation in inferior leads II, III, aVF."}, lang="en")
                prov.fetch_all_for_report({"titolo_esame": "ECG", "categoria": "ECG", "media_modality": "ecg", "media_query_en": "stemi 12 lead ecg", "referto_descrittivo": "ST elevation in anterior leads V1-V4."}, lang="en")
                prov.fetch_for_physical_exam("Right facial droop", ai_query_en="facial droop clinical photo", lang="en")
                prov.fetch_for_physical_exam("Left facial droop", ai_query_en="facial droop clinical photo", lang="en")
            self.assertEqual(len(seen_keys), 6)
            self.assertNotEqual(seen_keys[0], seen_keys[1])
            self.assertNotEqual(seen_keys[2], seen_keys[3])
            self.assertNotEqual(seen_keys[4], seen_keys[5])
            self.assertLess(
                prov.score_candidate(
                    {"title": "Left pneumothorax chest x-ray.png", "description": "left pneumothorax", "meta_blob": "left pneumothorax chest x-ray radiograph frontal"},
                    plan_rp["required_concepts"],
                    plan_rp["forbidden_terms"],
                    mod_rp,
                    expected_side=plan_rp["expected_side"],
                ),
                0.0,
            )

            # Tightened deterministic EO rules
            self.assertIsNone(_deterministic_eo_plan("Vescicole pruriginose diffuse al tronco compatibili con varicella."))
            self.assertIsNone(_deterministic_eo_plan("Petecchie puntiformi sul palato molle in faringotonsillite."))
            self.assertIsNone(_deterministic_eo_plan("Proptosi unilaterale dolorosa sinistra con edema palpebrale."))
            self.assertIsNotNone(_deterministic_eo_plan("Esoftalmo bilaterale con retrazione palpebrale e oftalmopatia di Graves."))


class TestOpenAccessMediaSearchVisionAndSanitization(unittest.TestCase):
    """Wikipedia/Open-i search, cooldown separation, Vision reranking fail-closed/fallback, and spoiler sanitization."""

    def test_wikipedia_fallback_and_openi_parser(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            calls: list[dict] = []

            def _fake_wiki_get(url, **kw):
                params = kw.get("params") or {}
                calls.append({"url": url, "params": params})
                if params.get("list") == "search":
                    return HttpResponse(200, b'{"query":{"search":[{"title":"List of lung diseases"},{"title":"Pleural effusion"}]}}')
                if params.get("prop") == "pageimages|images":
                    return HttpResponse(200, b'{"query":{"pages":[{"title":"Pleural effusion","pageimage":"Effusion.jpg","images":[]}]}}')
                return HttpResponse(
                    200,
                    (
                        '{"query":{"pages":[{"title":"File:Effusion.jpg","imageinfo":[{"mediatype":"BITMAP",'
                        '"mime":"image/jpeg","width":1200,"height":900,'
                        '"thumburl":"https://thumb.wikimedia.org/eff.jpg",'
                        '"descriptionurl":"https://commons.wikimedia.org/wiki/File:Effusion.jpg",'
                        '"extmetadata":{"LicenseShortName":{"value":"CC BY 4.0"},'
                        '"ImageDescription":{"value":"Right pleural effusion chest x-ray"}}}]}]}}'
                    ).encode("utf-8"),
                )

            with patch.object(prov._session, "get", side_effect=_fake_wiki_get):
                res = prov._search_wikipedia_images("", modality="xray", fallback_query="right pleural effusion chest radiography")
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["image_url"], "https://thumb.wikimedia.org/eff.jpg")

            # Open-i HTML maintenance triggers cooldown; valid JSON normalizes PMCID
            with patch.object(prov._session, "get", return_value=HttpResponse(200, b"<!DOCTYPE html><html>Maintenance</html>", headers={"Content-Type": "text/html"})):
                prov._reset_transient_error()
                self.assertEqual(prov._search_openi("pneumothorax", modality="xray"), [])
                self.assertTrue(prov._had_transient_error())
                self.assertGreater(prov._openi_cooldown_until, 0.0)
            prov.close()

            prov2 = OpenAccessMediaProvider(cache_dir=Path(td))
            payload = (
                '{"list":[{"title":"Case report","imgLarge":"/imgs/512/test.png",'
                '"image":{"caption":"Frontal chest radiograph showing pneumothorax"},'
                '"pmcid":"1234567","licenseText":"CC BY 4.0"}]}'
            ).encode("utf-8")
            with patch.object(prov2._session, "get", return_value=HttpResponse(200, payload, headers={"Content-Type": "application/json"})):
                out2 = prov2._search_openi("pneumothorax", modality="xray")
            self.assertEqual(out2[0]["pmcid"], "PMC1234567")
            self.assertEqual(out2[0]["source_page_url"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/")
            prov2.close()

    def test_cooldown_separation_slide_guard_and_stop_event(self):
        with tempfile.TemporaryDirectory() as td:
            prov2 = OpenAccessMediaProvider(cache_dir=Path(td))
            try:
                # Cooldown separation: CirrusSearch & thumb 429 do not poison main Commons cooldown
                with patch.object(prov2._session, "get", return_value=HttpResponse(200, b'{"error":{"code":"cirrussearch-too-busy-error"}}')):
                    self.assertEqual(prov2._search_commons("pneumothorax"), [])
                self.assertGreater(prov2._commons_search_cooldown_until, 0.0)
                self.assertEqual(prov2._commons_cooldown_until, 0.0)

                # _fetch_commons_by_titles is NOT blocked by CirrusSearch cooldown
                titles_payload = (
                    '{"query":{"pages":[{"title":"File:Example.jpg","imageinfo":[{"mediatype":"BITMAP",'
                    '"mime":"image/jpeg","width":900,"height":700,'
                    '"thumburl":"https://upload.wikimedia.org/ex.jpg",'
                    '"descriptionurl":"https://commons.wikimedia.org/wiki/File:Example.jpg",'
                    '"extmetadata":{"LicenseShortName":{"value":"CC BY 4.0"},'
                    '"ImageDescription":{"value":"Example chest xray"}}}]}]}}'
                ).encode("utf-8")
                with patch.object(prov2._session, "get", return_value=HttpResponse(200, titles_payload)):
                    fetched = prov2._fetch_commons_by_titles(["File:Example.jpg"])
                self.assertEqual(len(fetched), 1)

                # Transient error tracking resets and marks properly
                prov2._reset_transient_error()
                self.assertFalse(prov2._had_transient_error())
                prov2._mark_transient_error()
                self.assertTrue(prov2._had_transient_error())

                # Slide guard recognizes full English stems (histology / biopsy / microscopy)
                sc_hist = prov2.score_candidate(
                    {
                        "title": "Histology slide lung adenocarcinoma",
                        "description": "Biopsy microscopy specimen",
                        "meta_blob": "histology slide lung adenocarcinoma biopsy microscopy",
                    },
                    [["lung"]],
                    [],
                    "clinical_photo",
                )
                self.assertGreater(sc_hist, 0)

                with patch.object(prov2._session, "get", return_value=HttpResponse(429, b"slow down", headers={"Retry-After": "15"})):
                    self.assertIsNone(prov2._download_image_bytes_for_vision("https://thumb.wikimedia.org/t.png"))
                self.assertGreater(prov2._thumb_cooldown_until, 0.0)
                self.assertEqual(prov2._commons_cooldown_until, 0.0)

                # Stop event interrupts parallel search promptly
                stop = threading.Event()
                with patch.object(prov2, "_search_wikipedia_images", return_value=[]), patch.object(
                    prov2, "_search_commons", side_effect=lambda *_a, **_kw: (time.sleep(2.0) or [])
                ), patch.object(
                    prov2, "_search_openi", side_effect=lambda *_a, **_kw: (time.sleep(0.05), stop.set(), [])[-1]
                ):
                    t0 = time.monotonic()
                    res_stop = prov2._resolve_plan_multi(
                        {"modality": "xray", "search_query_en": "pneumonia chest xray", "wiki_hint": "", "required_concepts": [["pneumonia"]], "forbidden_terms": []},
                        stop_event=stop,
                    )
                self.assertEqual(res_stop, [])
                self.assertLess(time.monotonic() - t0, 0.8)
            finally:
                prov2.close()

    def test_vision_reranker_single_download_and_404_fallback(self):
        fake_png = _fake_png(2048)

        # 1. Single download per URL + multi-projection pairing
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            vis_cands = [
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/img_frontal.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:F.png",
                    "license_name": "CC BY 4.0",
                    "author": "Dr A",
                    "title": "Pneumothorax PA chest radiograph.png",
                    "description": "Frontal PA chest x-ray pneumothorax.",
                    "meta_blob": "pneumothorax pa frontal chest radiograph x-ray",
                    "width": 900,
                    "height": 900,
                    "pmcid": "",
                },
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/img_lateral.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:L.png",
                    "license_name": "CC BY 4.0",
                    "author": "Dr B",
                    "title": "Pneumothorax lateral chest radiograph.png",
                    "description": "Lateral chest x-ray pneumothorax.",
                    "meta_blob": "pneumothorax lateral chest radiograph x-ray",
                    "width": 900,
                    "height": 900,
                    "pmcid": "",
                },
            ]
            vis_llm = MagicMock(spec=LLMClient)
            vis_llm.has_gemini_key = True
            vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            vis_llm.chat_vision_json.return_value = {
                "selected": [
                    {"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False},
                    {"index": 1, "view_tag": "lateral", "matches_pathology": True, "has_spoiler_or_arrows": False},
                ]
            }
            dl_counts: dict[str, int] = {}

            def _counting_get(url, **kw):
                dl_counts[url] = dl_counts.get(url, 0) + 1
                return HttpResponse(200, fake_png)

            rep = {
                "titolo_esame": "Radiografia del torace",
                "categoria": "Imaging",
                "media_modality": "xray",
                "media_query_en": "pneumothorax chest x-ray",
                "desired_views": ["frontal", "lateral"],
                "referto_descrittivo": "Falda aerea apico-laterale destra.",
            }
            with patch.object(prov, "_search_wikipedia_images", return_value=[]), patch.object(
                prov, "_search_commons", return_value=vis_cands
            ), patch.object(prov, "_search_openi", return_value=[]), patch.object(
                prov._session, "get", side_effect=_counting_get
            ):
                picked = prov.fetch_all_for_report(rep, secret_diagnosis="Pneumotorace", lang="it", llm_client=vis_llm, llm_model="gemini::gemini-2.5-pro")

            self.assertEqual(len(picked), 2)
            self.assertEqual(dl_counts.get("https://upload.wikimedia.org/img_frontal.png"), 1)
            self.assertEqual(dl_counts.get("https://upload.wikimedia.org/img_lateral.png"), 1)

            # 2. 404 from flash-lite falls back to active model
            models_tried: list[str] = []

            def _vision_404_then_ok(**kw):
                models_tried.append(kw["model"])
                if kw["model"] == "gemini::gemini-2.5-flash-lite":
                    raise RuntimeError("Google Gemini API error (404): model not found")
                return {"selected": [{"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False}]}

            vis_llm.chat_vision_json.side_effect = _vision_404_then_ok
            with patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)):
                v_used, v_picked, _ = prov._vision_rerank_candidates(
                    vis_llm, "gemini::gemini-2.5-pro", [(60.0, vis_cands[0])], "xray", "RX Torace", "pneumothorax", False, ("frontal",), "it"
                )
            self.assertTrue(v_used and len(v_picked) == 1)
            self.assertEqual(models_tried, ["gemini::gemini-2.5-flash-lite", "gemini::gemini-2.5-pro"])
            prov.close()

    def test_vision_reranker_fails_closed_without_caching(self):
        fake_png = _fake_png(2048)

        # Vision failure fails closed (no unverified fallback & no 30-day cache write)
        with tempfile.TemporaryDirectory() as td:
            prov_fail = OpenAccessMediaProvider(cache_dir=Path(td))
            failing_llm = MagicMock(spec=LLMClient)
            failing_llm.has_gemini_key = True
            failing_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"
            failing_llm.chat_vision_json.side_effect = RuntimeError("vision timeout")
            cand = {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/unverified_ptx.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:Unverified.png",
                "license_name": "CC BY 4.0",
                "author": "Dr X",
                "title": "Right pneumothorax chest radiograph.png",
                "description": "Chest x-ray right pneumothorax.",
                "meta_blob": "right pneumothorax chest x-ray radiograph",
                "width": 900,
                "height": 900,
                "pmcid": "",
            }
            rep_fail = {
                "titolo_esame": "RX Torace",
                "categoria": "Imaging",
                "media_modality": "xray",
                "media_query_en": "right pneumothorax chest x-ray",
                "referto_descrittivo": "Falda aerea destra.",
            }
            with patch.object(prov_fail, "_search_wikipedia_images", return_value=[]), patch.object(
                prov_fail, "_search_commons", return_value=[cand]
            ), patch.object(prov_fail, "_search_openi", return_value=[]), patch.object(
                prov_fail._session, "get", return_value=HttpResponse(200, fake_png)
            ):
                res_fail = prov_fail.fetch_all_for_report(rep_fail, secret_diagnosis="Pneumotorace", lang="it", llm_client=failing_llm, llm_model="gemini::gemini-2.5-pro")
            self.assertEqual(res_fail, [])
            cached_files = list((Path(td) / "queries").glob("*.json")) if (Path(td) / "queries").exists() else []
            self.assertEqual(cached_files, [])
            prov_fail.close()

    def test_caption_sanitization_and_unsanitized_provider_passthrough(self):
        cap = _sanitize_spoiler_caption(
            "ECG showing Inferior STEMI treated with Aspirin",
            diagnosis="Aspirin 300 mg || Inferior STEMI (MI)",
            lang="en",
        )
        self.assertNotIn("Inferior STEMI", cap)
        self.assertNotIn("Aspirin", cap)

        raw = _raw_llm_mcq(
            vignette="Giovane uomo con dolore toracico improvviso.",
            eo="Quadro di pneumotorace destro con ipofonesi.",
            options=[
                {"testo": "Pneumotorace spontaneo", "corretta": True, "spiegazione": "Tipica falda aerea."},
                {"testo": "Polmonite lobare", "corretta": False, "spiegazione": "No."},
                {"testo": "Versamento pleurico", "corretta": False, "spiegazione": "No."},
                {"testo": "Embolia polmonare", "corretta": False, "spiegazione": "No."},
                {"testo": "Asma bronchiale", "corretta": False, "spiegazione": "No."},
            ],
            esami=[
                {
                    "titolo_esame": "RX Torace",
                    "unita_operativa": "Radiologia",
                    "categoria": "Imaging",
                    "valori_tabella": [],
                    "referto_descrittivo": "Segni compatibili con pneumotorace apicale destro.",
                    "tipo_grafico": "imaging_card",
                    "media_modality": "none",
                    "media_query_en": "",
                    "desired_views": [],
                    "dati_grafico": {"imaging_segni_chiave": ["pneumotorace apicale"]},
                }
            ],
        )
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = raw
        captured: dict = {}

        class _SpyMedia:
            def fetch_all_for_report(self, report, secret_diagnosis="", lang="it", **kwargs):
                captured["rep"] = dict(report)
                captured["secret"] = secret_diagnosis
                return []

            def fetch_for_physical_exam(self, finding_text, secret_diagnosis="", lang="it", **kwargs):
                captured["eo"] = finding_text
                return []

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[make_sample_card(topic_hint="Pneumotorace", cloze_targets=["pneumotorace"])],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=True,
            media_provider=_SpyMedia(),
        )
        self.assertIn("pneumotorace", captured["rep"]["referto_descrittivo"].lower())
        self.assertIn("pneumotorace", captured["eo"].lower())
        self.assertNotIn("pneumotorace", q["esami_effettuati"][0]["referto_descrittivo"].lower())
        self.assertNotIn("pneumotorace", q["vignetta_clinica"]["esame_obiettivo"].lower())

    def test_reusable_canonical_cache_multi_projection_and_vision_early_return(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            prov = OpenAccessMediaProvider(cache_dir=cache_dir)
            fake_png = _fake_png(2048)
            fake_cands = [
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/pneumonia_pa.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:Pneumonia_PA.png",
                    "license_name": "CC BY-SA 4.0",
                    "author": "Dr. Radiologist",
                    "title": "Right lower lobe pneumonia PA chest x-ray.png",
                    "description": "Posteroanterior (PA) chest radiograph showing right lower lobe pneumonia consolidation.",
                    "meta_blob": "right lower lobe pneumonia pa chest x-ray posteroanterior chest radiograph consolidation",
                    "width": 1200,
                    "height": 1200,
                    "pmcid": "",
                },
                {
                    "source_name": "Wikimedia Commons",
                    "image_url": "https://upload.wikimedia.org/pneumonia_lat.png",
                    "source_page_url": "https://commons.wikimedia.org/wiki/File:Pneumonia_Lat.png",
                    "license_name": "CC BY-SA 4.0",
                    "author": "Dr. Radiologist",
                    "title": "Right lower lobe pneumonia lateral chest x-ray.png",
                    "description": "Lateral view chest radiograph confirming right lower lobe pneumonia consolidation.",
                    "meta_blob": "right lower lobe pneumonia lateral view chest x-ray radiograph consolidation",
                    "width": 1200,
                    "height": 1200,
                    "pmcid": "",
                },
            ]
            rep1 = {"titolo_esame": "RX Torace in 2 proiezioni (PA e LL)", "categoria": "Imaging", "referto_descrittivo": "Addensamento basale destro compatibile con polmonite."}
            rep2 = {"titolo_esame": "Chest X-ray PA + Lateral", "categoria": "Imaging", "referto_descrittivo": "Consolidamento polmonare lobare inferiore destro (polmonite)."}

            with patch.object(prov, "_search_wikipedia_images", return_value=[]) as m_wiki, patch.object(
                prov, "_search_commons", return_value=fake_cands
            ) as m_comm, patch.object(prov, "_search_openi", return_value=[]) as m_openi, patch.object(
                prov._session, "get", return_value=HttpResponse(200, fake_png)
            ):
                imgs1 = prov.fetch_all_for_report(rep1, secret_diagnosis="Polmonite", lang="it")
                self.assertEqual(len(imgs1), 2)
                self.assertIn("Proiezione frontale (PA/AP)", {im["view_label"] for im in imgs1})
                self.assertIn("Proiezione latero-laterale (LL)", {im["view_label"] for im in imgs1})

                calls_after = m_comm.call_count
                imgs2 = prov.fetch_all_for_report(rep2, secret_diagnosis="Pneumonia", lang="en")
                self.assertEqual(len(imgs2), 2)
                self.assertEqual(m_comm.call_count, calls_after)
                self.assertEqual(m_wiki.call_count, 1)
                self.assertEqual(m_openi.call_count, 1)
                self.assertIn("Frontal view (PA/AP)", {im["view_label"] for im in imgs2})
                self.assertEqual(prov.get_cache_stats()["cached_patterns"], 1)

            # Vision reranker early-return 3-tuple contract when no Gemini key
            no_key = LLMClient(gemini_api_key="")
            v_used, v_picked, v_rej = prov._vision_rerank_candidates(
                no_key, "gemini::gemini-2.5-flash", [(60.0, {"image_url": "https://upload.wikimedia.org/a.png"})],
                "xray", "RX", "pneumonia", False, (), "it",
            )
            self.assertEqual((v_used, v_picked, v_rej), (False, [], set()))
            prov.close()


if __name__ == "__main__":
    unittest.main()
