"""Regression tests for Open-Access media retrieval P0 + P1 root-cause fixes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core.card_extractor import ExtractedCard
from clinsym_for_anki.core.http_client import HttpResponse
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core import open_access_media
from clinsym_for_anki.core.open_access_media import (
    MEDIA_ALLOWED_HOSTS,
    OpenAccessMediaProvider,
    _NEGATION_RE,
    _detect_report_modality,
    _has_positive_term,
)
from clinsym_for_anki.core.ssm_generator import (
    SSM_QUESTION_RESPONSE_SCHEMA,
    generate_ssm_question_from_cards,
)


def _fake_png(size: int = 2000) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + (b"\x00" * max(0, size - 8))


class TestOpenAccessMediaFixes(unittest.TestCase):
    # 1. thumb.wikimedia.org whitelisted, unauthorized hosts still rejected
    def test_thumb_wikimedia_org_allowed_and_unlisted_blocked(self):
        self.assertIn("thumb.wikimedia.org", MEDIA_ALLOWED_HOSTS)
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

            # Unauthorized host remains rejected by HttpSession.get validation
            self.assertIsNone(prov._download_image_bytes_for_vision("https://evil.example.org/image.png"))
            self.assertIsNone(prov._download_image("https://evil.example.org/image.png"))

    # 2. SSM_QUESTION_RESPONSE_SCHEMA requires media fields
    def test_schema_requires_media_fields(self):
        top_req = SSM_QUESTION_RESPONSE_SCHEMA["required"]
        self.assertIn("physical_exam_media_query_en", top_req)
        self.assertGreater(top_req.index("physical_exam_media_query_en"), top_req.index("esame_obiettivo"))

        item_req = SSM_QUESTION_RESPONSE_SCHEMA["properties"]["esami_effettuati"]["items"]["required"]
        for key in ("tipo_grafico", "media_modality", "media_query_en", "desired_views"):
            self.assertIn(key, item_req, f"Missing required field in esami_effettuati.items.required: {key}")

    # 3. AI query concept extraction, synonym symmetry, and pneumonia/pneumothorax disambiguation
    def test_ai_query_concept_extraction_and_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))

            cases = [
                (
                    {"titolo_esame": "RX Torace", "media_modality": "xray", "media_query_en": "right pleural effusion chest radiography"},
                    {"title": "Pleural effusion CXR.jpg", "description": "Right pleural effusion on chest radiograph", "meta_blob": "pleural effusion cxr chest radiograph right"},
                ),
                (
                    {"titolo_esame": "Ecocardiogramma", "media_modality": "ultrasound", "media_query_en": "pericardial effusion echocardiogram"},
                    {"title": "Pericardial effusion echo.jpg", "description": "Transthoracic echocardiogram showing pericardial effusion", "meta_blob": "pericardial effusion echocardiogram tte"},
                ),
                (
                    {"titolo_esame": "ECG 12 derivazioni", "media_modality": "ecg", "media_query_en": "inferior STEMI 12 lead ECG"},
                    {"title": "Inferior_myocardial_infarction_ECG.jpg", "description": "12-lead ECG showing inferior ST elevation", "meta_blob": "inferior myocardial infarction ecg 12-lead st elevation"},
                ),
                (
                    {"titolo_esame": "Angio-TC Torace", "media_modality": "ct", "media_query_en": "acute pulmonary embolism CT angiography"},
                    {"title": "Pulmonary_embolism_CTPA.jpg", "description": "CT pulmonary angiography showing thromboembolism", "meta_blob": "pulmonary embolism ctpa ct angiography thromboembolism"},
                ),
                (
                    {"titolo_esame": "Striscio di sangue", "media_modality": "microscopy", "media_query_en": "schistocytes peripheral blood smear"},
                    {"title": "Schistocytes_blood_smear.jpg", "description": "Microscope slide of blood smear with fragmented RBCs", "meta_blob": "schistocytes blood smear microscopy fragmented rbc"},
                ),
                (
                    {"titolo_esame": "Eco-Doppler venoso", "media_modality": "ultrasound", "media_query_en": "deep vein thrombosis venous doppler ultrasound"},
                    {"title": "Femoral_thrombosis_ultrasound.jpg", "description": "Venous Doppler ultrasound demonstrating thrombosis", "meta_blob": "femoral thrombosis venous doppler ultrasound"},
                ),
                (
                    {"titolo_esame": "ECG", "media_modality": "ecg", "media_query_en": "hyperkalemia peaked T waves ECG"},
                    {"title": "Hyperkalemia_ECG.jpg", "description": "12-lead ECG in hyperkalemia", "meta_blob": "hyperkalemia ecg 12-lead"},
                ),
            ]
            for rep, good_cand in cases:
                plan, mod, _ = prov._build_plan_from_ai_media_hint(rep, rep["media_modality"], lang="en")
                self.assertIsNotNone(plan, f"Plan was None for {rep['media_query_en']}")
                assert plan is not None
                sc = prov.score_candidate(
                    good_cand,
                    plan["required_concepts"],
                    plan["forbidden_terms"],
                    mod,
                    expected_side=plan["expected_side"],
                    expected_territory=plan["expected_territory"],
                )
                self.assertGreater(sc, 0.0, f"Expected positive score for {rep['media_query_en']} -> {good_cand['title']} (req={plan['required_concepts']})")

            # Pneumonia vs pneumothorax cross-rejection
            p_pna, m_pna, _ = prov._build_plan_from_ai_media_hint(
                {"titolo_esame": "RX Torace", "media_modality": "xray", "media_query_en": "pneumonia chest x-ray"},
                "xray",
                lang="en",
            )
            p_ptx, m_ptx, _ = prov._build_plan_from_ai_media_hint(
                {"titolo_esame": "RX Torace", "media_modality": "xray", "media_query_en": "pneumothorax chest x-ray"},
                "xray",
                lang="en",
            )
            assert p_pna is not None and p_ptx is not None
            pna_cand = {"title": "Pneumonia_chest_x-ray.jpg", "description": "Chest radiograph with consolidation", "meta_blob": "pneumonia chest x-ray radiograph consolidation"}
            ptx_cand = {"title": "Pneumothorax_chest_x-ray.jpg", "description": "Chest radiograph with collapsed lung", "meta_blob": "pneumothorax chest x-ray radiograph collapsed lung"}
            self.assertLess(prov.score_candidate(ptx_cand, p_pna["required_concepts"], p_pna["forbidden_terms"], m_pna), 0.0)
            self.assertLess(prov.score_candidate(pna_cand, p_ptx["required_concepts"], p_ptx["forbidden_terms"], m_ptx), 0.0)
            self.assertGreater(prov.score_candidate(pna_cand, p_pna["required_concepts"], p_pna["forbidden_terms"], m_pna), 0.0)
            self.assertGreater(prov.score_candidate(ptx_cand, p_ptx["required_concepts"], p_ptx["forbidden_terms"], m_ptx), 0.0)

            # Physical exam AI query drops anatomical/photo noise and matches erythema nodosum
            en_cand = {
                "source_name": "Wikimedia Commons",
                "image_url": "https://upload.wikimedia.org/en.png",
                "source_page_url": "https://commons.wikimedia.org/wiki/File:En.png",
                "license_name": "CC BY 4.0",
                "author": "Dr",
                "title": "Erythema_nodosum_shins.jpg",
                "description": "Tender nodules of erythema nodosum",
                "meta_blob": "erythema nodosum shins tender nodules",
            }
            with (
                patch.object(prov, "_search_wikipedia_images", return_value=[en_cand]),
                patch.object(prov, "_search_commons", return_value=[]),
                patch.object(prov, "_search_openi", return_value=[]),
                patch.object(prov._session, "get", return_value=HttpResponse(200, _fake_png(2200))),
            ):
                eo_items = prov.fetch_for_physical_exam(
                    "Noduli sottocutanei eritematosi dolenti",
                    secret_diagnosis="Sarcoidosi",
                    lang="it",
                    ai_query_en="erythema nodosum lower leg clinical photograph",
                )
            self.assertEqual(len(eo_items), 1)

    # 4. Wikipedia list=search fallback inside _search_wikipedia_images
    def test_wikipedia_search_fallback_when_wiki_hint_empty(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            calls: list[dict] = []

            def _fake_get(url, **kw):
                params = kw.get("params") or {}
                calls.append({"url": url, "params": params})
                if params.get("list") == "search":
                    return HttpResponse(
                        200,
                        b'{"query":{"search":[{"title":"List of lung diseases"},{"title":"Pleural effusion"}]}}',
                    )
                if params.get("prop") == "pageimages|images":
                    return HttpResponse(
                        200,
                        b'{"query":{"pages":[{"title":"Pleural effusion","pageimage":"Effusion.jpg","images":[]}]}}',
                    )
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

            with patch.object(prov._session, "get", side_effect=_fake_get):
                res = prov._search_wikipedia_images("", modality="xray", fallback_query="right pleural effusion chest radiography")

            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["image_url"], "https://thumb.wikimedia.org/eff.jpg")
            self.assertTrue(any(c["params"].get("list") == "search" for c in calls))
            page_call = next(c for c in calls if c["params"].get("prop") == "pageimages|images")
            self.assertEqual(page_call["params"]["titles"], "Pleural effusion")

    # 5. Open-i HTML 200 maintenance page + image.caption + PMC normalization
    def test_openi_html_200_cooldown_and_json_parser(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            html_body = b"<!DOCTYPE html><html><title>Maintenance</title><h1>Under maintenance</h1></html>"
            with patch.object(
                prov._session,
                "get",
                return_value=HttpResponse(200, html_body, headers={"Content-Type": "text/html"}),
            ):
                prov._reset_transient_error()
                out = prov._search_openi("pneumothorax", modality="xray")
                self.assertEqual(out, [])
                self.assertTrue(prov._had_transient_error())
                self.assertGreater(prov._openi_cooldown_until, 0.0)

        with tempfile.TemporaryDirectory() as td:
            prov2 = OpenAccessMediaProvider(cache_dir=Path(td))
            payload = (
                '{"list":[{"title":"Case report",'
                '"imgLarge":"/imgs/512/test.png",'
                '"image":{"caption":"Frontal chest radiograph showing pneumothorax"},'
                '"pmcid":"1234567",'
                '"licenseText":"CC BY 4.0"}]}'
            ).encode("utf-8")
            with patch.object(
                prov2._session,
                "get",
                return_value=HttpResponse(200, payload, headers={"Content-Type": "application/json"}),
            ):
                out2 = prov2._search_openi("pneumothorax", modality="xray")
            self.assertEqual(len(out2), 1)
            self.assertEqual(out2[0]["pmcid"], "PMC1234567")
            self.assertEqual(out2[0]["source_page_url"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/")
            self.assertIn("Frontal chest radiograph", out2[0]["description"])

    # 6. Cooldown separation & parallel worker transient error propagation
    def test_cooldown_separation_and_parallel_error_propagation(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            with patch.object(
                prov._session,
                "get",
                return_value=HttpResponse(200, b'{"error":{"code":"cirrussearch-too-busy-error"}}'),
            ):
                self.assertEqual(prov._search_commons("pneumothorax"), [])
            self.assertGreater(prov._commons_search_cooldown_until, 0.0)
            self.assertEqual(prov._commons_cooldown_until, 0.0)

            # _fetch_commons_by_titles & _search_wikipedia_images are NOT blocked by CirrusSearch cooldown
            with patch.object(prov._session, "get", return_value=HttpResponse(200, b'{"query":{"pages":[]}}')) as mg:
                prov._fetch_commons_by_titles(["File:Example.jpg"])
                prov._search_wikipedia_images("Pneumothorax")
                self.assertGreaterEqual(mg.call_count, 2)

            # maxlag also sets _commons_search_cooldown_until only
            prov._commons_search_cooldown_until = 0.0
            with patch.object(prov._session, "get", return_value=HttpResponse(200, b'{"error":{"code":"maxlag"}}')):
                self.assertEqual(prov._search_commons("pneumonia"), [])
            self.assertGreater(prov._commons_search_cooldown_until, 0.0)
            self.assertEqual(prov._commons_cooldown_until, 0.0)

            # Thumbnail 429 sets _thumb_cooldown_until without touching _commons_cooldown_until
            with patch.object(
                prov._session,
                "get",
                return_value=HttpResponse(429, b"slow down", headers={"Retry-After": "15"}),
            ):
                self.assertIsNone(prov._download_image_bytes_for_vision("https://thumb.wikimedia.org/t.png"))
            self.assertGreater(prov._thumb_cooldown_until, 0.0)
            self.assertEqual(prov._commons_cooldown_until, 0.0)

            # Parallel worker transient error prevents poisoning _neg_mem_cache
            prov2 = OpenAccessMediaProvider(cache_dir=Path(td))

            def _worker_fail(*args, **kwargs):
                prov2._mark_transient_error()
                return []

            rep = {
                "titolo_esame": "RX Torace",
                "categoria": "Imaging",
                "media_modality": "xray",
                "media_query_en": "pneumothorax chest x-ray",
                "referto_descrittivo": "Falda aerea.",
            }
            with (
                patch.object(prov2, "_search_wikipedia_images", return_value=[]),
                patch.object(prov2, "_search_commons", side_effect=_worker_fail),
                patch.object(prov2, "_search_openi", return_value=[]),
            ):
                res = prov2.fetch_all_for_report(rep, secret_diagnosis="Pneumotorace", lang="it")
            self.assertEqual(res, [])
            self.assertEqual(len(prov2._neg_mem_cache), 0)

    # 7. _NEGATION_RE Italian/English phrases
    def test_negation_regex_italian_and_english(self):
        self.assertIsNotNone(_NEGATION_RE.search("esente da"))
        self.assertIsNotNone(_NEGATION_RE.search("privo di"))
        self.assertIsNotNone(_NEGATION_RE.search("libero da"))
        self.assertIsNotNone(_NEGATION_RE.search("free of"))
        self.assertIsNotNone(_NEGATION_RE.search("clear of"))
        self.assertFalse(_has_positive_term("Parenchima polmonare esente da addensamenti focali.", r"\baddensament\w*\b"))
        self.assertFalse(_has_positive_term("Cavo pleurico privo di versamento.", r"\bversamento\b"))
        self.assertFalse(_has_positive_term("Lung parenchyma clear of consolidation.", r"\bconsolidation\b"))

    # 8. _detect_report_modality ordering & non-RX guards
    def test_detect_report_modality_ordering(self):
        self.assertEqual(_detect_report_modality({"titolo_esame": "CPRM con secretina", "categoria": "Imaging", "tipo_grafico": "imaging_card"}), "mri")
        self.assertEqual(_detect_report_modality({"titolo_esame": "Esame Istologico Cutaneo", "categoria": "Laboratorio"}), "microscopy")
        self.assertEqual(_detect_report_modality({"titolo_esame": "Coronarografia urgente", "categoria": "Imaging", "tipo_grafico": "imaging_card"}), "none")
        self.assertEqual(_detect_report_modality({"titolo_esame": "EGDS", "categoria": "Imaging", "tipo_grafico": "imaging_card"}), "none")
        self.assertEqual(
            _detect_report_modality(
                {
                    "titolo_esame": "TC Torace con mdc",
                    "categoria": "Imaging",
                    "referto_descrittivo": "Al momento biopsia non indicata.",
                }
            ),
            "ct",
        )

    # 9. Cross-modality mention in description allowed; wrong modality in title rejected; microscope slide allowed
    def test_score_candidate_cross_modality_and_slide(self):
        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            cxr_ref_ct = {
                "title": "Right_pleural_effusion_CXR.jpg",
                "description": "Chest X-ray showing right pleural effusion confirmed on CT.",
                "meta_blob": "right pleural effusion chest x-ray radiograph confirmed on ct",
            }
            self.assertGreater(
                prov.score_candidate(cxr_ref_ct, [["effusi", "fluid"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["xray"]), "xray"),
                0.0,
            )
            wrong_title = {
                "title": "Chest_CT_pleural_effusion.jpg",
                "description": "Chest X-ray comparison image.",
                "meta_blob": "chest ct pleural effusion x-ray",
            }
            self.assertLess(
                prov.score_candidate(wrong_title, [["effusi", "fluid"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["xray"]), "xray"),
                0.0,
            )
            micro_slide = {
                "title": "Schistocytes_blood_smear.jpg",
                "description": "High-power microscope slide showing schistocytes on peripheral smear.",
                "meta_blob": "schistocytes blood smear microscope slide",
            }
            self.assertGreater(
                prov.score_candidate(micro_slide, [["schist", "fragment"]], list(open_access_media._MODALITY_FORBIDDEN_DEFAULTS["microscopy"]), "microscopy"),
                0.0,
            )

    # 10. generate_ssm_question_from_cards passes unsanitized report/EO to media_provider while sanitizing outputs
    def test_generate_passes_unsanitized_text_to_media_provider_but_sanitizes_outputs(self):
        card = ExtractedCard(
            cid=10,
            nid=20,
            deck_name="Pneumo",
            model_name="Cloze",
            tags=["Pneumo"],
            front_text="Rx torace nel {{c1::pneumotorace}}",
            back_text="pneumotorace",
            full_text="Rx torace nel pneumotorace",
            topic_hint="Pneumotorace",
            cloze_targets=["pneumotorace"],
        )
        raw_payload = {
            "question_category": "diagnosis",
            "domanda": "Qual è la diagnosi più probabile?",
            "opzioni": [
                {"testo": "Pneumotorace spontaneo", "corretta": True, "spiegazione": "Tipica falda aerea."},
                {"testo": "Polmonite lobare", "corretta": False, "spiegazione": "Assente addensamento."},
                {"testo": "Versamento pleurico", "corretta": False, "spiegazione": "Assente opacità declive."},
                {"testo": "Embolia polmonare", "corretta": False, "spiegazione": "Quadro radiologico diverso."},
                {"testo": "Asma bronchiale", "corretta": False, "spiegazione": "Rx diversa."},
            ],
            "titolo_catalogo": "Dispnea acuta improvvisa",
            "specialita": "Pneumologia",
            "paziente": {
                "iniziali": "Sig. A. R.",
                "eta": 24,
                "sesso": "M",
                "peso_kg": 70,
                "altezza_cm": 182,
                "reparto": "Pronto Soccorso",
                "codice_triage": "Giallo",
                "motivo_ingresso": "Dispnea acuta",
                "aspetto_generale": "Vigile, lievemente dispnoico.",
                "postura_decubito": "Semiseduto",
                "stato_coscienza": "Vigile e orientato",
                "colorito_cute": "Roseo",
            },
            "parametri_vitali": {
                "pa_sistolica": 118,
                "pa_diastolica": 74,
                "fc": 102,
                "ritmo_polso": "Regolare",
                "fr": 24,
                "spo2": 93,
                "ossigenoterapia_ingresso": "aria ambiente",
                "tc": 36.7,
                "gcs": 15,
            },
            "presentazione_e_anamnesi": "Giovane uomo con dolore toracico improvviso.",
            "esame_obiettivo": "Quadro di pneumotorace destro con ipofonesi.",
            "physical_exam_media_query_en": "",
            "key_clues": ["dolore toracico improvviso"],
            "attending_tip": "Osserva la radiografia.",
            "esami_effettuati": [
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
            "sintesi_diagnostico_terapeutica": "Drenaggio se ampio.",
            "perla_clinica": "Riconoscere la linea pleurica.",
            "collegamento_flashcard": "Connesso alla card.",
            "spiegazione_fonti_integrata": "",
        }
        fake_llm = MagicMock(spec=LLMClient)
        fake_llm.has_gemini_key = True
        fake_llm.chat_json.return_value = raw_payload

        captured_rep: dict = {}
        captured_eo: dict = {}

        class _SpyMediaProvider:
            def fetch_all_for_report(self, report, secret_diagnosis="", lang="it", **kwargs):
                captured_rep["report"] = dict(report)
                captured_rep["secret"] = secret_diagnosis
                return [
                    {
                        "source_name": "Wikimedia Commons",
                        "image_url": "https://thumb.wikimedia.org/p.jpg",
                        "source_page_url": "https://commons.wikimedia.org/wiki/File:P.jpg",
                        "local_path": "",
                        "license_name": "CC BY 4.0",
                        "author": "Dr",
                        "modality": "xray",
                        "query": "pneumothorax chest radiograph",
                        "caption_neutral": "Radiografia del torace",
                        "alt_text": "Radiografia del torace",
                    }
                ]

            def fetch_for_physical_exam(self, finding_text, secret_diagnosis="", lang="it", **kwargs):
                captured_eo["finding_text"] = finding_text
                captured_eo["secret"] = secret_diagnosis
                return []

        q = generate_ssm_question_from_cards(
            llm=fake_llm,
            model="gemini::gemini-2.5-flash",
            cards=[card],
            settings={"ui_language": "it", "guideline_profile": "it_eu"},
            source_mode="cards_only",
            question_type="diagnosis",
            question_language="it",
            use_open_media=True,
            media_provider=_SpyMediaProvider(),
        )
        # Media provider received raw unsanitized text for deterministic rules
        self.assertIn("pneumotorace", captured_rep["report"]["referto_descrittivo"].lower())
        self.assertIn("pneumotorace", captured_rep["report"]["dati_grafico"]["imaging_segni_chiave"][0].lower())
        self.assertIn("pneumotorace", captured_eo["finding_text"].lower())
        self.assertIn("pneumotorace", captured_rep["secret"].lower())
        # Persisted question text remains spoiler-sanitized
        self.assertNotIn("pneumotorace", q["esami_effettuati"][0]["referto_descrittivo"].lower())
        self.assertNotIn("pneumotorace", q["vignetta_clinica"]["esame_obiettivo"].lower())


if __name__ == "__main__":
    unittest.main()
