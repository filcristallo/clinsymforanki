"""Offline Gemini responseSchema contract tests + opt-in live Google Gemini API smoke test.

To run the opt-in live smoke test manually against Google Gemini:
    CLINSYM_RUN_LIVE_GEMINI_TESTS=1 GEMINI_API_KEY="AIza..." \
        python3 -m unittest tests/test_gemini_live_smoke.py -v
Optional env var:
    CLINSYM_GEMINI_TEST_MODEL="gemini::gemini-2.5-flash-lite"
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from clinsym_for_anki.core.http_client import HttpResponse
from clinsym_for_anki.core.llm_client import LLMClient
from clinsym_for_anki.core.open_access_media import OpenAccessMediaProvider
from clinsym_for_anki.core.ssm_generator import (
    SSM_QUESTION_RESPONSE_SCHEMA,
    _build_mcq_response_schema,
    generate_ssm_question_from_cards,
)
from tests._helpers import make_sample_card, make_valid_png

_GEMINI_ALLOWED_TYPES = {"OBJECT", "ARRAY", "STRING", "NUMBER", "INTEGER", "BOOLEAN"}
_GEMINI_FORBIDDEN_KEYWORDS = {
    "$schema",
    "$defs",
    "$ref",
    "definitions",
    "additionalProperties",
    "patternProperties",
    "oneOf",
    "anyOf",
    "allOf",
    "not",
    "const",
    "default",
    "examples",
}


def _validate_gemini_response_schema(schema: dict, *, path: str = "$", depth: int = 0) -> list[str]:
    """Recursively validate a dict against Google Gemini's OpenAPI 3.0 responseSchema subset."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema node must be a dict, got {type(schema).__name__}"]
    if depth > 8:
        errors.append(f"{path}: schema nesting depth {depth} exceeds safe Gemini limit (8)")

    for bad_k in _GEMINI_FORBIDDEN_KEYWORDS:
        if bad_k in schema:
            errors.append(f"{path}: forbidden Gemini JSON Schema keyword {bad_k!r}")

    node_type = schema.get("type")
    if node_type not in _GEMINI_ALLOWED_TYPES:
        errors.append(f"{path}: invalid or missing Gemini type {node_type!r}")
        return errors

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            errors.append(f"{path}: enum must be a non-empty list")
        elif node_type == "STRING" and not all(isinstance(v, str) for v in enum_vals):
            errors.append(f"{path}: STRING enum contains non-string values: {enum_vals!r}")

    if node_type == "OBJECT":
        props = schema.get("properties")
        if not isinstance(props, dict) or not props:
            errors.append(f"{path}: OBJECT schema must define non-empty 'properties' dict")
        else:
            for k, sub in props.items():
                errors.extend(_validate_gemini_response_schema(sub, path=f"{path}.{k}", depth=depth + 1))
            req = schema.get("required")
            if req is not None:
                if not isinstance(req, list):
                    errors.append(f"{path}: 'required' must be a list")
                else:
                    for rk in req:
                        if rk not in props:
                            errors.append(f"{path}: required key {rk!r} missing from properties")
            ordering = schema.get("propertyOrdering")
            if ordering is not None:
                if not isinstance(ordering, list):
                    errors.append(f"{path}: 'propertyOrdering' must be a list")
                else:
                    for ok in ordering:
                        if ok not in props:
                            errors.append(f"{path}: propertyOrdering key {ok!r} missing from properties")

    elif node_type == "ARRAY":
        items = schema.get("items")
        if not isinstance(items, dict):
            errors.append(f"{path}: ARRAY schema must define an 'items' dict")
        else:
            errors.extend(_validate_gemini_response_schema(items, path=f"{path}[]", depth=depth + 1))

    return errors


class TestGeminiSchemaContractOffline(unittest.TestCase):
    """Offline structural validation of every Gemini responseSchema shipped in ClinSym."""

    def test_ssm_mcq_response_schemas_valid_for_all_question_types(self):
        self.assertEqual(_validate_gemini_response_schema(SSM_QUESTION_RESPONSE_SCHEMA), [])
        for qtype in ("mixed", "diagnosis", "workup", "therapy", "mechanism"):
            schema = _build_mcq_response_schema(qtype)
            errs = _validate_gemini_response_schema(schema)
            self.assertEqual(errs, [], f"Invalid Gemini responseSchema for question_type={qtype!r}: {errs}")

    def test_open_access_media_vision_reranker_schema_valid(self):
        captured_schemas: list[dict] = []
        fake_png = make_valid_png(16, 16) + b"\x00" * 1024

        with tempfile.TemporaryDirectory() as td:
            prov = OpenAccessMediaProvider(cache_dir=Path(td))
            vis_llm = MagicMock(spec=LLMClient)
            vis_llm.has_gemini_key = True
            vis_llm.resolve_fast_vision_model.return_value = "gemini::gemini-2.5-flash-lite"

            def _capture_vision(**kw):
                if isinstance(kw.get("response_schema"), dict):
                    captured_schemas.append(kw["response_schema"])
                return {"selected": [{"index": 0, "view_tag": "frontal", "matches_pathology": True, "has_spoiler_or_arrows": False}]}

            vis_llm.chat_vision_json.side_effect = _capture_vision
            cand = {"image_url": "https://upload.wikimedia.org/x.png", "title": "PA CXR", "meta_blob": "cxr"}
            with patch.object(prov._session, "get", return_value=HttpResponse(200, fake_png)):
                prov._vision_rerank_candidates(
                    vis_llm, "gemini::gemini-2.5-pro", [(60.0, cand)], "xray", "RX Torace", "pneumonia", False, ("frontal",), "en"
                )
            prov.close()

        self.assertEqual(len(captured_schemas), 1)
        errs = _validate_gemini_response_schema(captured_schemas[0])
        self.assertEqual(errs, [], f"Invalid Vision reranker Gemini responseSchema: {errs}")


_LIVE_API_KEY = (os.environ.get("GEMINI_API_KEY") or os.environ.get("CLINSYM_GEMINI_API_KEY") or "").strip()
_LIVE_ENABLED = os.environ.get("CLINSYM_RUN_LIVE_GEMINI_TESTS") == "1" and bool(_LIVE_API_KEY)


@unittest.skipUnless(
    _LIVE_ENABLED,
    "Opt-in live Gemini smoke test disabled (set CLINSYM_RUN_LIVE_GEMINI_TESTS=1 and GEMINI_API_KEY to enable)",
)
class TestGeminiLiveSmokeOptIn(unittest.TestCase):
    """Manual opt-in smoke test hitting real Google Gemini API with ClinSym's production responseSchema."""

    def test_live_gemini_accepts_mcq_response_schema_and_generates_valid_case(self):
        model = (os.environ.get("CLINSYM_GEMINI_TEST_MODEL") or "gemini::gemini-2.5-flash-lite").strip()
        client = LLMClient(gemini_api_key=_LIVE_API_KEY)
        try:
            card = make_sample_card(
                deck_name="Cardiology::STEMI",
                front_text="62-year-old man with acute crushing chest pain and ST elevation in leads V1-V4",
                back_text="Anterior ST-elevation myocardial infarction (LAD occlusion)",
                tags=["Cardiology::STEMI"],
            )
            q = generate_ssm_question_from_cards(
                llm=client,
                model=model,
                cards=[card],
                settings={
                    "gemini_api_key": _LIVE_API_KEY,
                    "selected_model": model,
                    "ui_language": "en",
                    "question_language": "en",
                    "guideline_profile": "intl_who",
                    "gemini_web_search_enabled": False,
                    "open_access_media_enabled": False,
                },
                source_mode="cards_only",
                question_type="diagnosis",
                question_language="en",
                use_open_media=False,
            )
            self.assertEqual(q["question_category"], "diagnosis")
            self.assertEqual(len(q["opzioni"]), 5)
            self.assertEqual(sum(1 for o in q["opzioni"] if o.get("corretta")), 1)
            self.assertTrue(str(q.get("domanda") or "").strip())
            self.assertTrue(str(q["vignetta_clinica"].get("presentazione_e_anamnesi") or "").strip())
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
