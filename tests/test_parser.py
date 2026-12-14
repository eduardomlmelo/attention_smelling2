"""Unit and batch-resilience tests for shared.parser."""

from __future__ import annotations

import pytest

from shared import SchemaValidationError
from shared.backends.base import CallTelemetry, LLMResponse
from shared.parser import (
    ParseResult,
    build_instance_prediction,
    parse_binary_response,
    parse_llm_response,
)
from shared.schemas import validate_predictions_batch


class TestParseResultValidation:
    def test_valid_ok_and_error_results(self):
        ok_res = ParseResult(predicted_label=1, parse_status="ok", raw_response="1")
        assert ok_res.predicted_label == 1

        empty_res = ParseResult(
            predicted_label=None,
            parse_status="empty",
            raw_response="",
            reason="empty_response",
        )
        assert empty_res.predicted_label is None

    def test_rejects_invalid_invariants(self):
        with pytest.raises(SchemaValidationError):
            ParseResult(predicted_label=None, parse_status="ok", raw_response="1")

        with pytest.raises(SchemaValidationError):
            ParseResult(predicted_label=1, parse_status="parse_error", raw_response="ambiguous")

        with pytest.raises(SchemaValidationError):
            ParseResult(predicted_label=None, parse_status="parse_error", raw_response="")


class TestParseBinaryResponse:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("1", 1),
            ("0", 0),
            ("  Yes  ", 1),
            ("NO", 0),
            ("Sim.", 1),
            ("Não!", 0),
            ("nao", 0),
            ("True", 1),
            ("false", 0),
            ("Presente", 1),
            ("absent", 0),
            ("**Yes**", 1),
            ("`0`", 0),
            ('"1"', 1),
            ("```json\n{\"label\": 1}\n```", 1),
            ('{"prediction": "No"}', 0),
            ('{"has_smell": true}', 1),
            ("Answer: YES\nExplanation: method has 120 lines.", 1),
            ("Resposta: Não", 0),
            ("Label: 0", 0),
            ("Prediction: 1", 1),
        ],
    )
    def test_parses_unambiguous_valid_responses(self, raw: str, expected: int):
        res = parse_binary_response(raw)
        assert res.parse_status == "ok"
        assert res.predicted_label == expected
        assert res.raw_response == raw
        assert res.reason is None

    @pytest.mark.parametrize("raw", [None, "", "   ", "\n\t  "])
    def test_classifies_empty_responses(self, raw: str | None):
        res = parse_binary_response(raw)
        assert res.parse_status == "empty"
        assert res.predicted_label is None
        assert res.raw_response == ""

    @pytest.mark.parametrize(
        "raw",
        [
            "0 ou 1",
            "Yes, no",
            "True or False",
            "Maybe it has a smell, not sure.",
            "Answer: YES\nAnswer: NO",
            '{"label": 1, "prediction": 0}',
            "Yes\nNo",
            "public class Foo { int x = 1; }",
            "2",
            '{"other": "value"}',
        ],
    )
    def test_classifies_ambiguous_or_invalid_responses_as_parse_error(self, raw: str):
        res = parse_binary_response(raw)
        assert res.parse_status == "parse_error"
        assert res.predicted_label is None
        assert res.raw_response == raw
        assert res.reason is not None

    def test_classifies_api_error_preserving_diagnostics(self):
        res = parse_binary_response("", api_error=True, error_message="HTTP 429 rate limit")
        assert res.parse_status == "api_error"
        assert res.predicted_label is None
        assert res.raw_response == "HTTP 429 rate limit"

        fallback = parse_binary_response(None, api_error=True, error_message=None)
        assert fallback.parse_status == "api_error"
        assert fallback.raw_response == "api_error"

    def test_batch_processing_never_interrupts_on_mixed_responses(self):
        batch = [
            ("S1", 1, "YES", False, None),
            ("S2", 0, "", False, None),
            ("S3", 1, "0 or 1, uncertain", False, None),
            ("S4", 0, "", True, "TimeoutError"),
            ("S5", 0, '{"label": 0}', False, None),
        ]
        predictions = [
            build_instance_prediction(
                sample_id=sid,
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="mock-gpt",
                expected_label=exp_lbl,
                raw_response=raw,
                api_error=is_err,
                error_message=err_msg,
            )
            for sid, exp_lbl, raw, is_err, err_msg in batch
        ]
        validate_predictions_batch(predictions)
        assert [p.parse_status for p in predictions] == [
            "ok",
            "empty",
            "parse_error",
            "api_error",
            "ok",
        ]
        assert [p.predicted_label for p in predictions] == [1, None, None, None, 0]
        assert [p.is_correct for p in predictions] == [1, None, None, None, 1]


class TestLLMResponseIntegration:
    def test_parse_llm_response_and_build_instance_prediction(self):
        telemetry = CallTelemetry(
            input_tokens=120,
            output_tokens=15,
            total_tokens=135,
            tokens_estimated=False,
            cost_usd=0.0025,
            latency_seconds=0.42,
        )
        ok_resp = LLMResponse(
            text="Answer: No",
            provider="openai",
            model="gpt-4o",
            status="ok",
            telemetry=telemetry,
        )
        parsed = parse_llm_response(ok_resp)
        assert parsed.parse_status == "ok"
        assert parsed.predicted_label == 0

        pred = build_instance_prediction(
            sample_id="GC_001",
            track="crowdsmelling",
            dataset="crowdsmelling",
            experiment="EXP1",
            code_smell="God Class",
            model="gpt-4o",
            expected_label=1,
            llm_response=ok_resp,
        )
        assert pred.predicted_label == 0
        assert pred.is_correct == 0
        assert pred.input_tokens == 120
        assert pred.output_tokens == 15
        assert pred.total_tokens == 135
        assert pred.cost_usd == pytest.approx(0.0025)
        assert pred.latency_seconds == pytest.approx(0.42)

        err_resp = LLMResponse(
            text="",
            provider="gemini",
            model="gemini-2.5-flash",
            status="api_error",
            telemetry=CallTelemetry(
                input_tokens=50,
                output_tokens=0,
                total_tokens=50,
                tokens_estimated=True,
                cost_usd=0.0,
                latency_seconds=1.2,
            ),
            error_message="503 Service Unavailable",
        )
        err_pred = build_instance_prediction(
            sample_id="GC_002",
            track="crowdsmelling",
            dataset="crowdsmelling",
            experiment="EXP1",
            code_smell="God Class",
            model="gemini-2.5-flash",
            expected_label=1,
            llm_response=err_resp,
        )
        assert err_pred.parse_status == "api_error"
        assert err_pred.predicted_label is None
        assert err_pred.is_correct is None
        assert err_pred.raw_response == "503 Service Unavailable"
        assert err_pred.tokens_estimated is True
