"""Unit and contract tests for canonical schemas and invariants."""

from __future__ import annotations

import pytest

from shared import SchemaValidationError
from shared.schemas import (
    InstancePrediction,
    MetricsReport,
    SmellExperimentMetrics,
    TelemetrySummary,
    validate_predictions_batch,
)
from tests.conftest import build_sample_metrics_report_dict


class TestInstancePredictionSchema:
    def test_accepts_valid_ok_prediction(self):
        pred = InstancePrediction(
            sample_id="LM_001",
            track="attention_smelling2",
            dataset="dacosx",
            experiment="EXP1",
            code_smell="Long Method",
            model="gpt-4o",
            code="void foo() {}",
            expected_label=1,
            predicted_label=1,
            is_correct=1,
            parse_status="ok",
            raw_response="YES",
            input_tokens=100,
            output_tokens=10,
            total_tokens=110,
            tokens_estimated=False,
            cost_usd=0.001,
            latency_seconds=0.5,
        )
        assert pred.is_correct == 1
        assert pred.parse_status == "ok"

    @pytest.mark.parametrize("status", ["parse_error", "empty", "api_error"])
    def test_accepts_non_ok_statuses_with_none_pred_and_correct(self, status):
        raw = "" if status == "empty" else "some error or unparsed output"
        pred = InstancePrediction(
            sample_id="LM_002",
            track="crowdsmelling",
            dataset="crowdsmelling",
            experiment="EXP2",
            code_smell="God Class",
            model="gemini-3.1-pro-preview",
            expected_label=0,
            predicted_label=None,
            is_correct=None,
            parse_status=status,
            raw_response=raw,
        )
        assert pred.predicted_label is None
        assert pred.is_correct is None

    def test_rejects_ok_prediction_with_missing_predicted_label(self):
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=1,
                predicted_label=None,
                is_correct=None,
                parse_status="ok",
                raw_response="YES",
            )

    def test_rejects_mismatched_is_correct_for_ok_prediction(self):
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=1,
                predicted_label=0,
                is_correct=1,  # wrong! should be 0
                parse_status="ok",
                raw_response="NO",
            )

    def test_rejects_non_ok_with_non_null_predicted_label(self):
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=1,
                predicted_label=1,
                is_correct=1,
                parse_status="parse_error",
                raw_response="invalid",
            )

    def test_rejects_non_empty_raw_required_for_ok_or_error(self):
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=1,
                predicted_label=1,
                is_correct=1,
                parse_status="ok",
                raw_response="",
            )

    def test_rejects_invalid_binary_expected_label_or_negative_telemetry(self):
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=2,
                predicted_label=None,
                is_correct=None,
                parse_status="empty",
                raw_response="",
            )
        with pytest.raises(SchemaValidationError):
            InstancePrediction(
                sample_id="LM_001",
                track="attention_smelling2",
                dataset="dacosx",
                experiment="EXP1",
                code_smell="Long Method",
                model="gpt-4o",
                expected_label=1,
                predicted_label=1,
                is_correct=1,
                parse_status="ok",
                raw_response="YES",
                input_tokens=-5,
            )

    def test_validate_predictions_batch_rejects_duplicate_sample_id_within_exp_smell(
        self,
        sample_att2_prediction_dicts,
    ):
        preds = [InstancePrediction.from_dict(item) for item in sample_att2_prediction_dicts]
        validate_predictions_batch(preds)

        # Duplicate sample_id on same (experiment, code_smell) must fail
        preds.append(preds[0])
        with pytest.raises(SchemaValidationError) as exc_info:
            validate_predictions_batch(preds)
        assert "sample_id" in str(exc_info.value)


class TestMetricsAndTelemetrySchemas:
    def test_valid_metrics_report_round_trip(self):
        report_dict = build_sample_metrics_report_dict(
            track="attention_smelling2",
            dataset="dacosx",
            run_id="smoke_test",
            backend="mock",
            model="mock-gpt-4o",
            smells=["Long Method", "Long Parameter List", "Multifaceted Abstraction"],
        )
        report = MetricsReport.from_dict(report_dict)
        assert report.track == "attention_smelling2"
        assert report.results["EXP1"]["Long Method"].accuracy == 1.0
        assert report.telemetry["overall"].total_tokens > 0
        assert report.to_dict()["run_id"] == "smoke_test"

    def test_rejects_inconsistent_sample_counts_or_out_of_range_metrics(self):
        with pytest.raises(SchemaValidationError):
            SmellExperimentMetrics(
                accuracy=1.2,
                precision=1.0,
                recall=1.0,
                f1_score=1.0,
                auc_score=1.0,
                tp=1,
                fp=0,
                tn=1,
                fn=0,
                total_samples=2,
                valid_samples=2,
                error_samples=0,
            )

        with pytest.raises(SchemaValidationError):
            SmellExperimentMetrics(
                accuracy=0.5,
                precision=1.0,
                recall=0.5,
                f1_score=0.66,
                auc_score=None,
                tp=1,
                fp=0,
                tn=0,
                fn=0,
                total_samples=2,
                valid_samples=1,
                error_samples=0,  # 1 + 0 != 2
            )

        with pytest.raises(SchemaValidationError):
            TelemetrySummary(
                input_tokens=10,
                output_tokens=5,
                total_tokens=10,  # less than input + output? Wait: allowed or checked? Negative definitely rejected
                estimated_calls=-1,
                cost_usd=0.0,
                total_time_seconds=1.0,
                avg_latency_seconds=0.5,
            )

    def test_smell_experiment_metrics_parse_status_counts_round_trip_and_validation(self):
        metrics = SmellExperimentMetrics(
            accuracy=0.5,
            precision=1.0,
            recall=0.5,
            f1_score=2 / 3,
            auc_score=0.75,
            tp=1,
            fp=0,
            tn=0,
            fn=1,
            total_samples=4,
            valid_samples=2,
            error_samples=2,
            parse_status_counts={"ok": 2, "parse_error": 1, "empty": 1, "api_error": 0},
        )
        serialized = metrics.to_dict()
        assert serialized["parse_status_counts"] == {
            "ok": 2,
            "parse_error": 1,
            "empty": 1,
            "api_error": 0,
        }
        restored = SmellExperimentMetrics.from_dict(serialized)
        assert restored.parse_status_counts == serialized["parse_status_counts"]

        # Backward compatibility: absent parse_status_counts defaults to None
        legacy = {k: v for k, v in serialized.items() if k != "parse_status_counts"}
        assert SmellExperimentMetrics.from_dict(legacy).parse_status_counts is None

        with pytest.raises(SchemaValidationError):
            SmellExperimentMetrics(
                accuracy=0.5,
                precision=1.0,
                recall=0.5,
                f1_score=2 / 3,
                auc_score=0.75,
                tp=1,
                fp=0,
                tn=0,
                fn=1,
                total_samples=4,
                valid_samples=2,
                error_samples=2,
                parse_status_counts={"ok": 1, "parse_error": 1, "empty": 0, "api_error": 0},
            )
