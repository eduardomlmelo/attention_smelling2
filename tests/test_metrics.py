"""Unit and contract tests for shared.metrics."""

from __future__ import annotations

import pytest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shared import SCHEMA_VERSION, SchemaValidationError
from shared.exporters import export_metrics_json, export_summary_table_csv
from shared.metrics import aggregate_telemetry, build_metrics_report, compute_smell_metrics
from shared.schemas import InstancePrediction


def _make_pred(
    sample_id: str,
    *,
    experiment: str = "EXP1",
    code_smell: str = "Long Method",
    expected_label: int = 1,
    predicted_label: int | None = 1,
    parse_status: str = "ok",
    raw_response: str = "YES",
    input_tokens: int | None = 100,
    output_tokens: int | None = 10,
    total_tokens: int | None = 110,
    tokens_estimated: bool = False,
    cost_usd: float | None = 0.001,
    latency_seconds: float | None = 0.25,
) -> InstancePrediction:
    is_correct = int(predicted_label == expected_label) if parse_status == "ok" else None
    return InstancePrediction(
        sample_id=sample_id,
        track="attention_smelling2",
        dataset="dacosx",
        experiment=experiment,
        code_smell=code_smell,
        model="gpt-4o",
        expected_label=expected_label,
        predicted_label=predicted_label,
        is_correct=is_correct,
        parse_status=parse_status,
        raw_response=raw_response,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        tokens_estimated=tokens_estimated,
        cost_usd=cost_usd,
        latency_seconds=latency_seconds,
    )


class TestComputeSmellMetrics:
    def test_exact_classification_metrics_and_confusion_matrix(self):
        # Valid: 3 TP, 1 FP, 2 TN, 1 FN => 7 valid + 3 errors = 10 total
        preds = [
            _make_pred("S1", expected_label=1, predicted_label=1),
            _make_pred("S2", expected_label=1, predicted_label=1),
            _make_pred("S3", expected_label=1, predicted_label=1),
            _make_pred("S4", expected_label=0, predicted_label=1),  # FP
            _make_pred("S5", expected_label=0, predicted_label=0),  # TN
            _make_pred("S6", expected_label=0, predicted_label=0),  # TN
            _make_pred("S7", expected_label=1, predicted_label=0),  # FN
            _make_pred(
                "S8",
                expected_label=1,
                predicted_label=None,
                parse_status="parse_error",
                raw_response="maybe",
            ),
            _make_pred(
                "S9",
                expected_label=0,
                predicted_label=None,
                parse_status="empty",
                raw_response="",
            ),
            _make_pred(
                "S10",
                expected_label=1,
                predicted_label=None,
                parse_status="api_error",
                raw_response="timeout",
            ),
        ]

        metrics = compute_smell_metrics(preds)
        y_true = [1, 1, 1, 0, 0, 0, 1]
        y_pred = [1, 1, 1, 1, 0, 0, 0]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (int(tp), int(fp), int(tn), int(fn))
        assert (metrics.tp, metrics.fp, metrics.tn, metrics.fn) == (3, 1, 2, 1)
        assert metrics.total_samples == 10
        assert metrics.valid_samples == 7
        assert metrics.error_samples == 3
        assert metrics.parse_status_counts == {
            "ok": 7,
            "parse_error": 1,
            "empty": 1,
            "api_error": 1,
        }
        assert metrics.accuracy == pytest.approx(accuracy_score(y_true, y_pred), abs=1e-6)
        assert metrics.precision == pytest.approx(precision_score(y_true, y_pred), abs=1e-6)
        assert metrics.recall == pytest.approx(recall_score(y_true, y_pred), abs=1e-6)
        assert metrics.f1_score == pytest.approx(f1_score(y_true, y_pred), abs=1e-6)
        assert metrics.auc_score == pytest.approx(roc_auc_score(y_true, y_pred), abs=1e-6)

    def test_handles_degenerate_single_class_zero_division_and_all_invalid(self):
        # Single true class (all 0), all predicted 0 -> precision/recall/f1 = 0.0, auc = None
        single_class = [
            _make_pred("S1", expected_label=0, predicted_label=0),
            _make_pred("S2", expected_label=0, predicted_label=0),
        ]
        m_single = compute_smell_metrics(single_class)
        assert m_single.accuracy == pytest.approx(1.0)
        assert m_single.precision == 0.0
        assert m_single.recall == 0.0
        assert m_single.f1_score == 0.0
        assert m_single.auc_score is None
        assert (m_single.tn, m_single.tp) == (2, 0)

        # Zero valid samples -> all rates None, counts 0
        all_invalid = [
            _make_pred("S3", expected_label=1, predicted_label=None, parse_status="empty", raw_response=""),
            _make_pred("S4", expected_label=0, predicted_label=None, parse_status="api_error", raw_response="err"),
        ]
        m_none = compute_smell_metrics(all_invalid)
        assert m_none.accuracy is None
        assert m_none.precision is None
        assert m_none.recall is None
        assert m_none.f1_score is None
        assert m_none.auc_score is None
        assert (m_none.tp, m_none.fp, m_none.tn, m_none.fn) == (0, 0, 0, 0)
        assert m_none.total_samples == 2
        assert m_none.valid_samples == 0
        assert m_none.error_samples == 2


class TestMetricsReportAndTelemetry:
    def test_build_metrics_report_three_level_telemetry_and_exporters(self, tmp_path):
        preds = [
            _make_pred(
                "LM_1",
                experiment="EXP1",
                code_smell="Long Method",
                expected_label=1,
                predicted_label=1,
                input_tokens=100,
                output_tokens=10,
                total_tokens=110,
                tokens_estimated=False,
                cost_usd=0.001,
                latency_seconds=0.2,
            ),
            _make_pred(
                "LM_2",
                experiment="EXP1",
                code_smell="Long Method",
                expected_label=0,
                predicted_label=0,
                input_tokens=120,
                output_tokens=20,
                total_tokens=140,
                tokens_estimated=True,
                cost_usd=0.002,
                latency_seconds=0.4,
            ),
            _make_pred(
                "GC_1",
                experiment="EXP1",
                code_smell="God Class",
                expected_label=1,
                predicted_label=0,
                input_tokens=200,
                output_tokens=15,
                total_tokens=215,
                tokens_estimated=False,
                cost_usd=0.003,
                latency_seconds=0.6,
            ),
            _make_pred(
                "GC_2",
                experiment="EXP1",
                code_smell="God Class",
                expected_label=0,
                predicted_label=0,
                input_tokens=180,
                output_tokens=15,
                total_tokens=195,
                tokens_estimated=False,
                cost_usd=0.002,
                latency_seconds=0.4,
            ),
            _make_pred(
                "LM_1",
                experiment="EXP2",
                code_smell="Long Method",
                expected_label=1,
                predicted_label=1,
                input_tokens=150,
                output_tokens=30,
                total_tokens=180,
                tokens_estimated=True,
                cost_usd=0.004,
                latency_seconds=0.5,
            ),
            _make_pred(
                "LM_2",
                experiment="EXP2",
                code_smell="Long Method",
                expected_label=0,
                predicted_label=None,
                parse_status="parse_error",
                raw_response="unclear",
                input_tokens=150,
                output_tokens=10,
                total_tokens=160,
                tokens_estimated=False,
                cost_usd=0.001,
                latency_seconds=0.3,
            ),
        ]

        report = build_metrics_report(
            preds,
            run_id="metrics_test",
            track="attention_smelling2",
            dataset="dacosx",
            backend="openai",
            model="gpt-4o",
            seed=42,
            is_mock=True,
            overall_wall_clock_seconds=3.0,
        )

        assert report.schema_version == SCHEMA_VERSION
        assert set(report.results["EXP1"].keys()) == {"Long Method", "God Class", "ALL"}
        assert set(report.results["EXP2"].keys()) == {"Long Method", "ALL"}

        assert report.results["EXP1"]["Long Method"].accuracy == pytest.approx(1.0)
        assert report.results["EXP1"]["God Class"].accuracy == pytest.approx(0.5)
        assert report.results["EXP1"]["ALL"].accuracy == pytest.approx(0.75)
        assert report.results["EXP2"]["ALL"].error_samples == 1

        # Telemetry 3-level consistency
        by_exp_smell = report.telemetry["by_experiment_smell"]
        by_exp = report.telemetry["by_experiment"]
        overall = report.telemetry["overall"]

        assert by_exp_smell["EXP1"]["Long Method"].total_tokens == 250
        assert by_exp_smell["EXP1"]["God Class"].total_tokens == 410
        assert by_exp["EXP1"].total_tokens == 660
        assert by_exp["EXP1"].estimated_calls == 1
        assert by_exp["EXP1"].cost_usd == pytest.approx(0.008)

        assert by_exp["EXP2"].total_tokens == 340
        assert overall.total_tokens == 1000
        assert overall.estimated_calls == 2
        assert overall.cost_usd == pytest.approx(0.013)
        assert overall.total_time_seconds == pytest.approx(3.0)
        assert overall.avg_latency_seconds == pytest.approx(2.4 / 6)

        # Exporter round-trip compatibility
        metrics_path = export_metrics_json(report, tmp_path / "metrics.json")
        summary_path = export_summary_table_csv(report, tmp_path / "summary_table.csv")
        assert metrics_path.is_file()
        assert summary_path.is_file()

    def test_empty_predictions_rejected_for_metrics_report(self):
        with pytest.raises(SchemaValidationError):
            build_metrics_report(
                [],
                run_id="empty",
                track="attention_smelling2",
                dataset="dacosx",
                backend="mock",
                model="mock-gpt",
                seed=42,
                is_mock=True,
            )

        empty_tel = aggregate_telemetry([])
        assert empty_tel.total_tokens == 0
        assert empty_tel.avg_latency_seconds is None
