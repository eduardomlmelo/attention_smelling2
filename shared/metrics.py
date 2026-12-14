"""Unified classification metrics calculation and three-level telemetry consolidation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shared import SCHEMA_VERSION, SchemaValidationError, VALID_PARSE_STATUSES
from shared.schemas import (
    InstancePrediction,
    MetricsReport,
    SmellExperimentMetrics,
    TelemetrySummary,
    validate_predictions_batch,
)


def compute_smell_metrics(predictions: Sequence[InstancePrediction]) -> SmellExperimentMetrics:
    """
    Compute canonical binary classification metrics for a prediction slice.

    Handles zero-division (returns 0.0 for precision/recall/f1 when valid_samples > 0),
    single-class ground truth for ROC-AUC (returns None), and empty valid slices
    (returns None for all rates and 0 for confusion matrix counts).
    """
    status_counts: dict[str, int] = {status: 0 for status in VALID_PARSE_STATUSES}
    y_true: list[int] = []
    y_pred: list[int] = []

    for pred in predictions:
        status_counts[pred.parse_status] = status_counts.get(pred.parse_status, 0) + 1
        if pred.parse_status == "ok":
            y_true.append(int(pred.expected_label))
            y_pred.append(int(pred.predicted_label))  # type: ignore[arg-type]

    total_samples = len(predictions)
    valid_samples = len(y_true)
    error_samples = total_samples - valid_samples

    if valid_samples == 0:
        return SmellExperimentMetrics(
            accuracy=None,
            precision=None,
            recall=None,
            f1_score=None,
            auc_score=None,
            tp=0,
            fp=0,
            tn=0,
            fn=0,
            total_samples=total_samples,
            valid_samples=0,
            error_samples=error_samples,
            parse_status_counts=status_counts,
        )

    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    accuracy = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0.0))
    recall = float(recall_score(y_true, y_pred, zero_division=0.0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0.0))
    auc = float(roc_auc_score(y_true, y_pred)) if len(set(y_true)) == 2 else None

    return SmellExperimentMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        auc_score=auc,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        total_samples=total_samples,
        valid_samples=valid_samples,
        error_samples=error_samples,
        parse_status_counts=status_counts,
    )


def aggregate_telemetry(
    predictions: Sequence[InstancePrediction],
    *,
    wall_clock_seconds: float | None = None,
) -> TelemetrySummary:
    """Aggregate token, cost, and latency telemetry from per-instance predictions."""
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    estimated_calls = 0
    cost_usd = 0.0
    latencies: list[float] = []

    for pred in predictions:
        in_tok = pred.input_tokens or 0
        out_tok = pred.output_tokens or 0
        tot_tok = pred.total_tokens if pred.total_tokens is not None else (in_tok + out_tok)

        input_tokens += in_tok
        output_tokens += out_tok
        total_tokens += tot_tok
        if pred.tokens_estimated:
            estimated_calls += 1
        if pred.cost_usd is not None:
            cost_usd += float(pred.cost_usd)
        if pred.latency_seconds is not None:
            latencies.append(float(pred.latency_seconds))

    total_time = (
        round(max(0.0, float(wall_clock_seconds)), 9)
        if wall_clock_seconds is not None
        else round(sum(latencies), 9)
    )
    avg_latency = round(sum(latencies) / len(latencies), 9) if latencies else None

    return TelemetrySummary(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_calls=estimated_calls,
        cost_usd=round(cost_usd, 12),
        total_time_seconds=total_time,
        avg_latency_seconds=avg_latency,
    )


def build_metrics_report(
    predictions: Sequence[InstancePrediction],
    *,
    run_id: str,
    track: str,
    dataset: str,
    backend: str,
    model: str,
    seed: int,
    is_mock: bool,
    created_at: str | None = None,
    overall_wall_clock_seconds: float | None = None,
    experiment_wall_clock_seconds: Mapping[str, float] | None = None,
) -> MetricsReport:
    """
    Validate predictions and consolidate MetricsReport with per-(experiment, code_smell),
    ALL aggregate, and three-level telemetry (by_experiment_smell, by_experiment, overall).
    """
    if not predictions:
        raise SchemaValidationError("Cannot build MetricsReport from an empty prediction list.")
    validate_predictions_batch(predictions)

    grouped: dict[str, dict[str, list[InstancePrediction]]] = {}
    by_experiment_preds: dict[str, list[InstancePrediction]] = {}

    for pred in predictions:
        exp_map = grouped.setdefault(pred.experiment, {})
        exp_map.setdefault(pred.code_smell, []).append(pred)
        by_experiment_preds.setdefault(pred.experiment, []).append(pred)

    results: dict[str, dict[str, SmellExperimentMetrics]] = {}
    by_exp_smell_tel: dict[str, dict[str, TelemetrySummary]] = {}
    by_exp_tel: dict[str, TelemetrySummary] = {}

    exp_wall_map = experiment_wall_clock_seconds or {}

    for exp, smell_map in grouped.items():
        results[exp] = {}
        by_exp_smell_tel[exp] = {}
        for smell, smell_preds in smell_map.items():
            results[exp][smell] = compute_smell_metrics(smell_preds)
            by_exp_smell_tel[exp][smell] = aggregate_telemetry(smell_preds)
        results[exp]["ALL"] = compute_smell_metrics(by_experiment_preds[exp])
        by_exp_tel[exp] = aggregate_telemetry(
            by_experiment_preds[exp],
            wall_clock_seconds=exp_wall_map.get(exp),
        )

    overall_tel = aggregate_telemetry(
        predictions,
        wall_clock_seconds=overall_wall_clock_seconds,
    )

    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    return MetricsReport(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        track=track,
        dataset=dataset,
        backend=backend,
        model=model,
        seed=seed,
        is_mock=is_mock,
        created_at=timestamp,
        results=results,
        telemetry={
            "overall": overall_tel,
            "by_experiment": by_exp_tel,
            "by_experiment_smell": by_exp_smell_tel,
        },
    )
