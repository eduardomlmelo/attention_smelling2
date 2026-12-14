"""Canonical data schemas and invariants for predictions, metrics, and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from shared import (
    SCHEMA_VERSION,
    SchemaValidationError,
    VALID_BACKENDS,
    VALID_PARSE_STATUSES,
    VALID_TRACKS,
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_bool_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"Field '{field_name}' must be a non-empty string.")
    return value


def _validate_optional_non_negative_int(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not _is_strict_int(value) or value < 0:
        raise SchemaValidationError(f"Field '{field_name}' must be a non-negative integer or None.")


def _validate_optional_non_negative_float(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not _is_non_bool_number(value) or float(value) < 0.0:
        raise SchemaValidationError(f"Field '{field_name}' must be a non-negative number or None.")


def _validate_unit_metric(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not _is_non_bool_number(value) or not (0.0 <= float(value) <= 1.0):
        raise SchemaValidationError(f"Field '{field_name}' must be in [0.0, 1.0] or None.")


@dataclass
class InstancePrediction:
    """Atomic per-instance prediction record forming the basis of exports and paired tests."""

    sample_id: str
    track: str
    dataset: str
    experiment: str
    code_smell: str
    model: str
    expected_label: int
    predicted_label: int | None
    is_correct: int | None
    parse_status: str
    raw_response: str
    code: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    tokens_estimated: bool = False
    cost_usd: float | None = None
    latency_seconds: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_non_empty_str(self.sample_id, "sample_id")
        if self.track not in VALID_TRACKS:
            raise SchemaValidationError(
                f"Field 'track' must be one of {VALID_TRACKS}, got {self.track!r}."
            )
        _require_non_empty_str(self.dataset, "dataset")
        _require_non_empty_str(self.experiment, "experiment")
        _require_non_empty_str(self.code_smell, "code_smell")
        _require_non_empty_str(self.model, "model")
        if not isinstance(self.code, str):
            raise SchemaValidationError("Field 'code' must be a string.")
        if not _is_strict_int(self.expected_label) or self.expected_label not in (0, 1):
            raise SchemaValidationError("Field 'expected_label' must be binary (0 or 1).")
        if self.parse_status not in VALID_PARSE_STATUSES:
            raise SchemaValidationError(
                f"Field 'parse_status' must be one of {VALID_PARSE_STATUSES}, got {self.parse_status!r}."
            )
        if not isinstance(self.raw_response, str):
            raise SchemaValidationError("Field 'raw_response' must be a string.")
        if self.parse_status != "empty" and self.raw_response == "":
            raise SchemaValidationError(
                "Field 'raw_response' cannot be empty unless parse_status == 'empty'."
            )

        if self.parse_status == "ok":
            if not _is_strict_int(self.predicted_label) or self.predicted_label not in (0, 1):
                raise SchemaValidationError(
                    "Field 'predicted_label' must be 0 or 1 when parse_status == 'ok'."
                )
            expected_correct = int(self.predicted_label == self.expected_label)
            if not _is_strict_int(self.is_correct) or self.is_correct != expected_correct:
                raise SchemaValidationError(
                    f"Field 'is_correct' must equal {expected_correct} when predicted_label={self.predicted_label} "
                    f"and expected_label={self.expected_label}."
                )
        else:
            if self.predicted_label is not None:
                raise SchemaValidationError(
                    "Field 'predicted_label' must be None when parse_status != 'ok'."
                )
            if self.is_correct is not None:
                raise SchemaValidationError(
                    "Field 'is_correct' must be None when parse_status != 'ok'."
                )

        _validate_optional_non_negative_int(self.input_tokens, "input_tokens")
        _validate_optional_non_negative_int(self.output_tokens, "output_tokens")
        _validate_optional_non_negative_int(self.total_tokens, "total_tokens")
        if not isinstance(self.tokens_estimated, bool):
            raise SchemaValidationError("Field 'tokens_estimated' must be a boolean.")
        _validate_optional_non_negative_float(self.cost_usd, "cost_usd")
        _validate_optional_non_negative_float(self.latency_seconds, "latency_seconds")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InstancePrediction:
        return cls(
            sample_id=data["sample_id"],
            track=data["track"],
            dataset=data["dataset"],
            experiment=data["experiment"],
            code_smell=data["code_smell"],
            model=data["model"],
            code=data.get("code", "") or "",
            expected_label=data["expected_label"],
            predicted_label=data.get("predicted_label"),
            is_correct=data.get("is_correct"),
            parse_status=data["parse_status"],
            raw_response=data.get("raw_response", ""),
            input_tokens=data.get("input_tokens"),
            output_tokens=data.get("output_tokens"),
            total_tokens=data.get("total_tokens"),
            tokens_estimated=bool(data.get("tokens_estimated", False)),
            cost_usd=data.get("cost_usd"),
            latency_seconds=data.get("latency_seconds"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "track": self.track,
            "dataset": self.dataset,
            "experiment": self.experiment,
            "code_smell": self.code_smell,
            "model": self.model,
            "code": self.code,
            "expected_label": self.expected_label,
            "predicted_label": self.predicted_label,
            "is_correct": self.is_correct,
            "parse_status": self.parse_status,
            "raw_response": self.raw_response,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_usd": self.cost_usd,
            "latency_seconds": self.latency_seconds,
        }


def validate_predictions_batch(predictions: Sequence[InstancePrediction]) -> None:
    """Validate each prediction and guarantee unique sample_id per (experiment, code_smell)."""
    seen_keys: set[tuple[str, str, str]] = set()
    for pred in predictions:
        if not isinstance(pred, InstancePrediction):
            raise SchemaValidationError("All items must be InstancePrediction instances.")
        pred.validate()
        key = (pred.experiment, pred.code_smell, pred.sample_id)
        if key in seen_keys:
            raise SchemaValidationError(
                f"Duplicate sample_id '{pred.sample_id}' for experiment='{pred.experiment}' "
                f"and code_smell='{pred.code_smell}'."
            )
        seen_keys.add(key)


@dataclass
class SmellExperimentMetrics:
    """Classification quality metrics and sample validity counts for a smell or ALL aggregate."""

    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    auc_score: float | None
    tp: int
    fp: int
    tn: int
    fn: int
    total_samples: int
    valid_samples: int
    error_samples: int
    parse_status_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_unit_metric(self.accuracy, "accuracy")
        _validate_unit_metric(self.precision, "precision")
        _validate_unit_metric(self.recall, "recall")
        _validate_unit_metric(self.f1_score, "f1_score")
        _validate_unit_metric(self.auc_score, "auc_score")

        for count_field in ("tp", "fp", "tn", "fn", "total_samples", "valid_samples", "error_samples"):
            val = getattr(self, count_field)
            if not _is_strict_int(val) or val < 0:
                raise SchemaValidationError(f"Field '{count_field}' must be a non-negative integer.")

        if self.valid_samples + self.error_samples != self.total_samples:
            raise SchemaValidationError(
                "Inconsistent sample counts: valid_samples + error_samples must equal total_samples."
            )

        if self.parse_status_counts is not None:
            if not isinstance(self.parse_status_counts, dict):
                raise SchemaValidationError("Field 'parse_status_counts' must be a mapping or None.")
            for status_key, count in self.parse_status_counts.items():
                if status_key not in VALID_PARSE_STATUSES:
                    raise SchemaValidationError(
                        f"Invalid key {status_key!r} in 'parse_status_counts'; expected {VALID_PARSE_STATUSES}."
                    )
                if not _is_strict_int(count) or count < 0:
                    raise SchemaValidationError(
                        f"Count for '{status_key}' in 'parse_status_counts' must be a non-negative integer."
                    )
            if sum(self.parse_status_counts.values()) != self.total_samples:
                raise SchemaValidationError(
                    "Inconsistent 'parse_status_counts': sum of counts must equal total_samples."
                )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SmellExperimentMetrics:
        raw_counts = data.get("parse_status_counts")
        parsed_counts = dict(raw_counts) if raw_counts is not None else None
        return cls(
            accuracy=data.get("accuracy"),
            precision=data.get("precision"),
            recall=data.get("recall"),
            f1_score=data.get("f1_score"),
            auc_score=data.get("auc_score"),
            tp=data["tp"],
            fp=data["fp"],
            tn=data["tn"],
            fn=data["fn"],
            total_samples=data["total_samples"],
            valid_samples=data["valid_samples"],
            error_samples=data["error_samples"],
            parse_status_counts=parsed_counts,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "auc_score": self.auc_score,
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "error_samples": self.error_samples,
        }
        if self.parse_status_counts is not None:
            payload["parse_status_counts"] = dict(self.parse_status_counts)
        return payload


@dataclass
class TelemetrySummary:
    """Aggregated token, cost, and latency telemetry block."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_calls: int
    cost_usd: float
    total_time_seconds: float
    avg_latency_seconds: float | None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for int_field in ("input_tokens", "output_tokens", "total_tokens", "estimated_calls"):
            val = getattr(self, int_field)
            if not _is_strict_int(val) or val < 0:
                raise SchemaValidationError(f"Field '{int_field}' must be a non-negative integer.")
        for float_field in ("cost_usd", "total_time_seconds"):
            val = getattr(self, float_field)
            if not _is_non_bool_number(val) or float(val) < 0.0:
                raise SchemaValidationError(f"Field '{float_field}' must be a non-negative number.")
        _validate_optional_non_negative_float(self.avg_latency_seconds, "avg_latency_seconds")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TelemetrySummary:
        return cls(
            input_tokens=data["input_tokens"],
            output_tokens=data["output_tokens"],
            total_tokens=data["total_tokens"],
            estimated_calls=data["estimated_calls"],
            cost_usd=float(data["cost_usd"]),
            total_time_seconds=float(data["total_time_seconds"]),
            avg_latency_seconds=(
                float(data["avg_latency_seconds"])
                if data.get("avg_latency_seconds") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_calls": self.estimated_calls,
            "cost_usd": self.cost_usd,
            "total_time_seconds": self.total_time_seconds,
            "avg_latency_seconds": self.avg_latency_seconds,
        }


@dataclass
class MetricsReport:
    """Canonical metrics.json payload unifying predictive quality and operational telemetry."""

    schema_version: str
    run_id: str
    track: str
    dataset: str
    backend: str
    model: str
    seed: int
    is_mock: bool
    created_at: str
    results: dict[str, dict[str, SmellExperimentMetrics]]
    telemetry: dict[str, Any]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_non_empty_str(self.schema_version, "schema_version")
        _require_non_empty_str(self.run_id, "run_id")
        if self.track not in VALID_TRACKS:
            raise SchemaValidationError(
                f"Field 'track' must be one of {VALID_TRACKS}, got {self.track!r}."
            )
        _require_non_empty_str(self.dataset, "dataset")
        if self.backend not in VALID_BACKENDS:
            raise SchemaValidationError(
                f"Field 'backend' must be one of {VALID_BACKENDS}, got {self.backend!r}."
            )
        _require_non_empty_str(self.model, "model")
        if not _is_strict_int(self.seed) or self.seed < 0:
            raise SchemaValidationError("Field 'seed' must be a non-negative integer.")
        if not isinstance(self.is_mock, bool):
            raise SchemaValidationError("Field 'is_mock' must be a boolean.")
        _require_non_empty_str(self.created_at, "created_at")

        if not isinstance(self.results, dict) or not self.results:
            raise SchemaValidationError("Field 'results' must be a non-empty mapping.")
        for exp, smells_map in self.results.items():
            _require_non_empty_str(exp, "results.<experiment>")
            if not isinstance(smells_map, dict) or not smells_map:
                raise SchemaValidationError(
                    f"Field 'results[{exp!r}]' must be a non-empty mapping."
                )
            for smell, metrics in smells_map.items():
                _require_non_empty_str(smell, f"results[{exp!r}].<smell>")
                if not isinstance(metrics, SmellExperimentMetrics):
                    raise SchemaValidationError(
                        f"Metric entry for ({exp}, {smell}) must be SmellExperimentMetrics."
                    )
                metrics.validate()

        if not isinstance(self.telemetry, dict):
            raise SchemaValidationError("Field 'telemetry' must be a mapping.")
        for req_key in ("overall", "by_experiment", "by_experiment_smell"):
            if req_key not in self.telemetry:
                raise SchemaValidationError(f"Missing required telemetry key '{req_key}'.")

        overall = self.telemetry["overall"]
        if not isinstance(overall, TelemetrySummary):
            raise SchemaValidationError("Field 'telemetry.overall' must be a TelemetrySummary.")
        overall.validate()

        by_exp = self.telemetry["by_experiment"]
        if not isinstance(by_exp, dict):
            raise SchemaValidationError("Field 'telemetry.by_experiment' must be a mapping.")
        for exp, summary in by_exp.items():
            if not isinstance(summary, TelemetrySummary):
                raise SchemaValidationError(
                    f"Field 'telemetry.by_experiment[{exp!r}]' must be a TelemetrySummary."
                )
            summary.validate()

        by_exp_smell = self.telemetry["by_experiment_smell"]
        if not isinstance(by_exp_smell, dict):
            raise SchemaValidationError("Field 'telemetry.by_experiment_smell' must be a mapping.")
        for exp, smell_dict in by_exp_smell.items():
            if not isinstance(smell_dict, dict):
                raise SchemaValidationError(
                    f"Field 'telemetry.by_experiment_smell[{exp!r}]' must be a mapping."
                )
            for smell, summary in smell_dict.items():
                if not isinstance(summary, TelemetrySummary):
                    raise SchemaValidationError(
                        f"Field 'telemetry.by_experiment_smell[{exp!r}][{smell!r}]' must be a TelemetrySummary."
                    )
                summary.validate()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MetricsReport:
        parsed_results: dict[str, dict[str, SmellExperimentMetrics]] = {}
        for exp, smells_map in data["results"].items():
            parsed_results[exp] = {
                smell: (
                    m if isinstance(m, SmellExperimentMetrics) else SmellExperimentMetrics.from_dict(m)
                )
                for smell, m in smells_map.items()
            }

        tel = data["telemetry"]
        overall = (
            tel["overall"]
            if isinstance(tel["overall"], TelemetrySummary)
            else TelemetrySummary.from_dict(tel["overall"])
        )
        by_exp = {
            exp: (v if isinstance(v, TelemetrySummary) else TelemetrySummary.from_dict(v))
            for exp, v in tel["by_experiment"].items()
        }
        by_exp_smell = {
            exp: {
                smell: (v if isinstance(v, TelemetrySummary) else TelemetrySummary.from_dict(v))
                for smell, v in smell_map.items()
            }
            for exp, smell_map in tel["by_experiment_smell"].items()
        }

        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            run_id=data["run_id"],
            track=data["track"],
            dataset=data["dataset"],
            backend=data["backend"],
            model=data["model"],
            seed=data["seed"],
            is_mock=bool(data["is_mock"]),
            created_at=data["created_at"],
            results=parsed_results,
            telemetry={
                "overall": overall,
                "by_experiment": by_exp,
                "by_experiment_smell": by_exp_smell,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "track": self.track,
            "dataset": self.dataset,
            "backend": self.backend,
            "model": self.model,
            "seed": self.seed,
            "is_mock": self.is_mock,
            "created_at": self.created_at,
            "results": {
                exp: {smell: m.to_dict() for smell, m in smells_map.items()}
                for exp, smells_map in self.results.items()
            },
            "telemetry": {
                "overall": self.telemetry["overall"].to_dict(),
                "by_experiment": {
                    exp: summary.to_dict()
                    for exp, summary in self.telemetry["by_experiment"].items()
                },
                "by_experiment_smell": {
                    exp: {smell: summary.to_dict() for smell, summary in smell_map.items()}
                    for exp, smell_map in self.telemetry["by_experiment_smell"].items()
                },
            },
        }
