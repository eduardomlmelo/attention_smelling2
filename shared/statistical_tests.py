"""Paired alignment by sample_id, Cochran's Q, and McNemar statistical tests."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

from shared import (
    SCHEMA_VERSION,
    SchemaValidationError,
    StatisticalAnalysisError,
    VALID_COMPARISON_AXES,
    VALID_CORRECTION_METHODS,
    VALID_ERROR_POLICIES,
    VALID_MCNEMAR_MODES,
    VALID_POSTHOC_POLICIES,
    VALID_TEST_STATUSES,
)
from shared.exporters import PREDICTIONS_COLUMNS
from shared.schemas import InstancePrediction


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    return int(raw)


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def _parse_bool(raw: str | None) -> bool:
    if isinstance(raw, bool):
        return raw
    val = (raw or "").strip().lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no", ""):
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise StatisticalAnalysisError(f"Significance level 'alpha' must be a float in (0, 1), got {alpha!r}.")
    val = float(alpha)
    if not (0.0 < val < 1.0) or math.isnan(val):
        raise StatisticalAnalysisError(f"Significance level 'alpha' must be in (0, 1), got {alpha!r}.")
    return val


def _validate_choice(value: str, allowed: tuple[str, ...], name: str) -> str:
    if value not in allowed:
        raise StatisticalAnalysisError(f"Invalid '{name}': {value!r}. Expected one of {allowed}.")
    return value


@dataclass
class AlignmentSummary:
    """Audit summary for paired sample_id alignment across compared groups."""

    group_names: list[str]
    samples_per_group: dict[str, int]
    raw_intersection_count: int
    dropped_unmatched_count: int
    error_policy: str
    excluded_invalid_count: int
    penalized_invalid_count: int
    aligned_sample_count: int

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if len(self.group_names) < 2:
            raise StatisticalAnalysisError("Alignment requires at least 2 groups.")
        _validate_choice(self.error_policy, VALID_ERROR_POLICIES, "error_policy")
        for count_name in (
            "raw_intersection_count",
            "dropped_unmatched_count",
            "excluded_invalid_count",
            "penalized_invalid_count",
            "aligned_sample_count",
        ):
            val = getattr(self, count_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise StatisticalAnalysisError(f"Field '{count_name}' must be a non-negative integer.")
        if set(self.samples_per_group.keys()) != set(self.group_names):
            raise StatisticalAnalysisError("Field 'samples_per_group' keys must match 'group_names'.")
        if self.error_policy == "exclude_invalid":
            if self.excluded_invalid_count + self.aligned_sample_count != self.raw_intersection_count:
                raise StatisticalAnalysisError(
                    "In 'exclude_invalid' mode, excluded_invalid_count + aligned_sample_count "
                    "must equal raw_intersection_count."
                )
        elif self.aligned_sample_count != self.raw_intersection_count:
            raise StatisticalAnalysisError(
                "In 'treat_as_incorrect' mode, aligned_sample_count must equal raw_intersection_count."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_names": list(self.group_names),
            "samples_per_group": dict(self.samples_per_group),
            "raw_intersection_count": self.raw_intersection_count,
            "dropped_unmatched_count": self.dropped_unmatched_count,
            "error_policy": self.error_policy,
            "excluded_invalid_count": self.excluded_invalid_count,
            "penalized_invalid_count": self.penalized_invalid_count,
            "aligned_sample_count": self.aligned_sample_count,
        }


@dataclass
class AlignedPairedDataset:
    """In-memory n x k binary correctness matrix aligned strictly by sample_id."""

    sample_ids: list[str]
    group_names: list[str]
    correctness_matrix: list[list[int]]
    summary: AlignmentSummary

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        self.summary.validate()
        n = len(self.sample_ids)
        k = len(self.group_names)
        if k < 2:
            raise StatisticalAnalysisError("AlignedPairedDataset requires at least 2 groups.")
        if len(set(self.sample_ids)) != n:
            raise StatisticalAnalysisError("AlignedPairedDataset 'sample_ids' must be unique.")
        if n != self.summary.aligned_sample_count:
            raise StatisticalAnalysisError(
                "len(sample_ids) must equal summary.aligned_sample_count."
            )
        if len(self.correctness_matrix) != n:
            raise StatisticalAnalysisError("correctness_matrix row count must equal len(sample_ids).")
        for row in self.correctness_matrix:
            if len(row) != k:
                raise StatisticalAnalysisError(
                    "Each correctness_matrix row must have length equal to len(group_names)."
                )
            for cell in row:
                if isinstance(cell, bool) or cell not in (0, 1):
                    raise StatisticalAnalysisError(
                        f"correctness_matrix entries must be binary (0 or 1), got {cell!r}."
                    )


@dataclass
class CochranQResult:
    """Structured result for Cochran's Q test across >= 3 paired groups."""

    comparison_axis: str
    code_smell: str
    fixed_model: str | None
    fixed_experiment: str | None
    groups: list[str]
    n_samples: int
    statistic: float | None
    df: int | None
    p_value: float | None
    alpha: float
    is_significant: bool
    status: str
    note: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_choice(self.comparison_axis, VALID_COMPARISON_AXES, "comparison_axis")
        if not self.code_smell or not isinstance(self.code_smell, str):
            raise StatisticalAnalysisError("Field 'code_smell' must be a non-empty string.")
        _validate_choice(self.status, VALID_TEST_STATUSES, "status")
        _validate_alpha(self.alpha)
        if not isinstance(self.is_significant, bool):
            raise StatisticalAnalysisError("Field 'is_significant' must be a boolean.")
        if self.n_samples < 0:
            raise StatisticalAnalysisError("Field 'n_samples' must be >= 0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_axis": self.comparison_axis,
            "code_smell": self.code_smell,
            "fixed_model": self.fixed_model,
            "fixed_experiment": self.fixed_experiment,
            "groups": list(self.groups),
            "n_samples": self.n_samples,
            "statistic": self.statistic,
            "df": self.df,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "is_significant": self.is_significant,
            "status": self.status,
            "note": self.note,
        }


@dataclass
class McNemarResult:
    """Structured result for a 2x2 paired McNemar comparison."""

    comparison_axis: str
    code_smell: str
    fixed_model: str | None
    fixed_experiment: str | None
    group_a: str
    group_b: str
    n_samples: int
    a: int
    b: int
    c: int
    d: int
    method: str
    statistic: float | None
    p_value_raw: float | None
    p_value_adjusted: float | None
    correction_method: str
    alpha: float
    is_significant: bool
    status: str
    note: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_choice(self.comparison_axis, VALID_COMPARISON_AXES, "comparison_axis")
        if not self.code_smell or not isinstance(self.code_smell, str):
            raise StatisticalAnalysisError("Field 'code_smell' must be a non-empty string.")
        _validate_choice(self.correction_method, VALID_CORRECTION_METHODS, "correction_method")
        _validate_choice(self.status, VALID_TEST_STATUSES, "status")
        _validate_alpha(self.alpha)
        if self.method not in ("exact", "asymptotic_corrected"):
            raise StatisticalAnalysisError(
                f"Field 'method' must be 'exact' or 'asymptotic_corrected', got {self.method!r}."
            )
        if self.a + self.b + self.c + self.d != self.n_samples:
            raise StatisticalAnalysisError("Contingency table cells (a + b + c + d) must equal n_samples.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_axis": self.comparison_axis,
            "code_smell": self.code_smell,
            "fixed_model": self.fixed_model,
            "fixed_experiment": self.fixed_experiment,
            "group_a": self.group_a,
            "group_b": self.group_b,
            "n_samples": self.n_samples,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "d": self.d,
            "method": self.method,
            "statistic": self.statistic,
            "p_value_raw": self.p_value_raw,
            "p_value_adjusted": self.p_value_adjusted,
            "correction_method": self.correction_method,
            "alpha": self.alpha,
            "is_significant": self.is_significant,
            "status": self.status,
            "note": self.note,
        }


@dataclass
class ScopeStatisticalResult:
    """Complete alignment + Cochran Q + pairwise McNemar results for one comparison slice."""

    scope_id: str
    comparison_axis: str
    code_smell: str
    fixed_model: str | None
    fixed_experiment: str | None
    alignment: AlignmentSummary
    cochran_q: CochranQResult
    mcnemar_pairwise: list[McNemarResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "comparison_axis": self.comparison_axis,
            "code_smell": self.code_smell,
            "fixed_model": self.fixed_model,
            "fixed_experiment": self.fixed_experiment,
            "alignment": self.alignment.to_dict(),
            "cochran_q": self.cochran_q.to_dict(),
            "mcnemar_pairwise": [item.to_dict() for item in self.mcnemar_pairwise],
        }


@dataclass
class StatisticalTestsReport:
    """Root structured report exported to statistical_tests.json and statistical_tests.csv."""

    schema_version: str
    created_at: str
    alpha: float
    error_policy: str
    correction_method: str
    mcnemar_mode: str
    posthoc_policy: str
    comparison_axes: list[str]
    scopes: list[ScopeStatisticalResult]
    tracks_included: list[str] = field(default_factory=list)
    datasets_included: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _validate_alpha(self.alpha)
        _validate_choice(self.error_policy, VALID_ERROR_POLICIES, "error_policy")
        _validate_choice(self.correction_method, VALID_CORRECTION_METHODS, "correction_method")
        _validate_choice(self.mcnemar_mode, VALID_MCNEMAR_MODES, "mcnemar_mode")
        _validate_choice(self.posthoc_policy, VALID_POSTHOC_POLICIES, "posthoc_policy")
        if not self.comparison_axes:
            raise StatisticalAnalysisError("Field 'comparison_axes' cannot be empty.")
        for axis in self.comparison_axes:
            _validate_choice(axis, VALID_COMPARISON_AXES, "comparison_axes")
        for scope in self.scopes:
            scope.alignment.validate()
            scope.cochran_q.validate()
            for mc in scope.mcnemar_pairwise:
                mc.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "alpha": self.alpha,
            "error_policy": self.error_policy,
            "correction_method": self.correction_method,
            "mcnemar_mode": self.mcnemar_mode,
            "posthoc_policy": self.posthoc_policy,
            "comparison_axes": list(self.comparison_axes),
            "tracks_included": list(self.tracks_included),
            "datasets_included": list(self.datasets_included),
            "scopes": [scope.to_dict() for scope in self.scopes],
        }


def load_predictions_csv(path: Path | str) -> list[InstancePrediction]:
    """Load canonical predictions.csv rows into validated InstancePrediction objects."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise StatisticalAnalysisError(f"Predictions file not found: {csv_path}")

    predictions: list[InstancePrediction] = []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != PREDICTIONS_COLUMNS:
                raise StatisticalAnalysisError(
                    f"Invalid predictions.csv columns in '{csv_path}': "
                    f"expected {PREDICTIONS_COLUMNS}, got {reader.fieldnames}."
                )
            for row in reader:
                predictions.append(
                    InstancePrediction(
                        sample_id=row["sample_id"],
                        track=row["track"],
                        dataset=row["dataset"],
                        experiment=row["experiment"],
                        code_smell=row["code_smell"],
                        model=row["model"],
                        expected_label=int(row["expected_label"]),
                        predicted_label=_parse_optional_int(row["predicted_label"]),
                        is_correct=_parse_optional_int(row["is_correct"]),
                        parse_status=row["parse_status"],
                        raw_response=row["raw_response"],
                        input_tokens=_parse_optional_int(row["input_tokens"]),
                        output_tokens=_parse_optional_int(row["output_tokens"]),
                        total_tokens=_parse_optional_int(row["total_tokens"]),
                        tokens_estimated=_parse_bool(row["tokens_estimated"]),
                        cost_usd=_parse_optional_float(row["cost_usd"]),
                        latency_seconds=_parse_optional_float(row["latency_seconds"]),
                    )
                )
    except StatisticalAnalysisError:
        raise
    except (ValueError, KeyError, SchemaValidationError) as exc:
        raise StatisticalAnalysisError(f"Failed to parse '{csv_path}': {exc}") from exc

    return predictions


def align_paired_predictions(
    groups: Mapping[str, Sequence[InstancePrediction]],
    *,
    error_policy: str = "exclude_invalid",
    strict_exact_match: bool = False,
) -> AlignedPairedDataset:
    """
    Strictly align 2+ prediction groups by sample_id and apply explicit error policy.

    Raises StatisticalAnalysisError on <2 groups, invalid error_policy, duplicate sample_id
    within any group, or unmatched sample_ids when strict_exact_match=True.
    """
    _validate_choice(error_policy, VALID_ERROR_POLICIES, "error_policy")
    if len(groups) < 2:
        raise StatisticalAnalysisError(
            f"Paired alignment requires at least 2 groups, got {len(groups)}."
        )

    group_names = list(groups.keys())
    samples_per_group: dict[str, int] = {}
    indexed: dict[str, dict[str, InstancePrediction]] = {}
    all_sample_ids: set[str] = set()

    for name in group_names:
        preds = groups[name]
        samples_per_group[name] = len(preds)
        group_map: dict[str, InstancePrediction] = {}
        duplicates: list[str] = []
        for pred in preds:
            if not isinstance(pred, InstancePrediction):
                raise StatisticalAnalysisError("All items in groups must be InstancePrediction instances.")
            if pred.sample_id in group_map:
                duplicates.append(pred.sample_id)
            else:
                group_map[pred.sample_id] = pred
        if duplicates:
            unique_dups = sorted(set(duplicates))
            raise StatisticalAnalysisError(
                f"Duplicate sample_id(s) detected in group '{name}': {unique_dups}"
            )
        indexed[name] = group_map
        all_sample_ids.update(group_map.keys())

    common_ids = sorted(
        set.intersection(*(set(indexed[name].keys()) for name in group_names))
    )
    raw_intersection_count = len(common_ids)
    dropped_unmatched_count = len(all_sample_ids) - raw_intersection_count

    if strict_exact_match and dropped_unmatched_count > 0:
        raise StatisticalAnalysisError(
            f"Strict exact sample_id match failed: {dropped_unmatched_count} sample_id(s) are not "
            f"shared across all groups {group_names}."
        )

    aligned_ids: list[str] = []
    matrix: list[list[int]] = []
    excluded_invalid_count = 0
    penalized_invalid_count = 0

    for sid in common_ids:
        row_preds = [indexed[name][sid] for name in group_names]
        has_invalid = any(p.parse_status != "ok" for p in row_preds)
        if error_policy == "exclude_invalid":
            if has_invalid:
                excluded_invalid_count += 1
                continue
            aligned_ids.append(sid)
            matrix.append([int(p.is_correct) for p in row_preds])  # type: ignore[arg-type]
        else:
            row: list[int] = []
            for p in row_preds:
                if p.parse_status == "ok":
                    row.append(int(p.is_correct))  # type: ignore[arg-type]
                else:
                    penalized_invalid_count += 1
                    row.append(0)
            aligned_ids.append(sid)
            matrix.append(row)

    summary = AlignmentSummary(
        group_names=group_names,
        samples_per_group=samples_per_group,
        raw_intersection_count=raw_intersection_count,
        dropped_unmatched_count=dropped_unmatched_count,
        error_policy=error_policy,
        excluded_invalid_count=excluded_invalid_count,
        penalized_invalid_count=penalized_invalid_count,
        aligned_sample_count=len(aligned_ids),
    )
    return AlignedPairedDataset(
        sample_ids=aligned_ids,
        group_names=group_names,
        correctness_matrix=matrix,
        summary=summary,
    )


def run_cochran_q(
    aligned: AlignedPairedDataset,
    *,
    alpha: float = 0.05,
    comparison_axis: str = "custom",
    code_smell: str = "ALL",
    fixed_model: str | None = None,
    fixed_experiment: str | None = None,
) -> CochranQResult:
    """Execute Cochran's Q test via statsmodels over an AlignedPairedDataset."""
    alpha_val = _validate_alpha(alpha)
    _validate_choice(comparison_axis, VALID_COMPARISON_AXES, "comparison_axis")

    k = len(aligned.group_names)
    n = len(aligned.sample_ids)

    if k < 3:
        return CochranQResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            groups=list(aligned.group_names),
            n_samples=n,
            statistic=None,
            df=None,
            p_value=None,
            alpha=alpha_val,
            is_significant=False,
            status="skipped_insufficient_runs",
            note="Cochran's Q requires at least 3 compared groups.",
        )

    if n == 0:
        return CochranQResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            groups=list(aligned.group_names),
            n_samples=0,
            statistic=None,
            df=k - 1,
            p_value=None,
            alpha=alpha_val,
            is_significant=False,
            status="insufficient_samples",
            note="Zero aligned samples available for Cochran's Q.",
        )

    mat = np.asarray(aligned.correctness_matrix, dtype=int)
    col_sums = mat.sum(axis=0)
    row_sums = mat.sum(axis=1)
    total = int(col_sums.sum())
    denom = k * total - int((row_sums ** 2).sum())

    if denom == 0:
        return CochranQResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            groups=list(aligned.group_names),
            n_samples=n,
            statistic=0.0,
            df=k - 1,
            p_value=1.0,
            alpha=alpha_val,
            is_significant=False,
            status="degenerate_perfect_agreement",
            note="All groups produced identical correctness on every aligned sample.",
        )

    res = cochrans_q(mat)
    stat = float(res.statistic)
    df = int(res.df)
    pval = float(res.pvalue)
    if math.isnan(stat) or math.isnan(pval):
        return CochranQResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            groups=list(aligned.group_names),
            n_samples=n,
            statistic=0.0,
            df=k - 1,
            p_value=1.0,
            alpha=alpha_val,
            is_significant=False,
            status="degenerate_perfect_agreement",
            note="Degenerate zero-variance table resulted in perfect agreement.",
        )

    return CochranQResult(
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
        groups=list(aligned.group_names),
        n_samples=n,
        statistic=stat,
        df=df,
        p_value=pval,
        alpha=alpha_val,
        is_significant=bool(pval < alpha_val),
        status="executed",
        note=None,
    )


def run_mcnemar_pair(
    vec_a: Sequence[int],
    vec_b: Sequence[int],
    *,
    group_a: str,
    group_b: str,
    alpha: float = 0.05,
    correction: str = "none",
    mcnemar_mode: str = "auto",
    comparison_axis: str = "custom",
    code_smell: str = "ALL",
    fixed_model: str | None = None,
    fixed_experiment: str | None = None,
) -> McNemarResult:
    """Execute a single paired 2x2 McNemar test between two binary correctness vectors."""
    alpha_val = _validate_alpha(alpha)
    _validate_choice(correction, VALID_CORRECTION_METHODS, "correction")
    _validate_choice(mcnemar_mode, VALID_MCNEMAR_MODES, "mcnemar_mode")
    _validate_choice(comparison_axis, VALID_COMPARISON_AXES, "comparison_axis")
    if len(vec_a) != len(vec_b):
        raise StatisticalAnalysisError("McNemar input vectors must have identical length.")

    n = len(vec_a)
    a = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 1)
    b = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 1)
    d = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 0)

    if n == 0:
        method = "exact" if mcnemar_mode in ("auto", "exact") else "asymptotic_corrected"
        return McNemarResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            group_a=group_a,
            group_b=group_b,
            n_samples=0,
            a=0,
            b=0,
            c=0,
            d=0,
            method=method,
            statistic=None,
            p_value_raw=None,
            p_value_adjusted=None,
            correction_method=correction,
            alpha=alpha_val,
            is_significant=False,
            status="insufficient_samples",
            note="Zero aligned samples available for McNemar test.",
        )

    discordant = b + c
    if discordant == 0:
        method = "exact" if mcnemar_mode in ("auto", "exact") else "asymptotic_corrected"
        return McNemarResult(
            comparison_axis=comparison_axis,
            code_smell=code_smell,
            fixed_model=fixed_model,
            fixed_experiment=fixed_experiment,
            group_a=group_a,
            group_b=group_b,
            n_samples=n,
            a=a,
            b=b,
            c=c,
            d=d,
            method=method,
            statistic=0.0,
            p_value_raw=1.0,
            p_value_adjusted=1.0,
            correction_method=correction,
            alpha=alpha_val,
            is_significant=False,
            status="degenerate_perfect_agreement",
            note="Zero discordant pairs (b + c == 0).",
        )

    if mcnemar_mode == "exact":
        use_exact = True
    elif mcnemar_mode == "asymptotic":
        use_exact = False
    else:
        use_exact = discordant < 25

    method = "exact" if use_exact else "asymptotic_corrected"
    res = mcnemar([[a, b], [c, d]], exact=use_exact, correction=True)
    stat = float(res.statistic)
    p_raw = float(res.pvalue)

    return McNemarResult(
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
        group_a=group_a,
        group_b=group_b,
        n_samples=n,
        a=a,
        b=b,
        c=c,
        d=d,
        method=method,
        statistic=stat,
        p_value_raw=p_raw,
        p_value_adjusted=p_raw,
        correction_method=correction,
        alpha=alpha_val,
        is_significant=bool(p_raw < alpha_val),
        status="executed",
        note=None,
    )


def run_mcnemar_pairwise(
    aligned: AlignedPairedDataset,
    *,
    alpha: float = 0.05,
    correction: str = "holm",
    mcnemar_mode: str = "auto",
    comparison_axis: str = "custom",
    code_smell: str = "ALL",
    fixed_model: str | None = None,
    fixed_experiment: str | None = None,
    skip_reason: str | None = None,
) -> list[McNemarResult]:
    """Run pairwise McNemar across all k*(k-1)/2 pairs with multiple-comparison adjustment."""
    alpha_val = _validate_alpha(alpha)
    _validate_choice(correction, VALID_CORRECTION_METHODS, "correction")
    _validate_choice(mcnemar_mode, VALID_MCNEMAR_MODES, "mcnemar_mode")
    _validate_choice(comparison_axis, VALID_COMPARISON_AXES, "comparison_axis")

    k = len(aligned.group_names)
    n = len(aligned.sample_ids)
    results: list[McNemarResult] = []

    if skip_reason is not None:
        _validate_choice(skip_reason, VALID_TEST_STATUSES, "skip_reason")
        for i in range(k):
            for j in range(i + 1, k):
                vec_a = [row[i] for row in aligned.correctness_matrix]
                vec_b = [row[j] for row in aligned.correctness_matrix]
                a = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 1)
                b = sum(1 for x, y in zip(vec_a, vec_b) if x == 1 and y == 0)
                c = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 1)
                d = sum(1 for x, y in zip(vec_a, vec_b) if x == 0 and y == 0)
                method = (
                    "exact"
                    if (mcnemar_mode == "exact" or (mcnemar_mode == "auto" and (b + c) < 25))
                    else "asymptotic_corrected"
                )
                results.append(
                    McNemarResult(
                        comparison_axis=comparison_axis,
                        code_smell=code_smell,
                        fixed_model=fixed_model,
                        fixed_experiment=fixed_experiment,
                        group_a=aligned.group_names[i],
                        group_b=aligned.group_names[j],
                        n_samples=n,
                        a=a,
                        b=b,
                        c=c,
                        d=d,
                        method=method,
                        statistic=None,
                        p_value_raw=None,
                        p_value_adjusted=None,
                        correction_method=correction,
                        alpha=alpha_val,
                        is_significant=False,
                        status=skip_reason,
                        note=f"Pairwise comparison skipped ({skip_reason}).",
                    )
                )
        return results

    for i in range(k):
        for j in range(i + 1, k):
            vec_a = [row[i] for row in aligned.correctness_matrix]
            vec_b = [row[j] for row in aligned.correctness_matrix]
            pair_res = run_mcnemar_pair(
                vec_a,
                vec_b,
                group_a=aligned.group_names[i],
                group_b=aligned.group_names[j],
                alpha=alpha_val,
                correction=correction,
                mcnemar_mode=mcnemar_mode,
                comparison_axis=comparison_axis,
                code_smell=code_smell,
                fixed_model=fixed_model,
                fixed_experiment=fixed_experiment,
            )
            results.append(pair_res)

    adjustable_indices = [idx for idx, r in enumerate(results) if r.p_value_raw is not None]
    if adjustable_indices:
        raw_pvals = [results[idx].p_value_raw for idx in adjustable_indices]
        if correction == "none" or len(raw_pvals) <= 1:
            adjusted_pvals = [float(p) for p in raw_pvals]  # type: ignore[arg-type]
        else:
            _, corrected_arr, _, _ = multipletests(raw_pvals, alpha=alpha_val, method=correction)
            adjusted_pvals = [float(p) for p in corrected_arr]

        for idx, p_adj in zip(adjustable_indices, adjusted_pvals):
            item = results[idx]
            item.p_value_adjusted = p_adj
            item.is_significant = (
                item.status == "executed" and bool(p_adj < alpha_val)
            )

    return results


def _build_scope_id(
    *,
    comparison_axis: str,
    code_smell: str,
    fixed_model: str | None = None,
    fixed_experiment: str | None = None,
) -> str:
    parts = [comparison_axis]
    if fixed_model is not None:
        parts.append(f"model={fixed_model}")
    if fixed_experiment is not None:
        parts.append(f"exp={fixed_experiment}")
    parts.append(f"smell={code_smell}")
    return "|".join(parts)


def _with_composite_all_sample_ids(preds: Sequence[InstancePrediction]) -> list[InstancePrediction]:
    """Prefix sample_id with code_smell for ALL-smell aggregation to prevent cross-smell ID collisions."""
    return [replace(p, sample_id=f"{p.code_smell}::{p.sample_id}") for p in preds]


def _evaluate_scope(
    *,
    groups: Mapping[str, Sequence[InstancePrediction]],
    comparison_axis: str,
    code_smell: str,
    fixed_model: str | None,
    fixed_experiment: str | None,
    alpha: float,
    error_policy: str,
    correction: str,
    mcnemar_mode: str,
    posthoc_policy: str,
    strict_exact_match: bool,
) -> ScopeStatisticalResult:
    aligned = align_paired_predictions(
        groups,
        error_policy=error_policy,
        strict_exact_match=strict_exact_match,
    )
    cochran_res = run_cochran_q(
        aligned,
        alpha=alpha,
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
    )

    skip_reason: str | None = None
    if len(aligned.sample_ids) == 0:
        skip_reason = "insufficient_samples"
    elif (
        posthoc_policy == "if_cochran_significant"
        and len(aligned.group_names) >= 3
        and cochran_res.status in ("executed", "degenerate_perfect_agreement")
        and not cochran_res.is_significant
    ):
        skip_reason = "skipped_cochran_not_significant"

    mcnemar_res = run_mcnemar_pairwise(
        aligned,
        alpha=alpha,
        correction=correction,
        mcnemar_mode=mcnemar_mode,
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
        skip_reason=skip_reason,
    )

    scope_id = _build_scope_id(
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
    )
    return ScopeStatisticalResult(
        scope_id=scope_id,
        comparison_axis=comparison_axis,
        code_smell=code_smell,
        fixed_model=fixed_model,
        fixed_experiment=fixed_experiment,
        alignment=aligned.summary,
        cochran_q=cochran_res,
        mcnemar_pairwise=mcnemar_res,
    )


def _ordered_unique(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def run_statistical_analysis(
    predictions: Sequence[InstancePrediction] | Mapping[str, Sequence[InstancePrediction]],
    *,
    comparison_axes: Sequence[str] = ("by_model", "by_experiment"),
    include_all_smells: bool = True,
    alpha: float = 0.05,
    error_policy: str = "exclude_invalid",
    correction: str = "holm",
    mcnemar_mode: str = "auto",
    posthoc_policy: str = "always",
    strict_exact_match: bool = False,
    created_at: str | None = None,
) -> StatisticalTestsReport:
    """
    Run paired statistical analysis (Cochran's Q + McNemar) stratified by code_smell and ALL.

    When 'predictions' is a Mapping[group_name, Sequence[InstancePrediction]], runs under the
    'custom' comparison axis. When 'predictions' is a flat Sequence[InstancePrediction], runs
    each requested axis in 'comparison_axes' ('by_model', 'by_experiment', 'by_model_experiment').
    """
    alpha_val = _validate_alpha(alpha)
    _validate_choice(error_policy, VALID_ERROR_POLICIES, "error_policy")
    _validate_choice(correction, VALID_CORRECTION_METHODS, "correction")
    _validate_choice(mcnemar_mode, VALID_MCNEMAR_MODES, "mcnemar_mode")
    _validate_choice(posthoc_policy, VALID_POSTHOC_POLICIES, "posthoc_policy")

    scopes: list[ScopeStatisticalResult] = []
    timestamp = created_at or datetime.now(timezone.utc).isoformat()

    if isinstance(predictions, Mapping):
        if len(predictions) < 2:
            raise StatisticalAnalysisError("At least 2 groups are required for custom comparison.")
        all_items = [p for seq in predictions.values() for p in seq]
        if not all_items:
            raise StatisticalAnalysisError("No predictions provided for statistical analysis.")
        smells = _ordered_unique([p.code_smell for p in all_items])
        smell_targets = [*smells, "ALL"] if include_all_smells else smells

        for smell in smell_targets:
            grouped: dict[str, list[InstancePrediction]] = {}
            for gname, seq in predictions.items():
                if smell == "ALL":
                    grouped[gname] = _with_composite_all_sample_ids(seq)
                else:
                    grouped[gname] = [p for p in seq if p.code_smell == smell]
            scopes.append(
                _evaluate_scope(
                    groups=grouped,
                    comparison_axis="custom",
                    code_smell=smell,
                    fixed_model=None,
                    fixed_experiment=None,
                    alpha=alpha_val,
                    error_policy=error_policy,
                    correction=correction,
                    mcnemar_mode=mcnemar_mode,
                    posthoc_policy=posthoc_policy,
                    strict_exact_match=strict_exact_match,
                )
            )
        tracks_included = _ordered_unique([p.track for p in all_items])
        datasets_included = _ordered_unique([p.dataset for p in all_items])
        return StatisticalTestsReport(
            schema_version=SCHEMA_VERSION,
            created_at=timestamp,
            alpha=alpha_val,
            error_policy=error_policy,
            correction_method=correction,
            mcnemar_mode=mcnemar_mode,
            posthoc_policy=posthoc_policy,
            comparison_axes=["custom"],
            scopes=scopes,
            tracks_included=tracks_included,
            datasets_included=datasets_included,
        )

    if isinstance(predictions, (str, bytes)) or not predictions:
        raise StatisticalAnalysisError("Predictions sequence cannot be empty.")
    if not comparison_axes:
        raise StatisticalAnalysisError("At least one comparison axis must be specified.")
    axes = [_validate_choice(ax, VALID_COMPARISON_AXES, "comparison_axes") for ax in comparison_axes]
    if "custom" in axes:
        raise StatisticalAnalysisError(
            "Axis 'custom' requires passing a Mapping[group_name, Sequence[InstancePrediction]]."
        )

    all_preds = list(predictions)
    experiments = _ordered_unique([p.experiment for p in all_preds])
    models = _ordered_unique([p.model for p in all_preds])
    tracks_included = _ordered_unique([p.track for p in all_preds])
    datasets_included = _ordered_unique([p.dataset for p in all_preds])

    for axis in axes:
        if axis == "by_model":
            for exp in experiments:
                exp_preds = [p for p in all_preds if p.experiment == exp]
                exp_smells = _ordered_unique([p.code_smell for p in exp_preds])
                targets = [*exp_smells, "ALL"] if include_all_smells else exp_smells
                for smell in targets:
                    slice_preds = (
                        _with_composite_all_sample_ids(exp_preds)
                        if smell == "ALL"
                        else [p for p in exp_preds if p.code_smell == smell]
                    )
                    by_m: dict[str, list[InstancePrediction]] = {}
                    for p in slice_preds:
                        by_m.setdefault(p.model, []).append(p)
                    if len(by_m) < 2:
                        raise StatisticalAnalysisError(
                            f"Axis 'by_model' for experiment='{exp}', code_smell='{smell}' "
                            f"requires at least 2 models, found {len(by_m)}."
                        )
                    scopes.append(
                        _evaluate_scope(
                            groups=by_m,
                            comparison_axis="by_model",
                            code_smell=smell,
                            fixed_model=None,
                            fixed_experiment=exp,
                            alpha=alpha_val,
                            error_policy=error_policy,
                            correction=correction,
                            mcnemar_mode=mcnemar_mode,
                            posthoc_policy=posthoc_policy,
                            strict_exact_match=strict_exact_match,
                        )
                    )
        elif axis == "by_experiment":
            for mdl in models:
                mdl_preds = [p for p in all_preds if p.model == mdl]
                mdl_smells = _ordered_unique([p.code_smell for p in mdl_preds])
                targets = [*mdl_smells, "ALL"] if include_all_smells else mdl_smells
                for smell in targets:
                    slice_preds = (
                        _with_composite_all_sample_ids(mdl_preds)
                        if smell == "ALL"
                        else [p for p in mdl_preds if p.code_smell == smell]
                    )
                    by_e: dict[str, list[InstancePrediction]] = {}
                    for p in slice_preds:
                        by_e.setdefault(p.experiment, []).append(p)
                    if len(by_e) < 2:
                        raise StatisticalAnalysisError(
                            f"Axis 'by_experiment' for model='{mdl}', code_smell='{smell}' "
                            f"requires at least 2 experiments, found {len(by_e)}."
                        )
                    scopes.append(
                        _evaluate_scope(
                            groups=by_e,
                            comparison_axis="by_experiment",
                            code_smell=smell,
                            fixed_model=mdl,
                            fixed_experiment=None,
                            alpha=alpha_val,
                            error_policy=error_policy,
                            correction=correction,
                            mcnemar_mode=mcnemar_mode,
                            posthoc_policy=posthoc_policy,
                            strict_exact_match=strict_exact_match,
                        )
                    )
        elif axis == "by_model_experiment":
            all_smells = _ordered_unique([p.code_smell for p in all_preds])
            targets = [*all_smells, "ALL"] if include_all_smells else all_smells
            for smell in targets:
                slice_preds = (
                    _with_composite_all_sample_ids(all_preds)
                    if smell == "ALL"
                    else [p for p in all_preds if p.code_smell == smell]
                )
                by_me: dict[str, list[InstancePrediction]] = {}
                for p in slice_preds:
                    key = f"{p.model}::{p.experiment}"
                    by_me.setdefault(key, []).append(p)
                if len(by_me) < 2:
                    raise StatisticalAnalysisError(
                        f"Axis 'by_model_experiment' for code_smell='{smell}' "
                        f"requires at least 2 (model, experiment) combinations, found {len(by_me)}."
                    )
                scopes.append(
                    _evaluate_scope(
                        groups=by_me,
                        comparison_axis="by_model_experiment",
                        code_smell=smell,
                        fixed_model=None,
                        fixed_experiment=None,
                        alpha=alpha_val,
                        error_policy=error_policy,
                        correction=correction,
                        mcnemar_mode=mcnemar_mode,
                        posthoc_policy=posthoc_policy,
                        strict_exact_match=strict_exact_match,
                    )
                )

    return StatisticalTestsReport(
        schema_version=SCHEMA_VERSION,
        created_at=timestamp,
        alpha=alpha_val,
        error_policy=error_policy,
        correction_method=correction,
        mcnemar_mode=mcnemar_mode,
        posthoc_policy=posthoc_policy,
        comparison_axes=axes,
        scopes=scopes,
        tracks_included=tracks_included,
        datasets_included=datasets_included,
    )
