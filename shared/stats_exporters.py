"""Structured JSON and CSV exporters for paired statistical test artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from shared.statistical_tests import StatisticalTestsReport

STATISTICAL_TESTS_CSV_COLUMNS: tuple[str, ...] = (
    "scope_id",
    "comparison_axis",
    "fixed_model",
    "fixed_experiment",
    "code_smell",
    "test_type",
    "group_a",
    "group_b",
    "groups_compared",
    "n_samples",
    "a",
    "b",
    "c",
    "d",
    "df",
    "method",
    "statistic",
    "p_value_raw",
    "p_value_adjusted",
    "correction_method",
    "alpha",
    "is_significant",
    "error_policy",
    "status",
    "note",
    "tracks_included",
    "datasets_included",
)


def export_statistical_tests_json(
    report: StatisticalTestsReport,
    output_path: Path | str,
) -> Path:
    """Export validated StatisticalTestsReport to statistical_tests.json."""
    report.validate()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def export_statistical_tests_csv(
    report: StatisticalTestsReport,
    output_path: Path | str,
) -> Path:
    """Export flat, spreadsheet-ready statistical_tests.csv (one row per Cochran Q or McNemar test)."""
    report.validate()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(STATISTICAL_TESTS_CSV_COLUMNS),
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()

        tracks_str = " | ".join(report.tracks_included)
        datasets_str = " | ".join(report.datasets_included)

        for scope in report.scopes:
            cq = scope.cochran_q
            writer.writerow(
                {
                    "scope_id": scope.scope_id,
                    "comparison_axis": cq.comparison_axis,
                    "fixed_model": cq.fixed_model,
                    "fixed_experiment": cq.fixed_experiment,
                    "code_smell": cq.code_smell,
                    "test_type": "cochran_q",
                    "group_a": None,
                    "group_b": None,
                    "groups_compared": " | ".join(cq.groups),
                    "n_samples": cq.n_samples,
                    "a": None,
                    "b": None,
                    "c": None,
                    "d": None,
                    "df": cq.df,
                    "method": "cochran_q",
                    "statistic": cq.statistic,
                    "p_value_raw": cq.p_value,
                    "p_value_adjusted": cq.p_value,
                    "correction_method": "none",
                    "alpha": cq.alpha,
                    "is_significant": cq.is_significant,
                    "error_policy": scope.alignment.error_policy,
                    "status": cq.status,
                    "note": cq.note,
                    "tracks_included": tracks_str,
                    "datasets_included": datasets_str,
                }
            )

            for mc in scope.mcnemar_pairwise:
                writer.writerow(
                    {
                        "scope_id": scope.scope_id,
                        "comparison_axis": mc.comparison_axis,
                        "fixed_model": mc.fixed_model,
                        "fixed_experiment": mc.fixed_experiment,
                        "code_smell": mc.code_smell,
                        "test_type": "mcnemar",
                        "group_a": mc.group_a,
                        "group_b": mc.group_b,
                        "groups_compared": f"{mc.group_a} vs {mc.group_b}",
                        "n_samples": mc.n_samples,
                        "a": mc.a,
                        "b": mc.b,
                        "c": mc.c,
                        "d": mc.d,
                        "df": 1 if mc.method == "asymptotic_corrected" else None,
                        "method": mc.method,
                        "statistic": mc.statistic,
                        "p_value_raw": mc.p_value_raw,
                        "p_value_adjusted": mc.p_value_adjusted,
                        "correction_method": mc.correction_method,
                        "alpha": mc.alpha,
                        "is_significant": mc.is_significant,
                        "error_policy": scope.alignment.error_policy,
                        "status": mc.status,
                        "note": mc.note,
                        "tracks_included": tracks_str,
                        "datasets_included": datasets_str,
                    }
                )
    return path


def export_statistical_artifacts(
    report: StatisticalTestsReport,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Export both statistical_tests.json and statistical_tests.csv into output_dir."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = export_statistical_tests_json(report, out_root / "statistical_tests.json")
    csv_path = export_statistical_tests_csv(report, out_root / "statistical_tests.csv")
    return {
        "statistical_tests_json": json_path,
        "statistical_tests_csv": csv_path,
    }
