"""Reproducible CLI entrypoint for paired Cochran's Q and McNemar statistical analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from shared import (
    StatisticalAnalysisError,
    VALID_COMPARISON_AXES,
    VALID_CORRECTION_METHODS,
    VALID_ERROR_POLICIES,
    VALID_MCNEMAR_MODES,
    VALID_POSTHOC_POLICIES,
)
from shared.schemas import InstancePrediction
from shared.statistical_tests import load_predictions_csv, run_statistical_analysis
from shared.stats_exporters import export_statistical_artifacts


def _resolve_predictions_path(raw_input: str) -> Path:
    path = Path(raw_input)
    if path.is_dir():
        candidate = path / "predictions.csv"
        if candidate.is_file():
            return candidate
        raise StatisticalAnalysisError(
            f"Run directory '{path}' does not contain a 'predictions.csv' file."
        )
    if path.is_file():
        return path
    raise StatisticalAnalysisError(f"Input path does not exist: '{path}'")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shared.stats_cli",
        description=(
            "Run paired Cochran's Q and McNemar statistical analysis over canonical "
            "predictions.csv artifacts and export statistical_tests.json / statistical_tests.csv."
        ),
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to canonical predictions.csv files or run directories containing predictions.csv.",
    )
    parser.add_argument(
        "--axes",
        nargs="+",
        default=["by_model", "by_experiment"],
        choices=[ax for ax in VALID_COMPARISON_AXES if ax != "custom"],
        help="Comparison axes to evaluate (default: by_model by_experiment).",
    )
    parser.add_argument(
        "--no-all-smells",
        action="store_true",
        help="Do not include the aggregated 'ALL' code_smell scope.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold alpha in (0, 1) (default: 0.05).",
    )
    parser.add_argument(
        "--error-policy",
        default="exclude_invalid",
        choices=list(VALID_ERROR_POLICIES),
        help="Policy for samples with parse_status != 'ok' (default: exclude_invalid).",
    )
    parser.add_argument(
        "--correction",
        default="holm",
        choices=list(VALID_CORRECTION_METHODS),
        help="Multiple-comparison p-value adjustment method (default: holm).",
    )
    parser.add_argument(
        "--mcnemar-mode",
        default="auto",
        choices=list(VALID_MCNEMAR_MODES),
        help="McNemar variant: auto (exact if b+c<25), exact, or asymptotic (default: auto).",
    )
    parser.add_argument(
        "--posthoc-policy",
        default="always",
        choices=list(VALID_POSTHOC_POLICIES),
        help="When to run pairwise McNemar for >=3 groups (default: always).",
    )
    parser.add_argument(
        "--strict-exact-match",
        action="store_true",
        help="Fail if compared groups do not share the exact same set of sample_ids.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where statistical_tests.json and statistical_tests.csv will be written.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        all_predictions: list[InstancePrediction] = []
        for raw_in in args.inputs:
            csv_path = _resolve_predictions_path(raw_in)
            all_predictions.extend(load_predictions_csv(csv_path))

        report = run_statistical_analysis(
            all_predictions,
            comparison_axes=args.axes,
            include_all_smells=not args.no_all_smells,
            alpha=args.alpha,
            error_policy=args.error_policy,
            correction=args.correction,
            mcnemar_mode=args.mcnemar_mode,
            posthoc_policy=args.posthoc_policy,
            strict_exact_match=args.strict_exact_match,
        )
        artifacts = export_statistical_artifacts(report, args.output_dir)
    except StatisticalAnalysisError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(
        f"Statistical analysis complete: {len(report.scopes)} scope(s) evaluated "
        f"(alpha={report.alpha}, error_policy={report.error_policy}, "
        f"correction={report.correction_method})."
    )
    print(f"  Tracks  : {', '.join(report.tracks_included)}")
    print(f"  Datasets: {', '.join(report.datasets_included)}")
    print(f"  JSON    : {artifacts['statistical_tests_json']}")
    print(f"  CSV     : {artifacts['statistical_tests_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
