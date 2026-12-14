"""Unit, analytical oracle, export, and CLI tests for shared.statistical_tests and stats_exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest, chi2

from shared import StatisticalAnalysisError
from shared.exporters import export_predictions_csv
from shared.schemas import InstancePrediction
from shared.statistical_tests import (
    align_paired_predictions,
    load_predictions_csv,
    run_cochran_q,
    run_mcnemar_pair,
    run_mcnemar_pairwise,
    run_statistical_analysis,
)
from shared.stats_cli import main as stats_cli_main
from shared.stats_exporters import (
    STATISTICAL_TESTS_CSV_COLUMNS,
    export_statistical_artifacts,
)


def _pred(
    sample_id: str,
    *,
    model: str = "model_a",
    experiment: str = "EXP1",
    code_smell: str = "Long Method",
    correct: int | None = 1,
    parse_status: str = "ok",
    track: str = "attention_smelling2",
    dataset: str = "dacosx",
) -> InstancePrediction:
    expected = 1
    if parse_status == "ok":
        assert correct in (0, 1)
        predicted = 1 if correct == 1 else 0
        raw = "YES" if predicted == 1 else "NO"
        is_correct = correct
    else:
        predicted = None
        is_correct = None
        raw = "" if parse_status == "empty" else "err"
    return InstancePrediction(
        sample_id=sample_id,
        track=track,
        dataset=dataset,
        experiment=experiment,
        code_smell=code_smell,
        model=model,
        expected_label=expected,
        predicted_label=predicted,
        is_correct=is_correct,
        parse_status=parse_status,
        raw_response=raw,
    )


class TestPairedAlignment:
    def test_aligns_shuffled_ids_and_computes_exact_intersection(self):
        grp_a = [
            _pred("S3", model="A", correct=1),
            _pred("S1", model="A", correct=0),
            _pred("S2", model="A", correct=1),
            _pred("S_EXTRA_A", model="A", correct=1),
        ]
        grp_b = [
            _pred("S2", model="B", correct=0),
            _pred("S3", model="B", correct=1),
            _pred("S1", model="B", correct=1),
            _pred("S_EXTRA_B", model="B", correct=0),
        ]

        aligned = align_paired_predictions({"A": grp_a, "B": grp_b})
        assert aligned.sample_ids == ["S1", "S2", "S3"]
        assert aligned.correctness_matrix == [[0, 1], [1, 0], [1, 1]]
        assert aligned.summary.samples_per_group == {"A": 4, "B": 4}
        assert aligned.summary.raw_intersection_count == 3
        assert aligned.summary.dropped_unmatched_count == 2
        assert aligned.summary.aligned_sample_count == 3

    def test_rejects_duplicate_sample_id_and_strict_mismatch(self):
        dup_group = [_pred("S1", model="A"), _pred("S1", model="A")]
        other_group = [_pred("S1", model="B")]
        with pytest.raises(StatisticalAnalysisError, match="Duplicate sample_id"):
            align_paired_predictions({"A": dup_group, "B": other_group})

        with pytest.raises(StatisticalAnalysisError, match="Strict exact sample_id match failed"):
            align_paired_predictions(
                {"A": [_pred("S1"), _pred("S2")], "B": [_pred("S1")]},
                strict_exact_match=True,
            )

        with pytest.raises(StatisticalAnalysisError):
            align_paired_predictions({"only_one": [_pred("S1")]})

    def test_error_policies_exclude_invalid_and_treat_as_incorrect(self):
        grp_a = [
            _pred("S1", model="A", correct=1),
            _pred("S2", model="A", parse_status="parse_error"),
            _pred("S3", model="A", correct=0),
        ]
        grp_b = [
            _pred("S1", model="B", correct=1),
            _pred("S2", model="B", correct=1),
            _pred("S3", model="B", parse_status="api_error"),
        ]

        excluded = align_paired_predictions({"A": grp_a, "B": grp_b}, error_policy="exclude_invalid")
        assert excluded.sample_ids == ["S1"]
        assert excluded.correctness_matrix == [[1, 1]]
        assert excluded.summary.excluded_invalid_count == 2
        assert excluded.summary.penalized_invalid_count == 0
        assert excluded.summary.aligned_sample_count == 1

        penalized = align_paired_predictions({"A": grp_a, "B": grp_b}, error_policy="treat_as_incorrect")
        assert penalized.sample_ids == ["S1", "S2", "S3"]
        assert penalized.correctness_matrix == [[1, 1], [0, 1], [0, 0]]
        assert penalized.summary.excluded_invalid_count == 0
        assert penalized.summary.penalized_invalid_count == 2
        assert penalized.summary.aligned_sample_count == 3

    def test_load_predictions_csv_round_trip(self, tmp_path: Path):
        preds = [_pred("S1", model="A", correct=1), _pred("S2", model="A", parse_status="empty")]
        csv_path = export_predictions_csv(preds, tmp_path / "predictions.csv")
        loaded = load_predictions_csv(csv_path)
        assert len(loaded) == 2
        assert loaded[0].sample_id == "S1"
        assert loaded[1].parse_status == "empty"

        with pytest.raises(StatisticalAnalysisError):
            load_predictions_csv(tmp_path / "missing.csv")


class TestCochranQAndMcNemarOracles:
    def test_cochran_q_matches_analytical_formula(self):
        # 12 samples across 3 models with clear differences
        # M1: 11/12, M2: 6/12, M3: 2/12
        rows = [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [0, 0, 0],
        ]
        preds_map = {
            name: [_pred(f"S{i}", model=name, correct=rows[i][col]) for i in range(len(rows))]
            for col, name in enumerate(["M1", "M2", "M3"])
        }
        aligned = align_paired_predictions(preds_map)
        res = run_cochran_q(aligned, alpha=0.05)

        # Analytical Cochran's Q = (k-1) * [k * sum(C_j^2) - T^2] / [k * T - sum(R_i^2)]
        k = 3
        c_sums = [sum(r[j] for r in rows) for j in range(k)]
        r_sums = [sum(r) for r in rows]
        total = sum(c_sums)
        q_expected = ((k - 1) * (k * sum(c**2 for c in c_sums) - total**2)) / (
            k * total - sum(r**2 for r in r_sums)
        )
        p_expected = float(chi2.sf(q_expected, df=k - 1))

        assert res.status == "executed"
        assert res.df == 2
        assert res.n_samples == 12
        assert res.statistic == pytest.approx(q_expected, abs=1e-6)
        assert res.p_value == pytest.approx(p_expected, abs=1e-6)
        assert res.is_significant is True

    def test_cochran_q_degenerate_and_skip_cases(self):
        # k < 3 -> skipped_insufficient_runs
        two_groups = align_paired_predictions(
            {"M1": [_pred("S1", correct=1)], "M2": [_pred("S1", correct=0)]}
        )
        res_skip = run_cochran_q(two_groups)
        assert res_skip.status == "skipped_insufficient_runs"
        assert res_skip.statistic is None
        assert res_skip.is_significant is False

        # Perfect agreement -> degenerate_perfect_agreement
        perfect = align_paired_predictions(
            {
                "M1": [_pred("S1", correct=1), _pred("S2", correct=0)],
                "M2": [_pred("S1", correct=1), _pred("S2", correct=0)],
                "M3": [_pred("S1", correct=1), _pred("S2", correct=0)],
            }
        )
        res_deg = run_cochran_q(perfect)
        assert res_deg.status == "degenerate_perfect_agreement"
        assert res_deg.statistic == 0.0
        assert res_deg.p_value == 1.0
        assert res_deg.is_significant is False

        # n == 0 -> insufficient_samples
        empty_aligned = align_paired_predictions(
            {
                "M1": [_pred("S1", parse_status="empty")],
                "M2": [_pred("S1", correct=1)],
                "M3": [_pred("S1", correct=1)],
            },
            error_policy="exclude_invalid",
        )
        res_empty = run_cochran_q(empty_aligned)
        assert res_empty.status == "insufficient_samples"
        assert res_empty.n_samples == 0
        assert res_empty.is_significant is False

    def test_mcnemar_exact_and_asymptotic_and_perfect_agreement(self):
        # b = 12, c = 2 -> b + c = 14 < 25 => exact binomial
        vec_a = [1] * 5 + [1] * 12 + [0] * 2 + [0] * 3
        vec_b = [1] * 5 + [0] * 12 + [1] * 2 + [0] * 3
        res_exact = run_mcnemar_pair(vec_a, vec_b, group_a="A", group_b="B", mcnemar_mode="auto")
        expected_p_exact = float(binomtest(min(12, 2), 14, 0.5).pvalue)
        assert res_exact.method == "exact"
        assert (res_exact.a, res_exact.b, res_exact.c, res_exact.d) == (5, 12, 2, 3)
        assert res_exact.p_value_raw == pytest.approx(expected_p_exact, abs=1e-6)
        assert res_exact.is_significant is True

        # b = 30, c = 10 -> b + c = 40 >= 25 => asymptotic with continuity correction
        vec_a2 = [1] * 10 + [1] * 30 + [0] * 10 + [0] * 10
        vec_b2 = [1] * 10 + [0] * 30 + [1] * 10 + [0] * 10
        res_asymp = run_mcnemar_pair(vec_a2, vec_b2, group_a="A", group_b="B", mcnemar_mode="auto")
        expected_stat = ((abs(30 - 10) - 1) ** 2) / 40.0
        expected_p_asymp = float(chi2.sf(expected_stat, df=1))
        assert res_asymp.method == "asymptotic_corrected"
        assert res_asymp.statistic == pytest.approx(expected_stat, abs=1e-6)
        assert res_asymp.p_value_raw == pytest.approx(expected_p_asymp, abs=1e-6)

        # b = 0, c = 0 -> degenerate_perfect_agreement
        res_zero = run_mcnemar_pair([1, 0, 1], [1, 0, 1], group_a="A", group_b="B")
        assert res_zero.status == "degenerate_perfect_agreement"
        assert res_zero.statistic == 0.0
        assert res_zero.p_value_raw == 1.0
        assert res_zero.is_significant is False

    def test_mcnemar_pairwise_holm_bonferroni_and_none_adjustments(self):
        rows = [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
        ]
        aligned = align_paired_predictions(
            {
                name: [_pred(f"S{i}", model=name, correct=rows[i][col]) for i in range(len(rows))]
                for col, name in enumerate(["M1", "M2", "M3"])
            }
        )

        holm_res = run_mcnemar_pairwise(aligned, alpha=0.05, correction="holm")
        bonf_res = run_mcnemar_pairwise(aligned, alpha=0.05, correction="bonferroni")
        none_res = run_mcnemar_pairwise(aligned, alpha=0.05, correction="none")

        assert len(holm_res) == 3
        raws = [r.p_value_raw for r in holm_res]
        assert [r.p_value_adjusted for r in none_res] == pytest.approx(raws, abs=1e-9)

        # Verify Bonferroni = min(1, 3 * raw)
        for b_item, raw in zip(bonf_res, raws):
            assert b_item.p_value_adjusted == pytest.approx(min(1.0, 3.0 * raw), abs=1e-6)

        # Verify Holm-Bonferroni <= Bonferroni and >= raw
        for h_item, b_item, raw in zip(holm_res, bonf_res, raws):
            assert raw - 1e-12 <= h_item.p_value_adjusted <= b_item.p_value_adjusted + 1e-12


class TestFactorialAnalysisExportersAndCLI:
    def _build_factorial_dataset(self) -> list[InstancePrediction]:
        preds: list[InstancePrediction] = []
        models = ["gpt-4o", "gemini-2.5-flash", "jev-local"]
        experiments = ["EXP1", "EXP2"]
        smells = ["Long Method", "God Class"]

        for smell_idx, smell in enumerate(smells):
            for exp_idx, exp in enumerate(experiments):
                for m_idx, model in enumerate(models):
                    for s_i in range(16):
                        sid = f"{smell[:2].upper()}_{s_i:02d}"
                        # Create systematic accuracy progression across models and experiments
                        if m_idx == 0 and exp_idx == 1:
                            correct = 1 if s_i < 15 else 0
                        elif m_idx == 0:
                            correct = 1 if s_i < 12 else 0
                        elif m_idx == 1:
                            correct = 1 if s_i < 9 else 0
                        else:
                            correct = 1 if (s_i + smell_idx) % 3 == 0 else 0
                        preds.append(
                            _pred(
                                sid,
                                model=model,
                                experiment=exp,
                                code_smell=smell,
                                correct=correct,
                            )
                        )
        return preds

    def test_factorial_axes_and_posthoc_conditional_policy(self, tmp_path: Path):
        preds = self._build_factorial_dataset()
        report = run_statistical_analysis(
            preds,
            comparison_axes=("by_model", "by_experiment", "by_model_experiment"),
            include_all_smells=True,
            alpha=0.05,
            error_policy="exclude_invalid",
            correction="holm",
            posthoc_policy="always",
        )

        axes_seen = {s.comparison_axis for s in report.scopes}
        assert axes_seen == {"by_model", "by_experiment", "by_model_experiment"}

        # by_model: 2 exps * (2 smells + ALL) = 6 scopes (each 3 models => 3 McNemar pairs)
        by_model_scopes = [s for s in report.scopes if s.comparison_axis == "by_model"]
        assert len(by_model_scopes) == 6
        assert all(s.cochran_q.status == "executed" for s in by_model_scopes)
        assert all(len(s.mcnemar_pairwise) == 3 for s in by_model_scopes)

        # by_experiment: 3 models * (2 smells + ALL) = 9 scopes (each 2 exps => Cochran skipped)
        by_exp_scopes = [s for s in report.scopes if s.comparison_axis == "by_experiment"]
        assert len(by_exp_scopes) == 9
        assert all(s.cochran_q.status == "skipped_insufficient_runs" for s in by_exp_scopes)
        assert all(len(s.mcnemar_pairwise) == 1 for s in by_exp_scopes)

        # by_model_experiment: 3 smells (2 + ALL), 6 combinations => 15 McNemar pairs each
        by_me_scopes = [s for s in report.scopes if s.comparison_axis == "by_model_experiment"]
        assert len(by_me_scopes) == 3
        assert all(len(s.mcnemar_pairwise) == 15 for s in by_me_scopes)

        # ALL scope combines 16 + 16 = 32 samples per group without smell ID collision
        all_scope = next(s for s in by_model_scopes if s.code_smell == "ALL" and s.fixed_experiment == "EXP1")
        assert all_scope.alignment.aligned_sample_count == 32

        # Export JSON & CSV
        paths = export_statistical_artifacts(report, tmp_path / "stats")
        json_data = json.loads(paths["statistical_tests_json"].read_text(encoding="utf-8"))
        assert len(json_data["scopes"]) == len(report.scopes)

        with paths["statistical_tests_csv"].open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == STATISTICAL_TESTS_CSV_COLUMNS
            rows = list(reader)
        expected_rows = sum(1 + len(s.mcnemar_pairwise) for s in report.scopes)
        assert len(rows) == expected_rows

    def test_if_cochran_significant_skips_posthoc_when_not_significant(self):
        # 3 identical models -> Cochran Q is non-significant (degenerate/equal), post-hoc skipped
        preds_map = {
            "M1": [_pred(f"S{i}", correct=i % 2) for i in range(10)],
            "M2": [_pred(f"S{i}", correct=i % 2) for i in range(10)],
            "M3": [_pred(f"S{i}", correct=i % 2) for i in range(10)],
        }
        report = run_statistical_analysis(
            preds_map,
            posthoc_policy="if_cochran_significant",
        )
        # Note: degenerate_perfect_agreement has status != "executed", let's also test non-degenerate p > 0.05
        assert report.scopes[0].cochran_q.is_significant is False

        # Non-degenerate non-significant Cochran Q
        preds_map_ns = {
            "M1": [_pred(f"S{i}", correct=(1 if i in (0, 1, 2) else 0)) for i in range(10)],
            "M2": [_pred(f"S{i}", correct=(1 if i in (3, 4, 5) else 0)) for i in range(10)],
            "M3": [_pred(f"S{i}", correct=(1 if i in (6, 7, 8) else 0)) for i in range(10)],
        }
        report_ns = run_statistical_analysis(
            preds_map_ns,
            include_all_smells=False,
            posthoc_policy="if_cochran_significant",
        )
        assert report_ns.scopes[0].cochran_q.status == "executed"
        assert report_ns.scopes[0].cochran_q.is_significant is False
        assert all(
            mc.status == "skipped_cochran_not_significant"
            for mc in report_ns.scopes[0].mcnemar_pairwise
        )

    def test_stats_cli_end_to_end_and_error_handling(self, tmp_path: Path):
        preds = self._build_factorial_dataset()
        run_dirs: list[str] = []
        for idx, model in enumerate(["gpt-4o", "gemini-2.5-flash", "jev-local"]):
            rdir = tmp_path / f"run_{idx}"
            rdir.mkdir()
            model_preds = [p for p in preds if p.model == model]
            export_predictions_csv(model_preds, rdir / "predictions.csv")
            run_dirs.append(str(rdir))

        out_dir = tmp_path / "cli_out"
        rc = stats_cli_main(
            [
                "--inputs",
                *run_dirs,
                "--axes",
                "by_model",
                "by_experiment",
                "--alpha",
                "0.05",
                "--error-policy",
                "exclude_invalid",
                "--correction",
                "holm",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        assert (out_dir / "statistical_tests.json").is_file()
        assert (out_dir / "statistical_tests.csv").is_file()

        # Invalid alpha rejected cleanly with non-zero exit code
        rc_err = stats_cli_main(
            [
                "--inputs",
                *run_dirs,
                "--alpha",
                "1.5",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc_err == 2
