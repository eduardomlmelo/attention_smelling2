"""Offline CLI tests for paired Cochran's Q and McNemar combining attention_smelling2 and crowdsmelling."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

from shared.stats_exporters import STATISTICAL_TESTS_CSV_COLUMNS


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_track_with_model(
    module: str,
    base_config_rel: str,
    *,
    run_id: str,
    model_name: str,
    seed: int,
    tmp_path: Path,
) -> Path:
    cfg = yaml.safe_load((REPO_ROOT / base_config_rel).read_text(encoding="utf-8"))
    cfg["run_id"] = run_id
    cfg["seed"] = seed
    cfg["llm"]["model"] = model_name
    cfg["output_root"] = str(tmp_path / "results")
    cfg_path = tmp_path / f"{run_id}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-m", module, "--config", str(cfg_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"{module} failed:\n{res.stderr}\n{res.stdout}"
    track = module.split(".")[0]
    return tmp_path / "results" / track / run_id


class TestCombinedStatisticalAnalysisCLI:
    def test_combined_two_tracks_by_experiment_cochran_q_and_mcnemar(self, tmp_path: Path) -> None:
        att_dir = _run_track_with_model(
            "attention_smelling2.main",
            "attention_smelling2/configs/smoke.yaml",
            run_id="smoke_att",
            model_name="mock-model",
            seed=123,
            tmp_path=tmp_path,
        )
        crowd_dir = _run_track_with_model(
            "crowdsmelling.main",
            "crowdsmelling/configs/smoke.yaml",
            run_id="smoke_crowd",
            model_name="mock-model",
            seed=123,
            tmp_path=tmp_path,
        )

        out_dir = tmp_path / "stats_combined"
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "shared.stats_cli",
                "--inputs",
                str(att_dir),
                str(crowd_dir),
                "--axes",
                "by_experiment",
                "--alpha",
                "0.05",
                "--error-policy",
                "exclude_invalid",
                "--correction",
                "holm",
                "--output-dir",
                str(out_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"stats_cli failed:\n{res.stderr}\n{res.stdout}"

        json_path = out_dir / "statistical_tests.json"
        csv_path = out_dir / "statistical_tests.csv"
        assert json_path.is_file()
        assert csv_path.is_file()

        report = json.loads(json_path.read_text(encoding="utf-8"))
        assert set(report["tracks_included"]) == {"attention_smelling2", "crowdsmelling"}
        assert set(report["datasets_included"]) == {"DACOSx", "Crowdsmelling"}

        # Scopes cover each individual smell (5 distinct smells) + ALL = 6 scopes
        scopes_by_smell = {s["code_smell"]: s for s in report["scopes"]}
        assert set(scopes_by_smell.keys()) == {
            "long_method",
            "long_parameter_list",
            "multifaceted_abstraction",
            "god_class",
            "feature_envy",
            "ALL",
        }

        # ALL combines 12 DACOSx + 12 Crowdsmelling = 24 paired instances across EXP1..EXP4
        all_scope = scopes_by_smell["ALL"]
        assert all_scope["alignment"]["aligned_sample_count"] == 24
        assert all_scope["cochran_q"]["groups"] == ["EXP1", "EXP2", "EXP3", "EXP4"]
        assert all_scope["cochran_q"]["df"] == 3
        assert len(all_scope["mcnemar_pairwise"]) == 6  # C(4, 2)

        # Shared smell 'long_method' combines 4 DACOSx + 4 Crowdsmelling = 8 paired instances
        lm_scope = scopes_by_smell["long_method"]
        assert lm_scope["alignment"]["aligned_sample_count"] == 8
        assert len(lm_scope["mcnemar_pairwise"]) == 6

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == STATISTICAL_TESTS_CSV_COLUMNS
            rows = list(reader)
        assert len(rows) == 6 * (1 + 6)  # 6 scopes * (1 Cochran Q + 6 McNemar rows)

    def test_combined_two_tracks_across_multiple_models(self, tmp_path: Path) -> None:
        run_dirs: list[str] = []
        for idx, (model_name, seed) in enumerate(
            [("model-alpha", 11), ("model-beta", 22), ("model-gamma", 33)]
        ):
            att_dir = _run_track_with_model(
                "attention_smelling2.main",
                "attention_smelling2/configs/smoke.yaml",
                run_id=f"att_m{idx}",
                model_name=model_name,
                seed=seed,
                tmp_path=tmp_path,
            )
            crowd_dir = _run_track_with_model(
                "crowdsmelling.main",
                "crowdsmelling/configs/smoke.yaml",
                run_id=f"crowd_m{idx}",
                model_name=model_name,
                seed=seed,
                tmp_path=tmp_path,
            )
            run_dirs.extend([str(att_dir), str(crowd_dir)])

        out_dir = tmp_path / "stats_multi_model"
        res = subprocess.run(
            [
                sys.executable,
                "-m",
                "shared.stats_cli",
                "--inputs",
                *run_dirs,
                "--axes",
                "by_model",
                "--output-dir",
                str(out_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr

        report = json.loads((out_dir / "statistical_tests.json").read_text(encoding="utf-8"))
        exp1_all = next(
            s for s in report["scopes"] if s["fixed_experiment"] == "EXP1" and s["code_smell"] == "ALL"
        )
        assert exp1_all["alignment"]["aligned_sample_count"] == 24
        assert exp1_all["cochran_q"]["groups"] == ["model-alpha", "model-beta", "model-gamma"]
        assert exp1_all["cochran_q"]["df"] == 2
        assert len(exp1_all["mcnemar_pairwise"]) == 3

    def test_disjoint_models_across_tracks_reports_insufficient_samples_cleanly(self, tmp_path: Path) -> None:
        att_dir = _run_track_with_model(
            "attention_smelling2.main",
            "attention_smelling2/configs/smoke.yaml",
            run_id="only_att",
            model_name="model-only-att",
            seed=1,
            tmp_path=tmp_path,
        )
        crowd_dir = _run_track_with_model(
            "crowdsmelling.main",
            "crowdsmelling/configs/smoke.yaml",
            run_id="only_crowd",
            model_name="model-only-crowd",
            seed=2,
            tmp_path=tmp_path,
        )

        # 1. Full tracks with different models on non-overlapping smells fail cleanly with exit code 2
        out_dir = tmp_path / "stats_disjoint"
        res_err = subprocess.run(
            [
                sys.executable,
                "-m",
                "shared.stats_cli",
                "--inputs",
                str(att_dir),
                str(crowd_dir),
                "--axes",
                "by_model",
                "--output-dir",
                str(out_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert res_err.returncode == 2
        assert "requires at least 2 models" in res_err.stderr

        # 2. On shared smell (long_method) with disjoint sample_ids, exports insufficient_samples cleanly
        from shared.statistical_tests import load_predictions_csv, run_statistical_analysis
        from shared.stats_exporters import export_statistical_artifacts

        att_lm = [p for p in load_predictions_csv(att_dir / "predictions.csv") if p.code_smell == "long_method"]
        crowd_lm = [p for p in load_predictions_csv(crowd_dir / "predictions.csv") if p.code_smell == "long_method"]
        report = run_statistical_analysis(
            [*att_lm, *crowd_lm],
            comparison_axes=["by_model"],
        )
        export_statistical_artifacts(report, out_dir)
        exported = json.loads((out_dir / "statistical_tests.json").read_text(encoding="utf-8"))
        all_exp1 = next(
            s for s in exported["scopes"] if s["fixed_experiment"] == "EXP1" and s["code_smell"] == "ALL"
        )
        assert all_exp1["alignment"]["aligned_sample_count"] == 0
        assert all_exp1["cochran_q"]["status"] == "skipped_insufficient_runs"
        assert all_exp1["mcnemar_pairwise"][0]["status"] == "insufficient_samples"
