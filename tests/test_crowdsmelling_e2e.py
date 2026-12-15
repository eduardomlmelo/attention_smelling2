"""Offline end-to-end tests for crowdsmelling local CLI and DataPreparation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import requests
import yaml

from shared import validate_run_directory


REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = REPO_ROOT / "crowdsmelling" / "configs" / "smoke.yaml"


def _run_crowd_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "crowdsmelling.main", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )


class TestCrowdsmellingE2E:
    def test_smoke_cli_offline_validates_and_covers_all_smells_and_experiments(
        self,
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        # Ensure zero network calls occur in mock/offline mode
        def _forbid_network(*args, **kwargs):
            raise AssertionError("Network call attempted during offline smoke run!")

        monkeypatch.setattr(requests, "get", _forbid_network)

        result = _run_crowd_cli(
            [
                "--config",
                str(SMOKE_CONFIG),
                "--run-id",
                "crowd_smoke_e2e",
                "--output-root",
                str(tmp_path),
            ]
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"

        run_dir = tmp_path / "crowdsmelling" / "crowd_smoke_e2e"
        summary = validate_run_directory(run_dir)
        assert summary["track"] == "crowdsmelling"
        assert summary["run_id"] == "crowd_smoke_e2e"

        with (run_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        # 4 experiments * 3 smells * 4 smoke samples = 48 predictions
        assert len(rows) == 48
        assert {r["experiment"] for r in rows} == {"EXP1", "EXP2", "EXP3", "EXP4"}
        assert {r["code_smell"] for r in rows} == {"long_method", "god_class", "feature_envy"}
        assert all(r["sample_id"].startswith("crowdsmelling:") for r in rows)
        assert all(r["track"] == "crowdsmelling" for r in rows)
        assert all(r["dataset"] == "Crowdsmelling" for r in rows)

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for exp in ("EXP1", "EXP2", "EXP3", "EXP4"):
            assert "ALL" in metrics["results"][exp]
            for smell in ("long_method", "god_class", "feature_envy"):
                assert smell in metrics["results"][exp]

    def test_sample_ids_are_deterministic_across_runs(self, tmp_path: Path) -> None:
        for run_id in ("run_a", "run_b"):
            res = _run_crowd_cli(
                [
                    "--config",
                    str(SMOKE_CONFIG),
                    "--run-id",
                    run_id,
                    "--output-root",
                    str(tmp_path),
                ]
            )
            assert res.returncode == 0, res.stderr

        with (tmp_path / "crowdsmelling" / "run_a" / "predictions.csv").open("r", encoding="utf-8", newline="") as fa:
            rows_a = list(csv.DictReader(fa))
        with (tmp_path / "crowdsmelling" / "run_b" / "predictions.csv").open("r", encoding="utf-8", newline="") as fb:
            rows_b = list(csv.DictReader(fb))

        pairs_a = [(r["experiment"], r["code_smell"], r["sample_id"], r["expected_label"], r["predicted_label"]) for r in rows_a]
        pairs_b = [(r["experiment"], r["code_smell"], r["sample_id"], r["expected_label"], r["predicted_label"]) for r in rows_b]
        assert pairs_a == pairs_b

    def test_missing_local_dataset_fails_fast_with_clear_guidance(self, tmp_path: Path) -> None:
        cfg_data = yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8"))
        missing_dir = tmp_path / "missing_crowd_dir"
        cfg_data["data"]["raw_path"] = str(missing_dir)
        cfg_data["output_root"] = str(tmp_path / "results")
        bad_cfg = tmp_path / "bad_crowd.yaml"
        bad_cfg.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

        res = _run_crowd_cli(["--config", str(bad_cfg)])
        assert res.returncode != 0
        assert "missing" in res.stderr.lower()
        assert "long_method.csv" in res.stderr

    def test_no_google_colab_dependency_in_crowdsmelling_package(self) -> None:
        crowd_dir = REPO_ROOT / "crowdsmelling"
        for py_file in crowd_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "google.colab" not in content
