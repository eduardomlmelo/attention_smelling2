"""Offline end-to-end tests for attention_smelling2 (DACOSx) CLI and DataPreparation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from shared import validate_run_directory


REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = REPO_ROOT / "attention_smelling2" / "configs" / "smoke.yaml"


def _run_att_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "attention_smelling2.main", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )


class TestAttentionSmelling2E2E:
    def test_smoke_cli_offline_validates_and_covers_all_smells_and_experiments(self, tmp_path: Path) -> None:
        result = _run_att_cli(
            [
                "--config",
                str(SMOKE_CONFIG),
                "--run-id",
                "att_smoke_e2e",
                "--output-root",
                str(tmp_path),
            ]
        )
        assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"

        run_dir = tmp_path / "attention_smelling2" / "att_smoke_e2e"
        summary = validate_run_directory(run_dir)
        assert summary["track"] == "attention_smelling2"
        assert summary["run_id"] == "att_smoke_e2e"

        with (run_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        # 4 experiments * 3 smells * 4 smoke samples = 48 predictions
        assert len(rows) == 48
        assert {r["experiment"] for r in rows} == {"EXP1", "EXP2", "EXP3", "EXP4"}
        assert {r["code_smell"] for r in rows} == {
            "long_method",
            "long_parameter_list",
            "multifaceted_abstraction",
        }
        assert all(r["sample_id"].startswith("dacosx:") for r in rows)
        assert all(r["track"] == "attention_smelling2" for r in rows)
        assert all(r["dataset"] == "DACOSx" for r in rows)

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for exp in ("EXP1", "EXP2", "EXP3", "EXP4"):
            assert "ALL" in metrics["results"][exp]
            for smell in ("long_method", "long_parameter_list", "multifaceted_abstraction"):
                assert smell in metrics["results"][exp]

    def test_sample_ids_are_deterministic_across_runs(self, tmp_path: Path) -> None:
        for run_id in ("run_a", "run_b"):
            res = _run_att_cli(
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

        with (tmp_path / "attention_smelling2" / "run_a" / "predictions.csv").open("r", encoding="utf-8", newline="") as fa:
            rows_a = list(csv.DictReader(fa))
        with (tmp_path / "attention_smelling2" / "run_b" / "predictions.csv").open("r", encoding="utf-8", newline="") as fb:
            rows_b = list(csv.DictReader(fb))

        pairs_a = [(r["experiment"], r["code_smell"], r["sample_id"], r["expected_label"], r["predicted_label"]) for r in rows_a]
        pairs_b = [(r["experiment"], r["code_smell"], r["sample_id"], r["expected_label"], r["predicted_label"]) for r in rows_b]
        assert pairs_a == pairs_b

    def test_missing_local_dataset_fails_fast_with_clear_diagnostic(self, tmp_path: Path) -> None:
        cfg_data = yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8"))
        cfg_data["data"]["raw_path"] = str(tmp_path / "missing_dacosx.csv")
        cfg_data["output_root"] = str(tmp_path / "results")
        bad_cfg = tmp_path / "bad_att.yaml"
        bad_cfg.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

        res = _run_att_cli(["--config", str(bad_cfg)])
        assert res.returncode != 0
        assert "not found" in res.stderr.lower()
        assert "missing_dacosx.csv" in res.stderr
