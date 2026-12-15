"""Offline automated parity tests verifying identical output schemas across both tracks."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import openpyxl
import yaml

from shared import (
    PREDICTIONS_COLUMNS,
    SUMMARY_COLUMNS,
    load_config,
    validate_run_directory,
)
from shared.exporters import _assert_no_unredacted_secrets


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_track(module: str, config_rel: str, run_id: str, output_root: Path) -> Path:
    cmd = [
        sys.executable,
        "-m",
        module,
        "--config",
        str(REPO_ROOT / config_rel),
        "--run-id",
        run_id,
        "--output-root",
        str(output_root),
    ]
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"{module} failed:\nstderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    track_name = module.split(".")[0]
    return output_root / track_name / run_id


class TestTracksSchemaParity:
    def test_smoke_parity_across_all_five_canonical_artifacts(self, tmp_path: Path) -> None:
        att_dir = _run_track(
            "attention_smelling2.main",
            "attention_smelling2/configs/smoke.yaml",
            "parity_att",
            tmp_path,
        )
        crowd_dir = _run_track(
            "crowdsmelling.main",
            "crowdsmelling/configs/smoke.yaml",
            "parity_crowd",
            tmp_path,
        )

        att_summary = validate_run_directory(att_dir)
        crowd_summary = validate_run_directory(crowd_dir)
        assert att_summary["track"] == "attention_smelling2"
        assert crowd_summary["track"] == "crowdsmelling"

        # 1. run_config.yaml parity & secret hygiene
        att_cfg = load_config(att_dir / "run_config.yaml")
        crowd_cfg = load_config(crowd_dir / "run_config.yaml")
        assert att_cfg.experiments == crowd_cfg.experiments
        att_raw_cfg = yaml.safe_load((att_dir / "run_config.yaml").read_text(encoding="utf-8"))
        crowd_raw_cfg = yaml.safe_load((crowd_dir / "run_config.yaml").read_text(encoding="utf-8"))
        _assert_no_unredacted_secrets(att_raw_cfg)
        _assert_no_unredacted_secrets(crowd_raw_cfg)
        assert set(att_raw_cfg.keys()) == set(crowd_raw_cfg.keys())

        # 2. predictions.csv header & disjoint sample_ids
        with (att_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fa:
            att_reader = csv.DictReader(fa)
            att_rows = list(att_reader)
            assert tuple(att_reader.fieldnames or ()) == PREDICTIONS_COLUMNS

        with (crowd_dir / "predictions.csv").open("r", encoding="utf-8", newline="") as fb:
            crowd_reader = csv.DictReader(fb)
            crowd_rows = list(crowd_reader)
            assert tuple(crowd_reader.fieldnames or ()) == PREDICTIONS_COLUMNS

        att_ids = {r["sample_id"] for r in att_rows}
        crowd_ids = {r["sample_id"] for r in crowd_rows}
        assert att_ids.isdisjoint(crowd_ids), "sample_ids must never collide across DACOSx and Crowdsmelling!"

        # 3. metrics.json top-level & telemetry parity
        att_metrics = json.loads((att_dir / "metrics.json").read_text(encoding="utf-8"))
        crowd_metrics = json.loads((crowd_dir / "metrics.json").read_text(encoding="utf-8"))
        assert set(att_metrics.keys()) == set(crowd_metrics.keys())
        assert set(att_metrics["telemetry"].keys()) == {"overall", "by_experiment", "by_experiment_smell"}
        assert set(crowd_metrics["telemetry"].keys()) == {"overall", "by_experiment", "by_experiment_smell"}

        for exp in ("EXP1", "EXP2", "EXP3", "EXP4"):
            assert set(att_metrics["results"][exp]["ALL"].keys()) == set(
                crowd_metrics["results"][exp]["ALL"].keys()
            )
            assert set(att_metrics["telemetry"]["by_experiment"][exp].keys()) == set(
                crowd_metrics["telemetry"]["by_experiment"][exp].keys()
            )

        # 4. summary_table.csv header parity
        with (att_dir / "summary_table.csv").open("r", encoding="utf-8", newline="") as fa:
            assert tuple(csv.DictReader(fa).fieldnames or ()) == SUMMARY_COLUMNS
        with (crowd_dir / "summary_table.csv").open("r", encoding="utf-8", newline="") as fb:
            assert tuple(csv.DictReader(fb).fieldnames or ()) == SUMMARY_COLUMNS

        # 5. Excel workbook tabs & summary/telemetry headers parity
        wb_att = openpyxl.load_workbook(att_dir / "parity_att.xlsx", read_only=True)
        wb_crowd = openpyxl.load_workbook(crowd_dir / "parity_crowd.xlsx", read_only=True)
        try:
            assert "Resumo_Metricas" in wb_att.sheetnames and "Resumo_Metricas" in wb_crowd.sheetnames
            assert "Custos_e_Tempo" in wb_att.sheetnames and "Custos_e_Tempo" in wb_crowd.sheetnames
            assert next(wb_att["Resumo_Metricas"].iter_rows(min_row=1, max_row=1, values_only=True)) == next(
                wb_crowd["Resumo_Metricas"].iter_rows(min_row=1, max_row=1, values_only=True)
            )
            assert next(wb_att["Custos_e_Tempo"].iter_rows(min_row=1, max_row=1, values_only=True)) == next(
                wb_crowd["Custos_e_Tempo"].iter_rows(min_row=1, max_row=1, values_only=True)
            )
        finally:
            wb_att.close()
            wb_crowd.close()

    def test_no_legacy_colab_or_llm_backends_remain_in_active_tracks(self) -> None:
        assert not (REPO_ROOT / "attention_smelling2" / "llm_backends").exists()
        assert not (REPO_ROOT / "crowdsmelling" / "sbes25_attentionsmelling_experiment.py").exists()

        for pkg in ("attention_smelling2", "crowdsmelling"):
            for py_file in (REPO_ROOT / pkg).rglob("*.py"):
                text = py_file.read_text(encoding="utf-8")
                assert "google.colab" not in text, f"google.colab reference in {py_file}"
                assert "llm_backends" not in text, f"llm_backends reference in {py_file}"
