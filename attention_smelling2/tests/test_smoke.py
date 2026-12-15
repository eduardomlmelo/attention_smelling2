from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_smoke_run(tmp_path: Path) -> None:
    run_id = "smoke_test"
    att_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(att_root / "main.py"),
        "--config",
        str(att_root / "configs" / "smoke.yaml"),
        "--seed",
        "123",
        "--run-id",
        run_id,
        "--output-root",
        str(tmp_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    output_dir = tmp_path / "attention_smelling2" / run_id
    assert (output_dir / "run.log").is_file()
    assert (output_dir / "run_config.yaml").is_file()
    assert (output_dir / "predictions.csv").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert (output_dir / "summary_table.csv").is_file()
    assert (output_dir / f"{run_id}.xlsx").is_file()

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["seed"] == 123
    assert metrics["telemetry"]["overall"]["total_time_seconds"] >= 0
