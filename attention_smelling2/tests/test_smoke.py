import subprocess
import json
import os

def test_smoke_run():
    run_id = "smoke_test"

    cmd = [
        "python", "main.py",
        "--config", "configs/smoke.yaml",
        "--seed", "123",
        "--run_id", run_id
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    # 1. Processo terminou com sucesso
    assert result.returncode == 0, result.stderr

    output_dir = os.path.join("results", run_id)

    # 2. Arquivos essenciais
    assert os.path.isfile(os.path.join(output_dir, "train.log"))
    assert os.path.isfile(os.path.join(output_dir, "metrics.json"))

    # 3. Verifica métricas
    with open(os.path.join(output_dir, "metrics.json")) as f:
        metrics = json.load(f)

    assert metrics["seed"] == 123
    assert metrics["total_time_seconds"] >= 0
