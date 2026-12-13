"""Shared pytest fixtures for the shared experiment foundation tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
import requests
import yaml


@pytest.fixture
def valid_att2_config_dict(tmp_path: Path) -> dict[str, Any]:
    """Return a valid configuration dictionary for attention_smelling2 (DACOSx)."""
    return {
        "schema_version": "1.0.0",
        "track": "attention_smelling2",
        "dataset": "dacosx",
        "run_id": "att2_smoke_test",
        "seed": 42,
        "is_mock": True,
        "experiments": ["EXP1", "EXP2", "EXP3"],
        "code_smells": [
            "Long Method",
            "Long Parameter List",
            "Multifaceted Abstraction",
        ],
        "data": {
            "source_url": "https://example.com/dacosx.csv",
            "raw_path": "data/raw/MasterDataset.csv",
        },
        "llm": {
            "backend": "mock",
            "model": "mock-gpt-4o",
            "max_output_tokens": 4096,
        },
        "hyperparameters": {
            "temperature": 0.0,
        },
        "output_root": str(tmp_path / "results"),
    }


@pytest.fixture
def valid_crowd_config_dict(tmp_path: Path) -> dict[str, Any]:
    """Return a valid configuration dictionary for crowdsmelling."""
    return {
        "schema_version": "1.0.0",
        "track": "crowdsmelling",
        "dataset": "crowdsmelling",
        "run_id": "crowd_smoke_test",
        "seed": 42,
        "is_mock": True,
        "experiments": ["EXP1", "EXP2", "EXP3"],
        "code_smells": [
            "Long Method",
            "God Class",
            "Feature Envy",
        ],
        "data": {
            "raw_path": "data/raw/crowdsmelling.csv",
        },
        "llm": {
            "backend": "mock",
            "model": "mock-gemini",
            "max_output_tokens": 2048,
        },
        "hyperparameters": {
            "temperature": 0.0,
        },
        "output_root": str(tmp_path / "results"),
    }


@pytest.fixture
def write_yaml_config(tmp_path: Path):
    """Helper fixture to persist a config dict to a temporary YAML file."""

    def _write(data: dict[str, Any], filename: str = "config.yaml") -> Path:
        path = tmp_path / filename
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    return _write


@pytest.fixture
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear provider environment variables to ensure isolated secret tests."""
    for var in ("AS_OPENAI_API_TOKEN", "GEMINI_API_KEY", "JEV_API_URL", "JEV_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)


def _build_track_predictions(
    track: str,
    dataset: str,
    model: str,
    smells: list[str],
) -> list[dict[str, Any]]:
    """Build synthetic paired predictions covering ok, parse_error, empty, and api_error."""
    records: list[dict[str, Any]] = []
    experiments = ["EXP1", "EXP2", "EXP3"]

    sample_templates = [
        (
            "001",
            'public void alpha() {\n    int a = 1, b = 2;\n    System.out.println("ok, \\"test\\"");\n}',
            1,
        ),
        (
            "002",
            "public class Beta {\n    public int getValue() { return 42; }\n}",
            0,
        ),
    ]

    for smell in smells:
        smell_prefix = "".join(part[0] for part in smell.split()).upper()
        for exp_idx, exp in enumerate(experiments):
            for suffix, code, expected in sample_templates:
                sample_id = f"{smell_prefix}_{suffix}"
                # Introduce varied statuses cleanly on specific cells
                if exp == "EXP2" and suffix == "001" and smell == smells[0]:
                    parse_status = "parse_error"
                    predicted = None
                    is_correct = None
                    raw_response = 'Ambiguous output, maybe?\nLine 2 with "quotes" and, commas'
                elif exp == "EXP3" and suffix == "002" and smell == smells[0]:
                    parse_status = "empty"
                    predicted = None
                    is_correct = None
                    raw_response = ""
                elif exp == "EXP2" and suffix == "002" and smell == smells[-1]:
                    parse_status = "api_error"
                    predicted = None
                    is_correct = None
                    raw_response = "TimeoutError: Request timed out after 120s"
                else:
                    parse_status = "ok"
                    predicted = expected if (exp_idx != 0 or suffix == "001") else 1 - expected
                    is_correct = int(predicted == expected)
                    raw_response = (
                        f"Answer: {'YES' if predicted == 1 else 'NO'}\n"
                        f"Explanation: evaluated {smell} for {sample_id}."
                    )

                records.append(
                    {
                        "sample_id": sample_id,
                        "track": track,
                        "dataset": dataset,
                        "experiment": exp,
                        "code_smell": smell,
                        "model": model,
                        "code": code,
                        "expected_label": expected,
                        "predicted_label": predicted,
                        "is_correct": is_correct,
                        "parse_status": parse_status,
                        "raw_response": raw_response,
                        "input_tokens": 120 + exp_idx * 15,
                        "output_tokens": 12 + exp_idx * 3,
                        "total_tokens": 132 + exp_idx * 18,
                        "tokens_estimated": exp == "EXP3",
                        "cost_usd": 0.0012 if parse_status != "api_error" else 0.0,
                        "latency_seconds": 0.45 + exp_idx * 0.1,
                    }
                )
    return records


@pytest.fixture
def sample_att2_prediction_dicts() -> list[dict[str, Any]]:
    """Synthetic predictions for attention_smelling2 (DACOSx)."""
    return _build_track_predictions(
        track="attention_smelling2",
        dataset="dacosx",
        model="gpt-4o",
        smells=["Long Method", "Long Parameter List", "Multifaceted Abstraction"],
    )


@pytest.fixture
def sample_crowd_prediction_dicts() -> list[dict[str, Any]]:
    """Synthetic predictions for crowdsmelling."""
    return _build_track_predictions(
        track="crowdsmelling",
        dataset="crowdsmelling",
        model="gemini-3.1-pro-preview",
        smells=["Long Method", "God Class", "Feature Envy"],
    )


def build_sample_metrics_report_dict(
    track: str,
    dataset: str,
    run_id: str,
    backend: str,
    model: str,
    smells: list[str],
    is_mock: bool = True,
) -> dict[str, Any]:
    """Build a synthetic MetricsReport dictionary matching artifacts-contract.md."""
    experiments = ["EXP1", "EXP2", "EXP3"]
    results: dict[str, dict[str, Any]] = {}
    by_experiment: dict[str, Any] = {}
    by_experiment_smell: dict[str, dict[str, Any]] = {}

    total_in = 0
    total_out = 0
    total_cost = 0.0
    total_time = 0.0
    total_est = 0

    for exp_idx, exp in enumerate(experiments):
        results[exp] = {}
        by_experiment_smell[exp] = {}
        exp_in = 0
        exp_out = 0
        exp_cost = 0.0
        exp_time = 0.0
        exp_est = 0

        for smell_idx, smell in enumerate(smells):
            err = 1 if (exp == "EXP2" and smell_idx in (0, len(smells) - 1)) or (exp == "EXP3" and smell_idx == 0) else 0
            valid = 2 - err
            results[exp][smell] = {
                "accuracy": 1.0 if valid == 2 else 0.5,
                "precision": 1.0,
                "recall": 1.0 if valid == 2 else 0.5,
                "f1_score": 1.0 if valid == 2 else 0.6667,
                "auc_score": 1.0 if valid == 2 else None,
                "tp": 1,
                "fp": 0,
                "tn": 1 if valid == 2 else 0,
                "fn": 0 if valid == 2 else 1,
                "total_samples": 2,
                "valid_samples": valid,
                "error_samples": err,
            }
            s_in = 240 + exp_idx * 30
            s_out = 24 + exp_idx * 6
            s_cost = round(0.0024 + exp_idx * 0.0005, 6)
            s_time = round(0.9 + exp_idx * 0.2, 4)
            s_est = 2 if exp == "EXP3" else 0
            by_experiment_smell[exp][smell] = {
                "input_tokens": s_in,
                "output_tokens": s_out,
                "total_tokens": s_in + s_out,
                "estimated_calls": s_est,
                "cost_usd": s_cost,
                "total_time_seconds": s_time,
                "avg_latency_seconds": round(s_time / 2, 4),
            }
            exp_in += s_in
            exp_out += s_out
            exp_cost += s_cost
            exp_time += s_time
            exp_est += s_est

        total_err = sum(results[exp][s]["error_samples"] for s in smells)
        total_val = sum(results[exp][s]["valid_samples"] for s in smells)
        results[exp]["ALL"] = {
            "accuracy": round(total_val / (len(smells) * 2), 4),
            "precision": 1.0,
            "recall": round(total_val / (len(smells) * 2), 4),
            "f1_score": 0.9,
            "auc_score": 0.9,
            "tp": len(smells),
            "fp": 0,
            "tn": max(0, total_val - len(smells)),
            "fn": total_err,
            "total_samples": len(smells) * 2,
            "valid_samples": total_val,
            "error_samples": total_err,
        }
        by_experiment[exp] = {
            "input_tokens": exp_in,
            "output_tokens": exp_out,
            "total_tokens": exp_in + exp_out,
            "estimated_calls": exp_est,
            "cost_usd": round(exp_cost, 6),
            "total_time_seconds": round(exp_time, 4),
            "avg_latency_seconds": round(exp_time / (len(smells) * 2), 4),
        }
        total_in += exp_in
        total_out += exp_out
        total_cost += exp_cost
        total_time += exp_time
        total_est += exp_est

    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "track": track,
        "dataset": dataset,
        "backend": backend,
        "model": model,
        "seed": 42,
        "is_mock": is_mock,
        "created_at": "2026-12-12T14:30:00+00:00",
        "results": results,
        "telemetry": {
            "overall": {
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_in + total_out,
                "estimated_calls": total_est,
                "cost_usd": round(total_cost, 6),
                "total_time_seconds": round(total_time, 4),
                "avg_latency_seconds": round(total_time / (len(experiments) * len(smells) * 2), 4),
            },
            "by_experiment": by_experiment,
            "by_experiment_smell": by_experiment_smell,
        },
    }


class FakeHTTPResponse:
    """Minimal offline requests.Response stand-in for deterministic backend testing."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        text: str = "",
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self._json_error = json_error

    def json(self) -> Any:
        if self._json_error is not None:
            raise self._json_error
        return self._json_data


class FakeHTTPSession(requests.Session):
    """Offline requests.Session stub capturing outbound calls and replaying queued outcomes."""

    def __init__(self, handler: Callable[[str, dict[str, Any], dict[str, Any], float], Any]) -> None:
        super().__init__()
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def post(  # type: ignore[override]
        self,
        url: str,
        data: Any = None,
        json: Any = None,
        **kwargs: Any,
    ) -> FakeHTTPResponse:
        headers = dict(kwargs.get("headers") or {})
        timeout = kwargs.get("timeout")
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )
        outcome = self._handler(url, headers, json, timeout)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def make_fake_session():
    """Factory fixture to build a FakeHTTPSession from a response list or callable handler."""

    def _factory(outcomes: list[Any] | Callable[[str, dict[str, Any], dict[str, Any], float], Any]) -> FakeHTTPSession:
        if callable(outcomes):
            return FakeHTTPSession(outcomes)
        queue = list(outcomes)

        def _seq_handler(url: str, headers: dict[str, Any], payload: dict[str, Any], timeout: float) -> Any:
            if not queue:
                raise AssertionError("FakeHTTPSession received more calls than queued outcomes.")
            return queue.pop(0)

        return FakeHTTPSession(_seq_handler)

    return _factory


@pytest.fixture
def write_pricing_yaml(tmp_path: Path):
    """Helper fixture to write a custom pricing YAML file to a temporary path."""

    def _write(data: dict[str, Any], filename: str = "custom_pricing.yaml") -> Path:
        path = tmp_path / filename
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    return _write
