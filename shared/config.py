"""Declarative YAML experiment configuration, deterministic seeding, and snapshot persistence."""

from __future__ import annotations

import os
import random
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from shared import ConfigValidationError, SCHEMA_VERSION, VALID_BACKENDS, VALID_TRACKS
from shared.secrets import sanitize_secrets

_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class DataConfig:
    """Dataset source and local raw path configuration."""

    source_url: str | None = None
    raw_path: str | None = None

    def validate(self, *, is_mock: bool) -> None:
        has_url = isinstance(self.source_url, str) and bool(self.source_url.strip())
        has_raw = isinstance(self.raw_path, str) and bool(self.raw_path.strip())
        if is_mock and not has_raw:
            raise ConfigValidationError(
                "Invalid config field 'data.raw_path': required when 'is_mock' is true."
            )
        if not has_url and not has_raw:
            raise ConfigValidationError(
                "Invalid config field 'data': at least one of 'data.raw_path' or 'data.source_url' must be provided."
            )


@dataclass
class LLMConfig:
    """Provider-agnostic LLM configuration."""

    backend: str
    model: str
    endpoint_url: str | None = None
    max_output_tokens: int = 4096
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.backend, str) or self.backend not in VALID_BACKENDS:
            raise ConfigValidationError(
                f"Invalid config field 'llm.backend': expected one of {VALID_BACKENDS}, got {self.backend!r}."
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigValidationError("Invalid config field 'llm.model': must be a non-empty string.")
        if self.backend in ("jev", "local"):
            if not isinstance(self.endpoint_url, str) or not self.endpoint_url.strip():
                raise ConfigValidationError(
                    "Invalid config field 'llm.endpoint_url': required when 'llm.backend' is 'jev' or 'local'."
                )
        if not _is_strict_int(self.max_output_tokens) or self.max_output_tokens <= 0:
            raise ConfigValidationError(
                "Invalid config field 'llm.max_output_tokens': must be a positive integer."
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backend": self.backend,
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.endpoint_url is not None:
            payload["endpoint_url"] = self.endpoint_url
        if self.extra:
            payload.update(self.extra)
        return payload


@dataclass
class ExperimentConfig:
    """Validated declarative configuration for an experiment run."""

    track: str
    dataset: str
    run_id: str
    seed: int
    experiments: list[str]
    code_smells: list[str]
    data: DataConfig
    llm: LLMConfig
    is_mock: bool = False
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    output_root: str = "results"
    schema_version: str = SCHEMA_VERSION
    project_name: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.track, str) or self.track not in VALID_TRACKS:
            raise ConfigValidationError(
                f"Invalid config field 'track': expected one of {VALID_TRACKS}, got {self.track!r}."
            )
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ConfigValidationError("Invalid config field 'dataset': must be a non-empty string.")
        if not isinstance(self.run_id, str) or not _RUN_ID_PATTERN.match(self.run_id):
            raise ConfigValidationError(
                "Invalid config field 'run_id': must match ^[a-zA-Z0-9_-]+$."
            )
        if not _is_strict_int(self.seed) or self.seed < 0:
            raise ConfigValidationError(
                "Invalid config field 'seed': must be an integer >= 0."
            )
        if not isinstance(self.is_mock, bool):
            raise ConfigValidationError("Invalid config field 'is_mock': must be a boolean.")
        if (
            not isinstance(self.experiments, list)
            or not self.experiments
            or not all(isinstance(item, str) and item.strip() for item in self.experiments)
        ):
            raise ConfigValidationError(
                "Invalid config field 'experiments': must be a non-empty list of strings."
            )
        if (
            not isinstance(self.code_smells, list)
            or not self.code_smells
            or not all(isinstance(item, str) and item.strip() for item in self.code_smells)
        ):
            raise ConfigValidationError(
                "Invalid config field 'code_smells': must be a non-empty list of strings."
            )
        if not isinstance(self.hyperparameters, dict):
            raise ConfigValidationError("Invalid config field 'hyperparameters': must be a mapping.")
        if not isinstance(self.output_root, str) or not self.output_root.strip():
            raise ConfigValidationError("Invalid config field 'output_root': must be a non-empty string.")
        if self.project_name is not None and (
            not isinstance(self.project_name, str) or not self.project_name.strip()
        ):
            raise ConfigValidationError("Invalid config field 'project_name': must be a non-empty string or None.")
        if not isinstance(self.extra, dict):
            raise ConfigValidationError("Invalid config field 'extra': must be a mapping.")

        self.data.validate(is_mock=self.is_mock)
        self.llm.validate()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "track": self.track,
            "dataset": self.dataset,
            "run_id": self.run_id,
            "seed": self.seed,
            "is_mock": self.is_mock,
            "experiments": list(self.experiments),
            "code_smells": list(self.code_smells),
            "data": asdict(self.data),
            "llm": self.llm.to_dict(),
            "hyperparameters": dict(self.hyperparameters),
            "output_root": self.output_root,
        }
        if self.project_name is not None:
            payload["project_name"] = self.project_name
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload


def load_config(config_path: Path | str) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Failed to parse YAML configuration '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigValidationError(
            f"Invalid configuration in '{path}': top-level YAML structure must be a mapping."
        )

    required_top = ("track", "dataset", "run_id", "seed", "experiments", "code_smells", "data", "llm")
    for field_name in required_top:
        if field_name not in raw:
            raise ConfigValidationError(f"Missing required config field '{field_name}'.")

    data_raw = raw["data"]
    if not isinstance(data_raw, dict):
        raise ConfigValidationError("Invalid config field 'data': must be a mapping.")
    data_cfg = DataConfig(
        source_url=data_raw.get("source_url"),
        raw_path=data_raw.get("raw_path"),
    )

    llm_raw = raw["llm"]
    if not isinstance(llm_raw, dict):
        raise ConfigValidationError("Invalid config field 'llm': must be a mapping.")
    for llm_req in ("backend", "model"):
        if llm_req not in llm_raw:
            raise ConfigValidationError(f"Missing required config field 'llm.{llm_req}'.")
    known_llm_keys = {"backend", "model", "endpoint_url", "max_output_tokens"}
    extra_llm = {k: v for k, v in llm_raw.items() if k not in known_llm_keys}
    llm_cfg = LLMConfig(
        backend=llm_raw["backend"],
        model=llm_raw["model"],
        endpoint_url=llm_raw.get("endpoint_url"),
        max_output_tokens=llm_raw.get("max_output_tokens", 4096),
        extra=extra_llm,
    )

    extra_raw = raw.get("extra", {})
    if extra_raw is None:
        extra_raw = {}
    if not isinstance(extra_raw, dict):
        raise ConfigValidationError("Invalid config field 'extra': must be a mapping.")

    config = ExperimentConfig(
        track=raw["track"],
        dataset=raw["dataset"],
        run_id=raw["run_id"],
        seed=raw["seed"],
        is_mock=raw.get("is_mock", False),
        experiments=raw["experiments"],
        code_smells=raw["code_smells"],
        data=data_cfg,
        llm=llm_cfg,
        hyperparameters=raw.get("hyperparameters", {}) or {},
        output_root=raw.get("output_root", "results"),
        schema_version=str(raw.get("schema_version", SCHEMA_VERSION)),
        project_name=raw.get("project_name"),
        extra=extra_raw,
    )
    config.validate()
    return config


def apply_seed(seed: int) -> None:
    """Apply deterministic random seeds across Python stdlib and NumPy."""
    if not _is_strict_int(seed) or seed < 0:
        raise ConfigValidationError("Invalid seed: must be an integer >= 0.")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def save_run_config(
    config: ExperimentConfig,
    run_dir: Path | str,
    *,
    filename: str = "run_config.yaml",
) -> Path:
    """Persist a sanitized configuration snapshot with UTC timestamp to run_config.yaml."""
    config.validate()
    target_dir = Path(run_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot = sanitize_secrets(config.to_dict())
    snapshot["created_at"] = datetime.now(timezone.utc).isoformat()

    output_path = target_dir / filename
    output_path.write_text(
        yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_path
