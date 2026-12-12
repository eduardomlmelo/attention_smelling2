"""Isolated run directory management and structured log file setup."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from shared import RunDirectoryError, VALID_TRACKS

_RUN_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")


@dataclass(frozen=True)
class RunDirectory:
    """Represents an isolated execution directory and its canonical artifact paths."""

    path: Path
    track: str
    run_id: str

    @property
    def config_path(self) -> Path:
        return self.path / "run_config.yaml"

    @property
    def predictions_path(self) -> Path:
        return self.path / "predictions.csv"

    @property
    def metrics_path(self) -> Path:
        return self.path / "metrics.json"

    @property
    def summary_path(self) -> Path:
        return self.path / "summary_table.csv"

    @property
    def xlsx_path(self) -> Path:
        return self.path / f"{self.run_id}.xlsx"

    @property
    def log_path(self) -> Path:
        return self.path / "run.log"


def create_run_directory(
    output_root: Path | str,
    track: str,
    run_id: str,
    *,
    collision_policy: str = "suffix",
    overwrite: bool = False,
) -> RunDirectory:
    """Create an isolated results/<track>/<run_id>/ directory without silent destructive overwrite."""
    if track not in VALID_TRACKS:
        raise RunDirectoryError(f"Invalid track '{track}'. Expected one of {VALID_TRACKS}.")
    if not run_id or not _RUN_ID_PATTERN.match(run_id):
        raise RunDirectoryError(f"Invalid run_id '{run_id}'. Must match ^[a-zA-Z0-9_-]+$.")
    if collision_policy not in ("suffix", "raise"):
        raise RunDirectoryError(
            f"Invalid collision_policy '{collision_policy}'. Expected 'suffix' or 'raise'."
        )

    track_dir = Path(output_root) / track
    resolved_run_id = run_id
    target_dir = track_dir / resolved_run_id

    if target_dir.exists() and not overwrite:
        if collision_policy == "raise":
            raise RunDirectoryError(
                f"Run directory already exists and overwrite is disabled: {target_dir}"
            )
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        candidate_id = f"{run_id}_{timestamp}"
        candidate_dir = track_dir / candidate_id
        counter = 1
        while candidate_dir.exists():
            candidate_id = f"{run_id}_{timestamp}_{counter}"
            candidate_dir = track_dir / candidate_id
            counter += 1
        resolved_run_id = candidate_id
        target_dir = candidate_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    return RunDirectory(path=target_dir, track=track, run_id=resolved_run_id)


def setup_run_logger(
    log_path: Path | str,
    *,
    logger_name: str = "shared.run",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure an isolated file logger for operational logs separate from result tables."""
    resolved_log = Path(log_path)
    resolved_log.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    for existing in list(logger.handlers):
        existing.close()
        logger.removeHandler(existing)

    handler = logging.FileHandler(resolved_log, encoding="utf-8")
    handler.setLevel(level)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger
