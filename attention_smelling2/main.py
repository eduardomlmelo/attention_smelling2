"""Canonical CLI entrypoint for the attention_smelling2 (DACOSx) experimental track."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from attention_smelling2.DataPreparation import prepare_dacosx_samples  # noqa: E402
from attention_smelling2.Experiments import run_experiments  # noqa: E402
from shared.experiment_runner import build_track_arg_parser, execute_track_cli  # noqa: E402

_DEFAULT_CONFIG = "attention_smelling2/configs/config.yaml"
_DESCRIPTION = "Execute reproducible DACOSx code smell detection experiments (attention_smelling2)."


def build_arg_parser():
    return build_track_arg_parser(
        track="attention_smelling2",
        default_config=_DEFAULT_CONFIG,
        description=_DESCRIPTION,
    )


def main(argv: Sequence[str] | None = None) -> int:
    return execute_track_cli(
        track="attention_smelling2",
        default_config=_DEFAULT_CONFIG,
        description=_DESCRIPTION,
        repo_root=_REPO_ROOT,
        prepare_samples_fn=prepare_dacosx_samples,
        run_experiments_fn=run_experiments,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
