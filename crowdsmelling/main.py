"""Canonical local CLI entrypoint for the crowdsmelling experimental track."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from crowdsmelling.data_preparation import prepare_crowdsmelling_samples  # noqa: E402
from crowdsmelling.experiments import run_experiments  # noqa: E402
from shared.experiment_runner import build_track_arg_parser, execute_track_cli  # noqa: E402

_DEFAULT_CONFIG = "crowdsmelling/configs/config.yaml"
_DESCRIPTION = "Execute reproducible Crowdsmelling code smell detection experiments locally."


def build_arg_parser():
    return build_track_arg_parser(
        track="crowdsmelling",
        default_config=_DEFAULT_CONFIG,
        description=_DESCRIPTION,
    )


def main(argv: Sequence[str] | None = None) -> int:
    return execute_track_cli(
        track="crowdsmelling",
        default_config=_DEFAULT_CONFIG,
        description=_DESCRIPTION,
        repo_root=_REPO_ROOT,
        prepare_samples_fn=prepare_crowdsmelling_samples,
        run_experiments_fn=run_experiments,
        argv=argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
