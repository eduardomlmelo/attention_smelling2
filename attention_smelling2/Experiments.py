"""Experiment runner for DACOSx (attention_smelling2) using shared infrastructure."""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

from attention_smelling2.ExperimentsUtil import gen_context
from shared.backends.base import LLMBackend
from shared.config import ExperimentConfig
from shared.experiment_runner import run_experiment_suite
from shared.samples import PreparedSample
from shared.schemas import InstancePrediction


def run_experiments(
    *,
    samples_by_smell: Mapping[str, Sequence[PreparedSample]],
    backend: LLMBackend,
    config: ExperimentConfig,
    logger: logging.Logger | None = None,
) -> tuple[list[InstancePrediction], dict[str, float]]:
    """Run configured experiments across prepared DACOSx samples using shared LLMBackend."""
    return run_experiment_suite(
        samples_by_smell=samples_by_smell,
        backend=backend,
        config=config,
        context_fn=gen_context,
        logger=logger,
    )
