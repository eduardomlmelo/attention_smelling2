"""Experiment runner for Crowdsmelling using shared backends and canonical parser."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from crowdsmelling.prompts import gen_context
from shared.backends.base import LLMBackend
from shared.config import ExperimentConfig
from shared.experiment_runner import run_experiment_suite
from shared.samples import PreparedSample
from shared.schemas import InstancePrediction

DEFAULT_CROWD_EXP4_HYPERPARAMETERS: dict[str, Any] = {
    "temperature": 0.3,
    "top_p": 0.9,
    "frequency_penalty": 0.5,
    "presence_penalty": 0.2,
}


def run_experiments(
    *,
    samples_by_smell: Mapping[str, Sequence[PreparedSample]],
    backend: LLMBackend,
    config: ExperimentConfig,
    logger: logging.Logger | None = None,
) -> tuple[list[InstancePrediction], dict[str, float]]:
    """Run configured experiments across prepared Crowdsmelling samples using shared LLMBackend."""
    return run_experiment_suite(
        samples_by_smell=samples_by_smell,
        backend=backend,
        config=config,
        context_fn=gen_context,
        logger=logger,
        default_exp4_hyperparameters=DEFAULT_CROWD_EXP4_HYPERPARAMETERS,
    )
