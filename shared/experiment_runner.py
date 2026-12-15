"""Shared experiment execution loop for attention_smelling2 and crowdsmelling."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from shared import SharedFoundationError
from shared.backends import create_backend
from shared.backends.base import LLMBackend, LLMRequest, LLMResponse
from shared.config import ExperimentConfig, apply_seed, load_config, save_run_config
from shared.exporters import export_run_artifacts, validate_run_directory
from shared.metrics import build_metrics_report
from shared.parser import build_instance_prediction, parse_llm_response
from shared.run_manager import create_run_directory, setup_run_logger
from shared.samples import PreparedSample
from shared.schemas import InstancePrediction
from shared.secrets import load_env_file

_EXP4_EXTRA_KEYS: tuple[str, ...] = (
    "frequency_penalty",
    "presence_penalty",
    "reasoning_effort",
    "verbosity",
    "logprobs",
)


def format_sample_user_prompt(sample: PreparedSample, experiment: str) -> str:
    """Format the code excerpt (and metrics for EXP3/EXP4) for a single sample."""
    if experiment == "EXP1":
        return sample.source_code

    prompt = f"\n*** SOURCE CODE: BEGIN ***\n{sample.source_code}\n*** SOURCE CODE: END ***\n"
    if experiment in ("EXP3", "EXP4") and sample.metrics:
        metrics_lines = "\n".join(f"{k} = {v}" for k, v in sample.metrics.items())
        prompt += f"\n*** METRICS: BEGIN ***\n{metrics_lines}\n*** METRICS: END ***\n"
    return prompt


def build_llm_request(
    *,
    sample: PreparedSample,
    experiment: str,
    config: ExperimentConfig,
    context_fn: Callable[[str, str], str],
    default_exp4_hyperparameters: Mapping[str, Any] | None = None,
) -> LLMRequest:
    """Build a normalized LLMRequest for a PreparedSample and experiment."""
    system_prompt = context_fn(experiment, sample.code_smell)
    user_prompt = format_sample_user_prompt(sample, experiment)

    temperature: float | None = None
    top_p: float | None = None
    response_format: dict[str, Any] | None = {"type": "json_object"} if experiment != "EXP1" else None
    extra: dict[str, Any] = {}

    if experiment == "EXP4":
        hp: dict[str, Any] = dict(default_exp4_hyperparameters or {})
        hp.update(config.hyperparameters or {})
        if hp.get("temperature") is not None:
            temperature = float(hp["temperature"])
        if hp.get("top_p") is not None:
            top_p = float(hp["top_p"])
        for key in _EXP4_EXTRA_KEYS:
            if key in hp and hp[key] is not None:
                extra[key] = hp[key]

    return LLMRequest(
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=config.llm.max_output_tokens,
        response_format=response_format,
        extra=extra,
    )


def _prediction_with_exp1_verdict(
    sample: PreparedSample,
    experiment: str,
    model: str,
    response: LLMResponse,
    verdict: str,
) -> InstancePrediction:
    pred = build_instance_prediction(
        sample_id=sample.sample_id,
        track=sample.track,
        dataset=sample.dataset,
        experiment=experiment,
        code_smell=sample.code_smell,
        model=model,
        code=sample.source_code,
        expected_label=sample.expected_label,
        raw_response=verdict,
    )
    tel = response.telemetry
    return InstancePrediction(
        sample_id=pred.sample_id,
        track=pred.track,
        dataset=pred.dataset,
        experiment=pred.experiment,
        code_smell=pred.code_smell,
        model=pred.model,
        code=pred.code,
        expected_label=pred.expected_label,
        predicted_label=pred.predicted_label,
        is_correct=pred.is_correct,
        parse_status=pred.parse_status,
        raw_response=response.text,
        input_tokens=tel.input_tokens,
        output_tokens=tel.output_tokens,
        total_tokens=tel.total_tokens,
        tokens_estimated=tel.tokens_estimated,
        cost_usd=tel.cost_usd,
        latency_seconds=tel.latency_seconds,
    )


def normalize_experiment_response(
    *,
    sample: PreparedSample,
    experiment: str,
    model: str,
    response: LLMResponse,
) -> InstancePrediction:
    """Normalize an LLMResponse into InstancePrediction, handling EXP1 mention-based prose."""
    parsed = parse_llm_response(response)
    if experiment == "EXP1" and response.status == "ok" and parsed.parse_status == "parse_error":
        text_lower = response.text.lower().strip()
        smell_phrase = sample.code_smell.replace("_", " ").lower()
        if text_lower.startswith("no,") or text_lower.startswith("no i did not"):
            return _prediction_with_exp1_verdict(sample, experiment, model, response, "0")
        if text_lower.startswith("yes"):
            verdict = "1" if smell_phrase in text_lower else "0"
            return _prediction_with_exp1_verdict(sample, experiment, model, response, verdict)

    return build_instance_prediction(
        sample_id=sample.sample_id,
        track=sample.track,
        dataset=sample.dataset,
        experiment=experiment,
        code_smell=sample.code_smell,
        model=model,
        code=sample.source_code,
        expected_label=sample.expected_label,
        llm_response=response,
    )


def run_experiment_suite(
    *,
    samples_by_smell: Mapping[str, Sequence[PreparedSample]],
    backend: LLMBackend,
    config: ExperimentConfig,
    context_fn: Callable[[str, str], str],
    logger: logging.Logger | None = None,
    default_exp4_hyperparameters: Mapping[str, Any] | None = None,
) -> tuple[list[InstancePrediction], dict[str, float]]:
    """Run configured experiments across prepared samples and return predictions + per-experiment wall time."""
    predictions: list[InstancePrediction] = []
    experiment_wall_clock: dict[str, float] = {}

    for exp in config.experiments:
        exp_start = time.monotonic()
        if logger:
            logger.info("Starting %s (%d code smells)", exp, len(samples_by_smell))

        for samples in samples_by_smell.values():
            for sample in samples:
                req = build_llm_request(
                    sample=sample,
                    experiment=exp,
                    config=config,
                    context_fn=context_fn,
                    default_exp4_hyperparameters=default_exp4_hyperparameters,
                )
                response = backend.generate(req)
                predictions.append(
                    normalize_experiment_response(
                        sample=sample,
                        experiment=exp,
                        model=config.llm.model,
                        response=response,
                    )
                )

        experiment_wall_clock[exp] = max(0.0, time.monotonic() - exp_start)
        if logger:
            logger.info("Completed %s in %.4fs", exp, experiment_wall_clock[exp])

    return predictions, experiment_wall_clock


def build_track_arg_parser(
    *,
    track: str,
    default_config: str,
    description: str,
) -> argparse.ArgumentParser:
    """Build standard CLI argument parser shared by attention_smelling2 and crowdsmelling."""
    parser = argparse.ArgumentParser(prog=f"python -m {track}.main", description=description)
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to canonical YAML experiment configuration.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override deterministic random seed from config.",
    )
    parser.add_argument(
        "--run-id",
        "--run_id",
        dest="run_id",
        type=str,
        default=None,
        help="Override run_id from config.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override output_root directory from config.",
    )
    parser.add_argument(
        "--download-dataset",
        action="store_true",
        help="Allow downloading dataset CSVs from configured source_url when missing (non-mock only).",
    )
    return parser


def execute_track_cli(
    *,
    track: str,
    default_config: str,
    description: str,
    repo_root: Path,
    prepare_samples_fn: Callable[..., Mapping[str, Sequence[PreparedSample]]],
    run_experiments_fn: Callable[..., tuple[list[InstancePrediction], dict[str, float]]],
    argv: Sequence[str] | None = None,
) -> int:
    """Execute the full canonical CLI pipeline for a single experimental track."""
    import sys

    parser = build_track_arg_parser(
        track=track,
        default_config=default_config,
        description=description,
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    load_env_file(repo_root / ".env")

    try:
        config = load_config(args.config)
        if config.track != track:
            raise ValueError(
                f"Config track mismatch: expected '{track}', got '{config.track}'."
            )
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        if args.run_id is not None:
            config = replace(config, run_id=args.run_id)
        if args.output_root is not None:
            config = replace(config, output_root=args.output_root)
        config.validate()

        apply_seed(config.seed)
        run_dir = create_run_directory(
            output_root=config.output_root,
            track=config.track,
            run_id=config.run_id,
        )
        logger = setup_run_logger(run_dir.log_path, logger_name=f"{track}.{run_dir.run_id}")
        try:
            logger.info("Initialized run_dir=%s (seed=%s, mock=%s)", run_dir.path, config.seed, config.is_mock)
            save_run_config(config, run_dir.path)

            samples_by_smell = prepare_samples_fn(
                config,
                download_dataset=args.download_dataset,
                logger=logger,
            )
            backend = create_backend(config)

            overall_start = time.monotonic()
            predictions, exp_wall_clock = run_experiments_fn(
                samples_by_smell=samples_by_smell,
                backend=backend,
                config=config,
                logger=logger,
            )
            overall_wall_clock = max(0.0, time.monotonic() - overall_start)

            report = build_metrics_report(
                predictions,
                run_id=run_dir.run_id,
                track=config.track,
                dataset=config.dataset,
                backend=config.llm.backend,
                model=config.llm.model,
                seed=config.seed,
                is_mock=config.is_mock,
                overall_wall_clock_seconds=overall_wall_clock,
                experiment_wall_clock_seconds=exp_wall_clock,
            )
            artifacts = export_run_artifacts(
                run_dir=run_dir,
                predictions=predictions,
                report=report,
            )
            validation = validate_run_directory(run_dir)
            logger.info(
                "Run completed and validated: predictions=%d, summary_rows=%d",
                validation["prediction_count"],
                validation["summary_rows"],
            )
        finally:
            for handler in list(logger.handlers):
                handler.flush()
                handler.close()
                logger.removeHandler(handler)
    except (SharedFoundationError, FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(f"{track} run complete: {run_dir.path}")
    print(f"  predictions.csv : {artifacts['predictions_csv']}")
    print(f"  metrics.json    : {artifacts['metrics_json']}")
    print(f"  summary_table   : {artifacts['summary_csv']}")
    print(f"  workbook (.xlsx): {artifacts['xlsx']}")
    return 0
