"""Factory functions to instantiate interchangeable LLM backends from YAML or config objects."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import requests

from shared import BackendConfigError, VALID_BACKENDS
from shared.backends.base import LLMBackend
from shared.backends.gemini_backend import GeminiBackend
from shared.backends.jev_local_backend import JevLocalBackend
from shared.backends.mock_backend import MockBackend
from shared.backends.openai_backend import OpenAIBackend
from shared.backends.pricing import PricingTable
from shared.backends.telemetry import RunTelemetryTracker
from shared.config import ExperimentConfig, LLMConfig, load_config
from shared.secrets import resolve_provider_secrets


def _extract_common_transport_kwargs(extra: Mapping[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if "timeout_seconds" in extra and extra["timeout_seconds"] is not None:
        kwargs["timeout_seconds"] = float(extra["timeout_seconds"])
    if "max_retries" in extra and extra["max_retries"] is not None:
        val = extra["max_retries"]
        if isinstance(val, bool) or not isinstance(val, int):
            raise BackendConfigError("Config field 'llm.max_retries' must be an integer >= 0.")
        kwargs["max_retries"] = val
    if "retry_backoff_seconds" in extra and extra["retry_backoff_seconds"] is not None:
        kwargs["retry_backoff_seconds"] = float(extra["retry_backoff_seconds"])
    return kwargs


def create_backend(
    config: ExperimentConfig | LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    pricing_table: PricingTable | None = None,
    telemetry_tracker: RunTelemetryTracker | None = None,
    session: requests.Session | None = None,
    seed: int | None = None,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> LLMBackend:
    """Instantiate an LLMBackend implementation from an ExperimentConfig or LLMConfig."""
    if isinstance(config, ExperimentConfig):
        llm_cfg = config.llm
        effective_seed = config.seed if seed is None else seed
    elif isinstance(config, LLMConfig):
        llm_cfg = config
        effective_seed = 42 if seed is None else seed
    else:
        raise BackendConfigError(
            f"Expected ExperimentConfig or LLMConfig, got {type(config).__name__}."
        )

    backend_name = (llm_cfg.backend or "").strip().lower() if isinstance(llm_cfg.backend, str) else ""
    if backend_name not in VALID_BACKENDS:
        raise BackendConfigError(
            f"Unsupported LLM backend {llm_cfg.backend!r}; expected one of {VALID_BACKENDS}."
        )
    if not isinstance(llm_cfg.model, str) or not llm_cfg.model.strip():
        raise BackendConfigError("Invalid config field 'llm.model': must be a non-empty string.")
    if (
        isinstance(llm_cfg.max_output_tokens, bool)
        or not isinstance(llm_cfg.max_output_tokens, int)
        or llm_cfg.max_output_tokens <= 0
    ):
        raise BackendConfigError(
            "Invalid config field 'llm.max_output_tokens': must be a positive integer."
        )

    extra = llm_cfg.extra or {}
    if pricing_table is not None:
        resolved_pricing = pricing_table
    elif extra.get("pricing_path"):
        resolved_pricing = PricingTable.from_yaml(extra["pricing_path"])
    else:
        resolved_pricing = PricingTable.load_default()

    secrets = resolve_provider_secrets(
        backend_name,
        endpoint_url=llm_cfg.endpoint_url,
        env=env,
    )

    transport_kwargs = _extract_common_transport_kwargs(extra)

    if backend_name == "mock":
        return MockBackend(
            model=llm_cfg.model,
            seed=effective_seed,
            mock_response=extra.get("mock_response"),
            mock_responses=extra.get("mock_responses"),
            mock_mode=extra.get("mock_mode", "deterministic"),
            mock_omit_usage=bool(extra.get("mock_omit_usage", False)),
            mock_latency_seconds=float(extra.get("mock_latency_seconds", 0.0)),
            default_max_output_tokens=llm_cfg.max_output_tokens,
            pricing_table=resolved_pricing,
            telemetry_tracker=telemetry_tracker,
            clock=clock,
            sleep_fn=sleep_fn,
        )

    if backend_name == "openai":
        return OpenAIBackend(
            api_key=secrets["api_key"] or "",
            model=llm_cfg.model,
            endpoint_url=llm_cfg.endpoint_url,
            default_max_output_tokens=llm_cfg.max_output_tokens,
            pricing_table=resolved_pricing,
            telemetry_tracker=telemetry_tracker,
            session=session,
            clock=clock,
            sleep_fn=sleep_fn,
            **transport_kwargs,
        )

    if backend_name == "gemini":
        return GeminiBackend(
            api_key=secrets["api_key"] or "",
            model=llm_cfg.model,
            endpoint_url=llm_cfg.endpoint_url,
            default_max_output_tokens=llm_cfg.max_output_tokens,
            pricing_table=resolved_pricing,
            telemetry_tracker=telemetry_tracker,
            session=session,
            clock=clock,
            sleep_fn=sleep_fn,
            **transport_kwargs,
        )

    # backend_name in ("jev", "local")
    return JevLocalBackend(
        endpoint_url=secrets["endpoint_url"] or "",
        model=llm_cfg.model,
        provider_name=backend_name,
        endpoint_path=extra.get("endpoint_path"),
        api_token=secrets.get("api_token"),
        default_max_output_tokens=llm_cfg.max_output_tokens,
        pricing_table=resolved_pricing,
        telemetry_tracker=telemetry_tracker,
        session=session,
        clock=clock,
        sleep_fn=sleep_fn,
        **transport_kwargs,
    )


def create_backend_from_yaml(
    config_path: Path | str,
    *,
    env: Mapping[str, str] | None = None,
    pricing_table: PricingTable | None = None,
    telemetry_tracker: RunTelemetryTracker | None = None,
    session: requests.Session | None = None,
    clock: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> LLMBackend:
    """Load an ExperimentConfig YAML file and instantiate its configured LLMBackend."""
    exp_config = load_config(config_path)
    return create_backend(
        exp_config,
        env=env,
        pricing_table=pricing_table,
        telemetry_tracker=telemetry_tracker,
        session=session,
        clock=clock,
        sleep_fn=sleep_fn,
    )
