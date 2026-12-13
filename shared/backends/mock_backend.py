"""Offline deterministic Mock LLM backend for zero-cost smoke runs and automated tests."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Callable, Sequence

from shared import BackendConfigError
from shared.backends.base import (
    BackendInvocationError,
    LLMBackend,
    LLMRequest,
    RawBackendResult,
)
from shared.backends.pricing import PricingTable
from shared.backends.telemetry import RunTelemetryTracker, estimate_tokens

VALID_MOCK_MODES: tuple[str, ...] = ("deterministic", "empty", "parse_error", "api_error")


class MockBackend(LLMBackend):
    """Offline, zero-cost, deterministic LLM backend."""

    provider = "mock"

    def __init__(
        self,
        *,
        model: str = "mock-llm",
        seed: int = 42,
        mock_response: str | None = None,
        mock_responses: Sequence[str] | None = None,
        mock_mode: str = "deterministic",
        mock_omit_usage: bool = False,
        mock_latency_seconds: float = 0.0,
        default_max_output_tokens: int = 4096,
        pricing_table: PricingTable | None = None,
        telemetry_tracker: RunTelemetryTracker | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            default_max_output_tokens=default_max_output_tokens,
            timeout_seconds=10.0,
            max_retries=0,
            retry_backoff_seconds=0.0,
            pricing_table=pricing_table,
            telemetry_tracker=telemetry_tracker,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise BackendConfigError("Field 'seed' for MockBackend must be an integer >= 0.")
        if mock_mode not in VALID_MOCK_MODES:
            raise BackendConfigError(
                f"Invalid 'mock_mode' {mock_mode!r}; expected one of {VALID_MOCK_MODES}."
            )
        if mock_responses is not None and not isinstance(mock_responses, (list, tuple)):
            raise BackendConfigError("Field 'mock_responses' must be a sequence of strings.")
        if mock_latency_seconds < 0.0:
            raise BackendConfigError("Field 'mock_latency_seconds' must be >= 0.0.")

        self.seed = seed
        self.mock_response = mock_response
        self.mock_responses = list(mock_responses) if mock_responses is not None else None
        self.mock_mode = mock_mode
        self.mock_omit_usage = bool(mock_omit_usage)
        self.mock_latency_seconds = float(mock_latency_seconds)
        self._rng = random.Random(seed)
        self._call_index = 0

    def _next_deterministic_text(self, input_text: str) -> str:
        digest = hashlib.sha256(f"{self.seed}:{self._call_index}:{input_text}".encode("utf-8")).digest()
        label = "True" if (digest[0] % 2 == 0) else "False"
        # Advance internal RNG deterministically as well for stateful reproducibility.
        self._rng.random()
        return json.dumps({"classification": label})

    def _invoke(self, request: LLMRequest) -> RawBackendResult:
        if self.mock_latency_seconds > 0.0:
            self._sleep_fn(self.mock_latency_seconds)

        mode = str(request.extra.get("mock_mode", self.mock_mode))
        if mode not in VALID_MOCK_MODES:
            raise BackendConfigError(
                f"Invalid 'mock_mode' {mode!r}; expected one of {VALID_MOCK_MODES}."
            )

        self._call_index += 1
        if mode == "api_error":
            raise BackendInvocationError("Simulated mock API error.")

        input_text = request.input_text()
        if mode == "empty":
            text = ""
        elif mode == "parse_error":
            text = "MALFORMED_RESPONSE: unable to determine classification"
        elif "mock_response" in request.extra:
            text = str(request.extra["mock_response"])
        elif self.mock_response is not None:
            text = self.mock_response
        elif self.mock_responses:
            text = str(self.mock_responses[(self._call_index - 1) % len(self.mock_responses)])
        else:
            text = self._next_deterministic_text(input_text)

        omit_usage = bool(request.extra.get("mock_omit_usage", self.mock_omit_usage))
        if omit_usage:
            native_in = None
            native_out = None
            native_total = None
        else:
            native_in = estimate_tokens(input_text)
            native_out = estimate_tokens(text)
            native_total = native_in + native_out

        return RawBackendResult(
            text=text,
            model=self.model,
            native_input_tokens=native_in,
            native_output_tokens=native_out,
            native_total_tokens=native_total,
            raw_payload={
                "mock": True,
                "mode": mode,
                "seed": self.seed,
                "call_index": self._call_index,
            },
        )
