"""Deterministic token estimation, usage resolution, and run-level telemetry tracking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from shared import SchemaValidationError
from shared.schemas import TelemetrySummary

if TYPE_CHECKING:
    from shared.backends.base import LLMResponse


def _is_valid_native_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def estimate_tokens(text: str) -> int:
    """Deterministic offline token estimator (~4 characters per token, 0 for whitespace/empty)."""
    if not isinstance(text, str):
        raise TypeError("Text passed to estimate_tokens must be a string.")
    if not text.strip():
        return 0
    return max(1, math.ceil(len(text) / 4))


def resolve_token_usage(
    *,
    input_text: str,
    output_text: str,
    native_input_tokens: int | None = None,
    native_output_tokens: int | None = None,
    native_total_tokens: int | None = None,
) -> tuple[int, int, int, bool]:
    """
    Resolve input, output, and total token counts prioritizing provider-native metrics.

    Returns ``(input_tokens, output_tokens, total_tokens, tokens_estimated)``.
    When either input or output count is missing/invalid, the deterministic estimator fills
    the missing component(s), sets ``total_tokens = input_tokens + output_tokens``, and
    flags ``tokens_estimated = True``.
    """
    has_native_in = _is_valid_native_count(native_input_tokens)
    has_native_out = _is_valid_native_count(native_output_tokens)
    has_native_total = _is_valid_native_count(native_total_tokens)

    if has_native_in and has_native_out:
        in_tokens = int(native_input_tokens)  # type: ignore[arg-type]
        out_tokens = int(native_output_tokens)  # type: ignore[arg-type]
        return in_tokens, out_tokens, in_tokens + out_tokens, False

    in_tokens = (
        int(native_input_tokens)  # type: ignore[arg-type]
        if has_native_in
        else estimate_tokens(input_text)
    )
    out_tokens = (
        int(native_output_tokens)  # type: ignore[arg-type]
        if has_native_out
        else estimate_tokens(output_text)
    )

    # If provider gave only total_tokens and one side, we can infer the other only if consistent
    # and non-negative; otherwise fallback estimate is safer and explicitly marked estimated.
    if has_native_total and has_native_in and not has_native_out:
        diff = int(native_total_tokens) - in_tokens  # type: ignore[arg-type]
        if diff >= 0 and (output_text.strip() != "" or diff == 0):
            out_tokens = diff
    elif has_native_total and has_native_out and not has_native_in:
        diff = int(native_total_tokens) - out_tokens  # type: ignore[arg-type]
        if diff >= 0 and (input_text.strip() != "" or diff == 0):
            in_tokens = diff

    return in_tokens, out_tokens, in_tokens + out_tokens, True


@dataclass(frozen=True)
class RunTelemetrySnapshot:
    """Aggregated telemetry snapshot across all calls in a run."""

    total_calls: int
    successful_calls: int
    failed_calls: int
    estimated_calls: int
    unpriced_calls: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    tokens_estimated: bool
    cost_usd: float
    total_time_seconds: float
    avg_latency_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "successful_calls": self.successful_calls,
            "failed_calls": self.failed_calls,
            "estimated_calls": self.estimated_calls,
            "unpriced_calls": self.unpriced_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_usd": self.cost_usd,
            "total_time_seconds": self.total_time_seconds,
            "avg_latency_seconds": self.avg_latency_seconds,
        }


class RunTelemetryTracker:
    """Tracks per-call telemetry and total elapsed wall-clock run time."""

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.perf_counter
        self._start_time: float | None = self._clock()
        self._end_time: float | None = None
        self._total_calls: int = 0
        self._successful_calls: int = 0
        self._failed_calls: int = 0
        self._estimated_calls: int = 0
        self._unpriced_calls: int = 0
        self._input_tokens: int = 0
        self._output_tokens: int = 0
        self._total_tokens: int = 0
        self._cost_usd: float = 0.0
        self._latency_sum: float = 0.0

    def __enter__(self) -> RunTelemetryTracker:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.finish()

    def start(self) -> None:
        """Reset/start the run elapsed-time clock."""
        self._start_time = self._clock()
        self._end_time = None

    def finish(self) -> None:
        """Stop the run elapsed-time clock."""
        if self._start_time is None:
            self._start_time = self._clock()
        self._end_time = self._clock()

    def record(self, response: LLMResponse) -> None:
        """Accumulate telemetry from a single LLMResponse."""
        tel = response.telemetry
        self._total_calls += 1
        if response.status == "api_error":
            self._failed_calls += 1
        else:
            self._successful_calls += 1

        if tel.tokens_estimated:
            self._estimated_calls += 1

        self._input_tokens += tel.input_tokens
        self._output_tokens += tel.output_tokens
        self._total_tokens += tel.total_tokens

        if tel.cost_usd is None:
            self._unpriced_calls += 1
        else:
            self._cost_usd += float(tel.cost_usd)

        self._latency_sum += float(tel.latency_seconds)

    def _elapsed_seconds(self) -> float:
        if self._start_time is None:
            return 0.0
        end = self._end_time if self._end_time is not None else self._clock()
        return max(0.0, float(end - self._start_time))

    def snapshot(self) -> RunTelemetrySnapshot:
        """Return an immutable snapshot of current run-level telemetry."""
        avg_latency: float | None = None
        if self._total_calls > 0:
            avg_latency = round(self._latency_sum / self._total_calls, 9)
        return RunTelemetrySnapshot(
            total_calls=self._total_calls,
            successful_calls=self._successful_calls,
            failed_calls=self._failed_calls,
            estimated_calls=self._estimated_calls,
            unpriced_calls=self._unpriced_calls,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self._total_tokens,
            tokens_estimated=self._estimated_calls > 0,
            cost_usd=round(self._cost_usd, 12),
            total_time_seconds=round(self._elapsed_seconds(), 9),
            avg_latency_seconds=avg_latency,
        )

    def to_telemetry_summary(self) -> TelemetrySummary:
        """Convert the run telemetry snapshot into the canonical shared.schemas.TelemetrySummary."""
        snap = self.snapshot()
        try:
            return TelemetrySummary(
                input_tokens=snap.input_tokens,
                output_tokens=snap.output_tokens,
                total_tokens=snap.total_tokens,
                estimated_calls=snap.estimated_calls,
                cost_usd=snap.cost_usd,
                total_time_seconds=snap.total_time_seconds,
                avg_latency_seconds=snap.avg_latency_seconds,
            )
        except SchemaValidationError:
            raise
