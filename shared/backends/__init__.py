"""Unified LLM backend abstraction, provider adapters, pricing catalog, and telemetry."""

from __future__ import annotations

from shared.backends.base import (
    BackendInvocationError,
    CallTelemetry,
    LLMBackend,
    LLMRequest,
    LLMResponse,
    RawBackendResult,
    TransientHTTPError,
    VALID_RESPONSE_STATUSES,
    sanitize_error_message,
)
from shared.backends.factory import create_backend, create_backend_from_yaml
from shared.backends.gemini_backend import GeminiBackend
from shared.backends.jev_local_backend import JevLocalBackend
from shared.backends.mock_backend import MockBackend, VALID_MOCK_MODES
from shared.backends.openai_backend import OpenAIBackend
from shared.backends.pricing import DEFAULT_PRICING_PATH, ModelPricing, PricingTable
from shared.backends.telemetry import (
    RunTelemetrySnapshot,
    RunTelemetryTracker,
    estimate_tokens,
    resolve_token_usage,
)

__all__ = [
    "VALID_RESPONSE_STATUSES",
    "VALID_MOCK_MODES",
    "DEFAULT_PRICING_PATH",
    "BackendInvocationError",
    "TransientHTTPError",
    "LLMRequest",
    "CallTelemetry",
    "RawBackendResult",
    "LLMResponse",
    "LLMBackend",
    "OpenAIBackend",
    "GeminiBackend",
    "JevLocalBackend",
    "MockBackend",
    "ModelPricing",
    "PricingTable",
    "RunTelemetrySnapshot",
    "RunTelemetryTracker",
    "estimate_tokens",
    "resolve_token_usage",
    "sanitize_error_message",
    "create_backend",
    "create_backend_from_yaml",
]
