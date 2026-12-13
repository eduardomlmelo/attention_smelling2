"""Core LLM backend contract, request/response schemas, HTTP retry helper, and automatic telemetry."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import requests

from shared import BackendConfigError, BackendError, VALID_BACKENDS
from shared.backends.pricing import PricingTable, ZERO_COST_PROVIDERS
from shared.backends.telemetry import RunTelemetryTracker, resolve_token_usage
from shared.secrets import REDACTED_VALUE, sanitize_secrets

VALID_RESPONSE_STATUSES: tuple[str, ...] = ("ok", "empty", "api_error")
TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

_BEARER_PATTERN = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)
_QUERY_KEY_PATTERN = re.compile(r"([?&](?:key|api_key|token)=)[^&\s\"']+", re.IGNORECASE)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_bool_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def sanitize_error_message(message: str, secrets: tuple[str, ...] = ()) -> str:
    """Redact known secrets, bearer tokens, and key query params from error strings."""
    cleaned = str(message)
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, REDACTED_VALUE)
    cleaned = _BEARER_PATTERN.sub(rf"\1{REDACTED_VALUE}", cleaned)
    cleaned = _QUERY_KEY_PATTERN.sub(rf"\1{REDACTED_VALUE}", cleaned)
    return cleaned


class BackendInvocationError(BackendError):
    """Raised internally by a backend when provider invocation fails."""


class TransientHTTPError(BackendInvocationError):
    """Raised on transient HTTP status codes eligible for retry."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class LLMRequest:
    """Normalized generation request accepted by every LLMBackend implementation."""

    user_prompt: str | None = None
    system_prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    response_format: dict[str, Any] | None = None
    timeout_seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.messages is not None:
            if not isinstance(self.messages, list) or not self.messages:
                raise BackendConfigError("Field 'messages' must be a non-empty list of mappings.")
            for idx, msg in enumerate(self.messages):
                if not isinstance(msg, Mapping):
                    raise BackendConfigError(f"Message at index {idx} must be a mapping.")
                role = msg.get("role")
                content = msg.get("content")
                if not isinstance(role, str) or not role.strip():
                    raise BackendConfigError(
                        f"Message at index {idx} must have a non-empty string 'role'."
                    )
                if not isinstance(content, str):
                    raise BackendConfigError(
                        f"Message at index {idx} must have a string 'content'."
                    )
            if not any(msg["content"].strip() for msg in self.messages):
                raise BackendConfigError("At least one message must contain non-empty content.")
        else:
            if not isinstance(self.user_prompt, str) or not self.user_prompt.strip():
                raise BackendConfigError(
                    "Field 'user_prompt' must be a non-empty string when 'messages' is not set."
                )

        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise BackendConfigError("Field 'system_prompt' must be a string or None.")

        if self.temperature is not None:
            if not _is_non_bool_number(self.temperature) or float(self.temperature) < 0.0:
                raise BackendConfigError("Field 'temperature' must be a number >= 0.0 or None.")

        if self.top_p is not None:
            if not _is_non_bool_number(self.top_p) or not (0.0 < float(self.top_p) <= 1.0):
                raise BackendConfigError("Field 'top_p' must be a number in (0.0, 1.0] or None.")

        if self.max_output_tokens is not None:
            if not _is_strict_int(self.max_output_tokens) or self.max_output_tokens <= 0:
                raise BackendConfigError(
                    "Field 'max_output_tokens' must be a positive integer or None."
                )

        if self.response_format is not None and not isinstance(self.response_format, dict):
            raise BackendConfigError("Field 'response_format' must be a mapping or None.")

        if self.timeout_seconds is not None:
            if not _is_non_bool_number(self.timeout_seconds) or float(self.timeout_seconds) <= 0.0:
                raise BackendConfigError("Field 'timeout_seconds' must be a number > 0.0 or None.")

        if not isinstance(self.extra, dict):
            raise BackendConfigError("Field 'extra' must be a mapping.")

    def to_messages(self) -> list[dict[str, str]]:
        """Normalize request prompts into an ordered list of chat message dicts."""
        if self.messages is not None:
            normalized = [
                {"role": str(msg["role"]).strip(), "content": str(msg["content"])}
                for msg in self.messages
            ]
            if self.system_prompt and not any(m["role"] == "system" for m in normalized):
                return [{"role": "system", "content": self.system_prompt}, *normalized]
            return normalized

        result: list[dict[str, str]] = []
        if self.system_prompt is not None and self.system_prompt.strip():
            result.append({"role": "system", "content": self.system_prompt})
        result.append({"role": "user", "content": self.user_prompt or ""})
        return result

    def input_text(self) -> str:
        """Return concatenated textual input for deterministic fallback token estimation."""
        return "\n".join(msg["content"] for msg in self.to_messages() if msg["content"])


@dataclass(frozen=True)
class CallTelemetry:
    """Atomic per-call telemetry compatible with shared.schemas.InstancePrediction."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    tokens_estimated: bool
    cost_usd: float | None
    latency_seconds: float

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            val = getattr(self, name)
            if not _is_strict_int(val) or val < 0:
                raise BackendConfigError(f"Telemetry field '{name}' must be an integer >= 0.")
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise BackendConfigError(
                "Telemetry invariant violated: 'total_tokens' must equal 'input_tokens + output_tokens'."
            )
        if not isinstance(self.tokens_estimated, bool):
            raise BackendConfigError("Telemetry field 'tokens_estimated' must be a boolean.")
        if self.cost_usd is not None:
            if not _is_non_bool_number(self.cost_usd) or float(self.cost_usd) < 0.0:
                raise BackendConfigError("Telemetry field 'cost_usd' must be >= 0.0 or None.")
        if not _is_non_bool_number(self.latency_seconds) or float(self.latency_seconds) < 0.0:
            raise BackendConfigError("Telemetry field 'latency_seconds' must be >= 0.0.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "tokens_estimated": self.tokens_estimated,
            "cost_usd": self.cost_usd,
            "latency_seconds": self.latency_seconds,
        }


@dataclass(frozen=True)
class RawBackendResult:
    """Internal result returned by provider subclasses to LLMBackend.generate()."""

    text: str
    model: str
    native_input_tokens: int | None = None
    native_output_tokens: int | None = None
    native_total_tokens: int | None = None
    raw_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Unified public response returned by LLMBackend.generate()."""

    text: str
    provider: str
    model: str
    status: str
    telemetry: CallTelemetry
    error_message: str | None = None
    raw_payload: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.provider not in VALID_BACKENDS:
            raise BackendConfigError(
                f"Response field 'provider' must be one of {VALID_BACKENDS}, got {self.provider!r}."
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise BackendConfigError("Response field 'model' must be a non-empty string.")
        if self.status not in VALID_RESPONSE_STATUSES:
            raise BackendConfigError(
                f"Response field 'status' must be one of {VALID_RESPONSE_STATUSES}, got {self.status!r}."
            )
        if not isinstance(self.text, str):
            raise BackendConfigError("Response field 'text' must be a string.")
        if not isinstance(self.telemetry, CallTelemetry):
            raise BackendConfigError("Response field 'telemetry' must be a CallTelemetry instance.")
        self.telemetry.validate()

        if self.status == "api_error":
            if not isinstance(self.error_message, str) or not self.error_message.strip():
                raise BackendConfigError(
                    "Response field 'error_message' must be non-empty when status == 'api_error'."
                )
            if self.text != "":
                raise BackendConfigError(
                    "Response field 'text' must be empty when status == 'api_error'."
                )
        else:
            if self.error_message is not None:
                raise BackendConfigError(
                    "Response field 'error_message' must be None when status != 'api_error'."
                )
            if self.status == "empty" and self.text != "":
                raise BackendConfigError(
                    "Response field 'text' must be empty when status == 'empty'."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "telemetry": self.telemetry.to_dict(),
            "error_message": self.error_message,
            "raw_payload": self.raw_payload,
        }


def post_json_with_retries(
    session: requests.Session,
    *,
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_seconds: float,
    max_retries: int = 2,
    retry_backoff_seconds: float = 1.0,
    sleep_fn: Callable[[float], None] | None = None,
    secrets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Execute a JSON POST request with bounded retries for transient network/HTTP errors."""
    sleeper = sleep_fn or time.sleep
    attempts = max(0, max_retries) + 1
    last_error: Exception | None = None

    for attempt in range(attempts):
        try:
            response = session.post(
                url,
                headers=dict(headers),
                json=dict(payload),
                timeout=timeout_seconds,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            if attempt < attempts - 1:
                sleeper(retry_backoff_seconds * (2**attempt))
                continue
            raise BackendInvocationError(
                sanitize_error_message(
                    f"Network error calling endpoint '{url}': {exc}",
                    secrets=secrets,
                )
            ) from exc
        except requests.RequestException as exc:
            raise BackendInvocationError(
                sanitize_error_message(
                    f"HTTP request error calling endpoint '{url}': {exc}",
                    secrets=secrets,
                )
            ) from exc

        status_code = getattr(response, "status_code", 200)
        if status_code in TRANSIENT_HTTP_STATUS_CODES:
            body_preview = sanitize_error_message(
                (getattr(response, "text", "") or "")[:300],
                secrets=secrets,
            )
            err = TransientHTTPError(
                status_code,
                f"HTTP {status_code} from '{url}': {body_preview}",
            )
            last_error = err
            if attempt < attempts - 1:
                sleeper(retry_backoff_seconds * (2**attempt))
                continue
            raise err

        if status_code >= 400:
            body_preview = sanitize_error_message(
                (getattr(response, "text", "") or "")[:300],
                secrets=secrets,
            )
            raise BackendInvocationError(f"HTTP {status_code} from '{url}': {body_preview}")

        try:
            parsed = response.json()
        except ValueError as exc:
            raise BackendInvocationError(
                f"Invalid JSON response from '{url}': {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise BackendInvocationError(
                f"Unexpected non-object JSON payload from '{url}': {type(parsed).__name__}"
            )
        return parsed

    raise BackendInvocationError(
        sanitize_error_message(
            f"Exhausted retries calling '{url}': {last_error}",
            secrets=secrets,
        )
    )


class LLMBackend(ABC):
    """Abstract base contract for all interchangeable LLM backends with automatic telemetry."""

    provider: str = ""

    def __init__(
        self,
        *,
        model: str,
        default_max_output_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        pricing_table: PricingTable | None = None,
        telemetry_tracker: RunTelemetryTracker | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if self.provider not in VALID_BACKENDS:
            raise BackendConfigError(
                f"Invalid backend provider {self.provider!r}; expected one of {VALID_BACKENDS}."
            )
        if not isinstance(model, str) or not model.strip():
            raise BackendConfigError("Field 'model' must be a non-empty string.")
        if not _is_strict_int(default_max_output_tokens) or default_max_output_tokens <= 0:
            raise BackendConfigError("Field 'default_max_output_tokens' must be an integer > 0.")
        if not _is_non_bool_number(timeout_seconds) or float(timeout_seconds) <= 0.0:
            raise BackendConfigError("Field 'timeout_seconds' must be a number > 0.0.")
        if not _is_strict_int(max_retries) or max_retries < 0:
            raise BackendConfigError("Field 'max_retries' must be an integer >= 0.")
        if not _is_non_bool_number(retry_backoff_seconds) or float(retry_backoff_seconds) < 0.0:
            raise BackendConfigError("Field 'retry_backoff_seconds' must be a number >= 0.0.")

        self.model = model.strip()
        self.default_max_output_tokens = default_max_output_tokens
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max_retries
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.pricing_table = pricing_table or PricingTable.load_default()
        self.telemetry_tracker = telemetry_tracker
        self._clock = clock or time.perf_counter
        self._sleep_fn = sleep_fn or time.sleep

    def get_type(self) -> str:
        """Return the canonical backend provider identifier."""
        return self.provider

    def _secrets_to_redact(self) -> tuple[str, ...]:
        """Subclasses may override to expose sensitive tokens for error-message redaction."""
        return ()

    def generate(self, request: LLMRequest | str) -> LLMResponse:
        """Invoke the configured LLM backend and attach automatic token, cost, and latency telemetry."""
        normalized_request = (
            LLMRequest(user_prompt=request) if isinstance(request, str) else request
        )
        if not isinstance(normalized_request, LLMRequest):
            raise BackendConfigError(
                f"Expected LLMRequest or str, got {type(request).__name__}."
            )
        normalized_request.validate()

        start_time = self._clock()
        try:
            raw_result = self._invoke(normalized_request)
            latency_seconds = round(max(0.0, float(self._clock() - start_time)), 9)

            raw_text = raw_result.text if isinstance(raw_result.text, str) else ""
            if raw_text.strip():
                status = "ok"
                final_text = raw_text
            else:
                status = "empty"
                final_text = ""

            effective_model = (
                raw_result.model.strip()
                if isinstance(raw_result.model, str) and raw_result.model.strip()
                else self.model
            )

            in_tokens, out_tokens, total_tokens, tokens_estimated = resolve_token_usage(
                input_text=normalized_request.input_text(),
                output_text=final_text,
                native_input_tokens=raw_result.native_input_tokens,
                native_output_tokens=raw_result.native_output_tokens,
                native_total_tokens=raw_result.native_total_tokens,
            )

            cost_usd = self.pricing_table.calculate_cost(
                provider=self.provider,
                model=effective_model,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
            )

            sanitized_payload = (
                sanitize_secrets(raw_result.raw_payload)
                if raw_result.raw_payload is not None
                else None
            )

            response = LLMResponse(
                text=final_text,
                provider=self.provider,
                model=effective_model,
                status=status,
                telemetry=CallTelemetry(
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                    total_tokens=total_tokens,
                    tokens_estimated=tokens_estimated,
                    cost_usd=cost_usd,
                    latency_seconds=latency_seconds,
                ),
                error_message=None,
                raw_payload=sanitized_payload,
            )
        except Exception as exc:
            latency_seconds = round(max(0.0, float(self._clock() - start_time)), 9)
            error_cost = 0.0 if self.provider in ZERO_COST_PROVIDERS else None
            sanitized_msg = sanitize_error_message(
                str(exc) or exc.__class__.__name__,
                secrets=self._secrets_to_redact(),
            )
            response = LLMResponse(
                text="",
                provider=self.provider,
                model=self.model,
                status="api_error",
                telemetry=CallTelemetry(
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    tokens_estimated=False,
                    cost_usd=error_cost,
                    latency_seconds=latency_seconds,
                ),
                error_message=sanitized_msg,
                raw_payload=None,
            )

        if self.telemetry_tracker is not None:
            self.telemetry_tracker.record(response)

        return response

    @abstractmethod
    def _invoke(self, request: LLMRequest) -> RawBackendResult:
        """Provider-specific execution hook returning RawBackendResult."""
