"""OpenAI (GPT) LLM backend implementation over Chat Completions HTTP API."""

from __future__ import annotations

from typing import Any, Callable

import requests

from shared import BackendConfigError
from shared.backends.base import (
    BackendInvocationError,
    LLMBackend,
    LLMRequest,
    RawBackendResult,
    post_json_with_retries,
)
from shared.backends.pricing import PricingTable
from shared.backends.telemetry import RunTelemetryTracker
from shared.secrets import sanitize_secrets

DEFAULT_OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"


def _extract_openai_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = [
                        str(item.get("text", ""))
                        for item in content
                        if isinstance(item, dict) and item.get("text") is not None
                    ]
                    return "".join(parts)
            if isinstance(first.get("text"), str):
                return first["text"]
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    return ""


def _parse_int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


class OpenAIBackend(LLMBackend):
    """Unified OpenAI Chat Completions backend."""

    provider = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        endpoint_url: str | None = None,
        default_max_output_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        pricing_table: PricingTable | None = None,
        telemetry_tracker: RunTelemetryTracker | None = None,
        session: requests.Session | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise BackendConfigError("OpenAIBackend requires a non-empty 'api_key'.")
        super().__init__(
            model=model,
            default_max_output_tokens=default_max_output_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
            pricing_table=pricing_table,
            telemetry_tracker=telemetry_tracker,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        self._api_key = api_key.strip()
        self.endpoint_url = (endpoint_url or DEFAULT_OPENAI_ENDPOINT).strip()
        self._session = session or requests.Session()

    def _secrets_to_redact(self) -> tuple[str, ...]:
        return (self._api_key,)

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": request.to_messages(),
            "max_completion_tokens": request.max_output_tokens or self.default_max_output_tokens,
        }
        if request.temperature is not None:
            payload["temperature"] = float(request.temperature)
        if request.top_p is not None:
            payload["top_p"] = float(request.top_p)
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        return payload

    def _invoke(self, request: LLMRequest) -> RawBackendResult:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "attention-smelling/2.0",
        }
        payload = self._build_payload(request)
        timeout = request.timeout_seconds or self.timeout_seconds

        data = post_json_with_retries(
            self._session,
            url=self.endpoint_url,
            headers=headers,
            payload=payload,
            timeout_seconds=timeout,
            max_retries=self.max_retries,
            retry_backoff_seconds=self.retry_backoff_seconds,
            sleep_fn=self._sleep_fn,
            secrets=self._secrets_to_redact(),
        )

        if "error" in data and data["error"] and "choices" not in data:
            raise BackendInvocationError(
                f"OpenAI API error payload: {sanitize_secrets(data['error'])}"
            )

        text = _extract_openai_text(data)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        native_in = _parse_int_or_none(usage.get("prompt_tokens", usage.get("input_tokens")))
        native_out = _parse_int_or_none(usage.get("completion_tokens", usage.get("output_tokens")))
        native_total = _parse_int_or_none(usage.get("total_tokens"))

        effective_model = (
            str(data["model"]).strip()
            if isinstance(data.get("model"), str) and data["model"].strip()
            else self.model
        )
        return RawBackendResult(
            text=text,
            model=effective_model,
            native_input_tokens=native_in,
            native_output_tokens=native_out,
            native_total_tokens=native_total,
            raw_payload=data,
        )
