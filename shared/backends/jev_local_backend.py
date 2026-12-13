"""Jev / local HTTP server LLM backend supporting Chat Completions and Responses APIs."""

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

DEFAULT_LOCAL_ENDPOINT_PATH = "/v1/chat/completions"


def _resolve_target_url(endpoint_url: str, endpoint_path: str | None) -> str:
    base = endpoint_url.strip().rstrip("/")
    if endpoint_path is not None:
        cleaned_path = endpoint_path.strip()
        if not cleaned_path:
            return base
        return f"{base}/{cleaned_path.lstrip('/')}"
    if base.endswith(("/v1/chat/completions", "/chat/completions", "/v1/responses", "/responses")):
        return base
    return f"{base}{DEFAULT_LOCAL_ENDPOINT_PATH}"


def _extract_local_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
            if isinstance(first.get("text"), str):
                return first["text"]

    if isinstance(data.get("output_text"), str):
        return data["output_text"]

    output = data.get("output")
    if isinstance(output, list) and output:
        chunks: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chunks.append(part["text"])
            elif isinstance(item.get("text"), str):
                chunks.append(item["text"])
        if chunks:
            return "".join(chunks)

    if isinstance(data.get("response"), str):
        return data["response"]
    return ""


def _parse_int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


class JevLocalBackend(LLMBackend):
    """Configurable local/private HTTP server backend (Jev, LM Studio, vLLM, Ollama)."""

    provider = "jev"

    def __init__(
        self,
        *,
        endpoint_url: str,
        model: str,
        provider_name: str = "jev",
        endpoint_path: str | None = None,
        api_token: str | None = None,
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
        if provider_name not in ("jev", "local"):
            raise BackendConfigError(
                f"JevLocalBackend 'provider_name' must be 'jev' or 'local', got {provider_name!r}."
            )
        if not isinstance(endpoint_url, str) or not endpoint_url.strip():
            raise BackendConfigError("JevLocalBackend requires a non-empty 'endpoint_url'.")
        self.provider = provider_name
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
        self.endpoint_url = endpoint_url.strip()
        self.endpoint_path = endpoint_path
        self.target_url = _resolve_target_url(self.endpoint_url, endpoint_path)
        self._api_token = api_token.strip() if isinstance(api_token, str) and api_token.strip() else None
        self._session = session or requests.Session()

    def _secrets_to_redact(self) -> tuple[str, ...]:
        return (self._api_token,) if self._api_token else ()

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        max_tokens = request.max_output_tokens or self.default_max_output_tokens
        if self.target_url.rstrip("/").endswith("/responses"):
            payload: dict[str, Any] = {
                "model": self.model,
                "input": request.input_text(),
                "max_output_tokens": max_tokens,
            }
        else:
            payload = {
                "model": self.model,
                "messages": request.to_messages(),
                "max_tokens": max_tokens,
            }
            if request.response_format is not None:
                payload["response_format"] = request.response_format

        if request.temperature is not None:
            payload["temperature"] = float(request.temperature)
        if request.top_p is not None:
            payload["top_p"] = float(request.top_p)
        return payload

    def _invoke(self, request: LLMRequest) -> RawBackendResult:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "attention-smelling/2.0",
        }
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"

        payload = self._build_payload(request)
        timeout = request.timeout_seconds or self.timeout_seconds

        data = post_json_with_retries(
            self._session,
            url=self.target_url,
            headers=headers,
            payload=payload,
            timeout_seconds=timeout,
            max_retries=self.max_retries,
            retry_backoff_seconds=self.retry_backoff_seconds,
            sleep_fn=self._sleep_fn,
            secrets=self._secrets_to_redact(),
        )

        if "error" in data and data["error"] and "choices" not in data and "output_text" not in data:
            raise BackendInvocationError(
                f"Local/Jev server error payload: {sanitize_secrets(data['error'])}"
            )

        text = _extract_local_text(data)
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
