"""Google (Gemini) LLM backend implementation over Generative Language generateContent API."""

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

DEFAULT_GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def _extract_gemini_text(data: dict[str, Any]) -> str:
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    texts = [
        str(part["text"])
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    return "".join(texts)


def _parse_int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


class GeminiBackend(LLMBackend):
    """Unified Google Gemini generateContent backend using header-based authentication."""

    provider = "gemini"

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
            raise BackendConfigError("GeminiBackend requires a non-empty 'api_key'.")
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
        if endpoint_url and endpoint_url.strip():
            self.endpoint_url = endpoint_url.strip().format(model=self.model)
        else:
            self.endpoint_url = DEFAULT_GEMINI_ENDPOINT_TEMPLATE.format(model=self.model)
        self._session = session or requests.Session()

    def _secrets_to_redact(self) -> tuple[str, ...]:
        return (self._api_key,)

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        messages = request.to_messages()
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg["role"] == "system":
                if msg["content"].strip():
                    system_chunks.append(msg["content"])
            else:
                gemini_role = "model" if msg["role"] == "assistant" else "user"
                contents.append({"role": gemini_role, "parts": [{"text": msg["content"]}]})

        if not contents:
            contents.append({"role": "user", "parts": [{"text": request.input_text()}]})

        generation_config: dict[str, Any] = {
            "maxOutputTokens": request.max_output_tokens or self.default_max_output_tokens,
        }
        if request.temperature is not None:
            generation_config["temperature"] = float(request.temperature)
        if request.top_p is not None:
            generation_config["topP"] = float(request.top_p)

        if request.response_format is not None:
            fmt_type = request.response_format.get("type")
            if fmt_type == "json_object":
                generation_config["responseMimeType"] = "application/json"
            elif fmt_type == "json_schema":
                generation_config["responseMimeType"] = "application/json"
                json_schema = request.response_format.get("json_schema")
                if isinstance(json_schema, dict) and isinstance(json_schema.get("schema"), dict):
                    generation_config["responseSchema"] = json_schema["schema"]
            elif "responseSchema" in request.response_format:
                generation_config["responseMimeType"] = "application/json"
                generation_config["responseSchema"] = request.response_format["responseSchema"]

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_chunks:
            payload["system_instruction"] = {
                "parts": [{"text": "\n\n".join(system_chunks)}]
            }
        return payload

    def _invoke(self, request: LLMRequest) -> RawBackendResult:
        headers = {
            "x-goog-api-key": self._api_key,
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

        if "error" in data and data["error"] and "candidates" not in data:
            raise BackendInvocationError(
                f"Gemini API error payload: {sanitize_secrets(data['error'])}"
            )

        text = _extract_gemini_text(data)
        usage_meta = (
            data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        )
        native_in = _parse_int_or_none(usage_meta.get("promptTokenCount"))
        native_out = _parse_int_or_none(usage_meta.get("candidatesTokenCount"))
        native_total = _parse_int_or_none(usage_meta.get("totalTokenCount"))

        effective_model = (
            str(data["modelVersion"]).strip()
            if isinstance(data.get("modelVersion"), str) and data["modelVersion"].strip()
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
