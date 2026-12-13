"""Offline contract and YAML-interchangeability tests for shared.backends."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import requests

from shared import (
    BackendConfigError,
    ConfigValidationError,
    LLMConfig,
    SecretResolutionError,
)
from shared.backends import (
    GeminiBackend,
    JevLocalBackend,
    LLMBackend,
    LLMRequest,
    LLMResponse,
    MockBackend,
    OpenAIBackend,
    create_backend,
    create_backend_from_yaml,
)
from tests.conftest import FakeHTTPResponse


def _build_interchangeable_yaml(
    base_cfg: dict[str, Any],
    *,
    backend: str,
    model: str,
    endpoint_url: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["is_mock"] = backend == "mock"
    llm_block: dict[str, Any] = {
        "backend": backend,
        "model": model,
        "max_output_tokens": 512,
    }
    if endpoint_url is not None:
        llm_block["endpoint_url"] = endpoint_url
    if extra:
        llm_block.update(extra)
    cfg["llm"] = llm_block
    return cfg


def test_all_four_backends_interchangeable_via_yaml(
    valid_att2_config_dict: dict[str, Any],
    write_yaml_config,
    make_fake_session,
    clean_provider_env,
) -> None:
    """Switching between openai, gemini, jev/local, and mock requires only YAML edits."""
    env = {
        "AS_OPENAI_API_TOKEN": "sk-test-openai-secret-1234",
        "GEMINI_API_KEY": "gm-test-gemini-secret-5678",
        "JEV_API_TOKEN": "jev-test-bearer-9999",
    }

    openai_session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": '{"classification": "True"}'}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26},
                },
            )
        ]
    )
    gemini_session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "modelVersion": "gemini-2.0-flash",
                    "candidates": [
                        {"content": {"parts": [{"text": '{"classification": "True"}'}]}}
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 20,
                        "candidatesTokenCount": 6,
                        "totalTokenCount": 26,
                    },
                },
            )
        ]
    )
    jev_session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "qwen2.5-coder-32b",
                    "choices": [{"message": {"content": '{"classification": "True"}'}}],
                },
            )
        ]
    )

    specs = [
        (
            "openai",
            "gpt-4o-mini",
            None,
            {"timeout_seconds": 30},
            openai_session,
            OpenAIBackend,
        ),
        (
            "gemini",
            "gemini-2.0-flash",
            None,
            {"timeout_seconds": 30},
            gemini_session,
            GeminiBackend,
        ),
        (
            "jev",
            "qwen2.5-coder-32b",
            "http://localhost:1234",
            {"endpoint_path": "/v1/chat/completions"},
            jev_session,
            JevLocalBackend,
        ),
        (
            "mock",
            "mock-v1",
            None,
            {"mock_response": '{"classification": "True"}'},
            None,
            MockBackend,
        ),
    ]

    request = LLMRequest(
        system_prompt="You are a Java code smell detector.",
        user_prompt="public void foo() { /* long method */ }",
        temperature=0.0,
        top_p=1.0,
        max_output_tokens=128,
        response_format={"type": "json_object"},
    )

    responses: list[LLMResponse] = []
    for idx, (backend_name, model_name, endpoint_url, extra, sess, expected_cls) in enumerate(specs):
        cfg_dict = _build_interchangeable_yaml(
            valid_att2_config_dict,
            backend=backend_name,
            model=model_name,
            endpoint_url=endpoint_url,
            extra=extra,
        )
        yaml_path = write_yaml_config(cfg_dict, filename=f"cfg_{idx}_{backend_name}.yaml")
        backend = create_backend_from_yaml(yaml_path, env=env, session=sess)
        assert isinstance(backend, LLMBackend)
        assert isinstance(backend, expected_cls)
        assert backend.get_type() == backend_name

        resp = backend.generate(request)
        assert isinstance(resp, LLMResponse)
        assert resp.status == "ok"
        assert resp.text == '{"classification": "True"}'
        assert resp.provider == backend_name
        assert resp.model == model_name
        assert resp.error_message is None
        assert resp.telemetry.total_tokens == (
            resp.telemetry.input_tokens + resp.telemetry.output_tokens
        )
        assert resp.telemetry.latency_seconds >= 0.0
        responses.append(resp)

    assert len(responses) == 4
    # Verify transport headers & zero query-string secret leakage for Gemini
    assert openai_session.calls[0]["headers"]["Authorization"] == "Bearer sk-test-openai-secret-1234"
    assert gemini_session.calls[0]["headers"]["x-goog-api-key"] == "gm-test-gemini-secret-5678"
    assert "gm-test-gemini-secret-5678" not in gemini_session.calls[0]["url"]
    assert jev_session.calls[0]["url"] == "http://localhost:1234/v1/chat/completions"
    assert jev_session.calls[0]["headers"]["Authorization"] == "Bearer jev-test-bearer-9999"


def test_jev_local_supports_without_token_and_responses_endpoint(make_fake_session) -> None:
    """Jev/local backend works with no token and parses legacy /v1/responses output_text."""
    session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "local-llama",
                    "output_text": '{"classification": "False"}',
                },
            )
        ]
    )
    cfg = LLMConfig(
        backend="local",
        model="local-llama",
        endpoint_url="http://localhost:1234",
        extra={"endpoint_path": "/v1/responses"},
    )
    backend = create_backend(cfg, env={}, session=session)
    assert backend.get_type() == "local"

    resp = backend.generate("Analyze class Foo")
    assert resp.status == "ok"
    assert resp.text == '{"classification": "False"}'
    assert resp.telemetry.cost_usd == 0.0
    assert resp.telemetry.tokens_estimated is True
    assert session.calls[0]["url"] == "http://localhost:1234/v1/responses"
    assert "Authorization" not in session.calls[0]["headers"]
    assert "input" in session.calls[0]["json"]


def test_mock_backend_is_deterministic_offline_with_seed() -> None:
    """MockBackend produces identical deterministic outputs for the same seed without network."""
    cfg = LLMConfig(backend="mock", model="mock-gpt-4o")
    b1 = create_backend(cfg, env={}, seed=123)
    b2 = create_backend(cfg, env={}, seed=123)

    prompts = ["method A", "method B", "method C"]
    out1 = [b1.generate(p).text for p in prompts]
    out2 = [b2.generate(p).text for p in prompts]
    assert out1 == out2

    # Supports cyclic mock_responses and parse_error/empty/api_error modes
    b_cycle = create_backend(
        LLMConfig(
            backend="mock",
            model="mock-cycle",
            extra={"mock_responses": ["YES", "NO"]},
        )
    )
    assert [b_cycle.generate("x").text for _ in range(3)] == ["YES", "NO", "YES"]

    b_err = create_backend(
        LLMConfig(backend="mock", model="mock-err", extra={"mock_mode": "api_error"})
    )
    err_resp = b_err.generate("x")
    assert err_resp.status == "api_error"
    assert err_resp.text == ""
    assert err_resp.error_message is not None
    assert err_resp.telemetry.cost_usd == 0.0


def test_fail_fast_on_invalid_config_or_missing_secrets(clean_provider_env) -> None:
    """Invalid provider, missing credentials, or missing local endpoint fail before any call."""
    with pytest.raises(BackendConfigError):
        create_backend(LLMConfig(backend="anthropic", model="claude-3"))

    with pytest.raises(SecretResolutionError, match="AS_OPENAI_API_TOKEN"):
        create_backend(LLMConfig(backend="openai", model="gpt-4o-mini"), env={})

    with pytest.raises(SecretResolutionError, match="GEMINI_API_KEY"):
        create_backend(LLMConfig(backend="gemini", model="gemini-2.0-flash"), env={})

    with pytest.raises(SecretResolutionError, match="JEV_API_URL"):
        create_backend(LLMConfig(backend="jev", model="local-qwen"), env={})

    with pytest.raises(BackendConfigError):
        LLMRequest(user_prompt="   ")


def test_yaml_rejects_invalid_backend_or_missing_local_endpoint(
    valid_att2_config_dict: dict[str, Any],
    write_yaml_config,
) -> None:
    """load_config + create_backend_from_yaml reject invalid YAML fields upfront."""
    bad_cfg = _build_interchangeable_yaml(
        valid_att2_config_dict, backend="jev", model="qwen", endpoint_url=None
    )
    bad_path = write_yaml_config(bad_cfg, filename="bad_jev.yaml")
    with pytest.raises(ConfigValidationError, match="endpoint_url"):
        create_backend_from_yaml(bad_path)


def test_transient_retry_and_secret_redaction_on_errors(make_fake_session) -> None:
    """Transient HTTP 429/Timeout retries succeed, and permanent errors never leak secrets."""
    secret_key = "sk-super-secret-token-value"
    retry_session = make_fake_session(
        [
            FakeHTTPResponse(status_code=429, text="rate limited"),
            requests.Timeout("timed out"),
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                },
            ),
        ]
    )
    sleeps: list[float] = []
    backend = OpenAIBackend(
        api_key=secret_key,
        model="gpt-4o-mini",
        max_retries=2,
        retry_backoff_seconds=0.5,
        session=retry_session,
        sleep_fn=sleeps.append,
    )
    ok_resp = backend.generate("hello")
    assert ok_resp.status == "ok"
    assert len(retry_session.calls) == 3
    assert sleeps == [0.5, 1.0]

    # Permanent 401 containing secret in error text must be sanitized
    fail_session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=401,
                text=f"Unauthorized for Bearer {secret_key} and ?key={secret_key}",
            )
        ]
    )
    fail_backend = OpenAIBackend(
        api_key=secret_key,
        model="gpt-4o-mini",
        max_retries=0,
        session=fail_session,
    )
    err_resp = fail_backend.generate("hello")
    assert err_resp.status == "api_error"
    assert err_resp.error_message is not None
    assert secret_key not in err_resp.error_message
    assert "***REDACTED***" in err_resp.error_message
