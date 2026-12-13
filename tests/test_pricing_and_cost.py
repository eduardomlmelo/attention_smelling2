"""Offline tests for versioned USD pricing table and cost calculation."""

from __future__ import annotations

from typing import Any

import pytest

from shared import LLMConfig, PricingConfigError
from shared.backends import PricingTable, create_backend
from tests.conftest import FakeHTTPResponse


def test_default_pricing_table_loads_and_calculates_exact_usd() -> None:
    """Default versioned pricing.yaml loads cleanly and computes exact USD costs."""
    table = PricingTable.load_default()
    assert table.currency == "USD"
    assert table.unit == "per_1m_tokens"
    assert "gpt-4o-mini" in table.models
    assert "gemini-2.0-flash" in table.models

    # gpt-4o-mini: 0.15 / 1M input, 0.60 / 1M output -> 1M + 1M = $0.75
    cost = table.calculate_cost(
        provider="openai",
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert cost == pytest.approx(0.75)

    # Dated snapshot prefix match: gpt-4o-mini-2024-07-18 -> gpt-4o-mini (not gpt-4o!)
    snapshot_cost = table.calculate_cost(
        provider="openai",
        model="gpt-4o-mini-2024-07-18",
        input_tokens=1_000_000,
        output_tokens=0,
    )
    assert snapshot_cost == pytest.approx(0.15)


def test_local_jev_and_mock_always_cost_zero_preserving_tokens() -> None:
    """Local, Jev, and Mock providers always register cost_usd=0.0 even with commercial model names."""
    table = PricingTable.load_default()
    for provider in ("jev", "local", "mock"):
        cost = table.calculate_cost(
            provider=provider,
            model="gpt-4o",
            input_tokens=500_000,
            output_tokens=250_000,
        )
        assert cost == 0.0


def test_custom_pricing_yaml_override_via_config(
    write_pricing_yaml,
    make_fake_session,
) -> None:
    """Researchers can override tariffs via a custom pricing YAML path without editing code."""
    custom_path = write_pricing_yaml(
        {
            "version": "2.0.0-custom",
            "updated_at": "2026-12-13",
            "currency": "USD",
            "unit": "per_1m_tokens",
            "models": {
                "custom-gpt-model": {
                    "provider": "openai",
                    "input_per_1m": 4.0,
                    "output_per_1m": 12.0,
                }
            },
        }
    )
    session = make_fake_session(
        [
            FakeHTTPResponse(
                status_code=200,
                json_data={
                    "model": "custom-gpt-model",
                    "choices": [{"message": {"content": "NO"}}],
                    "usage": {
                        "prompt_tokens": 500_000,
                        "completion_tokens": 250_000,
                        "total_tokens": 750_000,
                    },
                },
            )
        ]
    )
    backend = create_backend(
        LLMConfig(
            backend="openai",
            model="custom-gpt-model",
            extra={"pricing_path": str(custom_path)},
        ),
        env={"AS_OPENAI_API_TOKEN": "sk-custom-test-1234"},
        session=session,
    )
    resp = backend.generate("Check code smell")
    assert resp.status == "ok"
    assert resp.telemetry.total_tokens == 750_000
    # 0.5M * $4.0 + 0.25M * $12.0 = $2.0 + $3.0 = $5.0
    assert resp.telemetry.cost_usd == pytest.approx(5.0)


def test_unpriced_paid_model_warns_and_returns_none() -> None:
    """Unknown paid model emits warning and sets cost_usd=None without crashing."""
    table = PricingTable.load_default()
    with pytest.warns(UserWarning, match="not listed in pricing table"):
        cost = table.calculate_cost(
            provider="gemini",
            model="gemini-experimental-unknown-99",
            input_tokens=100,
            output_tokens=50,
        )
    assert cost is None


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"version": "1.0", "updated_at": "2026-12-13", "currency": "EUR", "unit": "per_1m_tokens", "models": {"m": {"input_per_1m": 1.0, "output_per_1m": 2.0}}},
        {"version": "1.0", "updated_at": "2026-12-13", "currency": "USD", "unit": "per_1m_tokens", "models": {"m": {"input_per_1m": -0.5, "output_per_1m": 2.0}}},
        {"version": "1.0", "updated_at": "2026-12-13", "currency": "USD", "unit": "per_1m_tokens", "models": {}},
        {"version": "1.0", "updated_at": "2026-12-13", "currency": "USD", "unit": "per_1k_tokens", "models": {"m": {"input_per_1m": 1.0, "output_per_1m": 2.0}}},
    ],
)
def test_invalid_or_negative_pricing_yaml_rejected(
    write_pricing_yaml,
    bad_payload: dict[str, Any],
) -> None:
    """Malformed, non-USD, empty, or negative tariffs raise PricingConfigError immediately."""
    path = write_pricing_yaml(bad_payload, filename="bad_pricing.yaml")
    with pytest.raises(PricingConfigError):
        PricingTable.from_yaml(path)


def test_missing_pricing_file_raises_pricing_config_error(tmp_path) -> None:
    """Missing pricing YAML raises PricingConfigError."""
    with pytest.raises(PricingConfigError, match="not found"):
        PricingTable.from_yaml(tmp_path / "does_not_exist.yaml")
