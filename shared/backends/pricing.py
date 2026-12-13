"""Versioned USD pricing table loader and cost calculator for LLM backends."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from shared import PricingConfigError

DEFAULT_PRICING_PATH = Path(__file__).resolve().parent / "pricing.yaml"
ZERO_COST_PROVIDERS: frozenset[str] = frozenset({"jev", "local", "mock"})


def _is_non_bool_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PricingConfigError(f"Pricing field '{field_name}' must be a non-empty string.")
    return value.strip()


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token USD pricing entry for a single model."""

    model: str
    input_per_1m: float
    output_per_1m: float
    provider: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_non_empty_str(self.model, "model")
        if not _is_non_bool_number(self.input_per_1m) or float(self.input_per_1m) < 0.0:
            raise PricingConfigError(
                f"Pricing field 'input_per_1m' for model '{self.model}' must be a number >= 0.0."
            )
        if not _is_non_bool_number(self.output_per_1m) or float(self.output_per_1m) < 0.0:
            raise PricingConfigError(
                f"Pricing field 'output_per_1m' for model '{self.model}' must be a number >= 0.0."
            )
        if self.provider is not None and (
            not isinstance(self.provider, str) or not self.provider.strip()
        ):
            raise PricingConfigError(
                f"Pricing field 'provider' for model '{self.model}' must be a non-empty string or None."
            )


@dataclass
class PricingTable:
    """Versioned configurable pricing catalog for LLM token cost calculation in USD."""

    version: str
    updated_at: str
    currency: str
    unit: str
    models: dict[str, ModelPricing]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_non_empty_str(self.version, "version")
        _require_non_empty_str(self.updated_at, "updated_at")
        if self.currency != "USD":
            raise PricingConfigError(
                f"Pricing field 'currency' must be 'USD', got {self.currency!r}."
            )
        if self.unit != "per_1m_tokens":
            raise PricingConfigError(
                f"Pricing field 'unit' must be 'per_1m_tokens', got {self.unit!r}."
            )
        if not isinstance(self.models, dict) or not self.models:
            raise PricingConfigError("Pricing field 'models' must be a non-empty mapping.")
        for key, entry in self.models.items():
            _require_non_empty_str(key, "models.<model>")
            if not isinstance(entry, ModelPricing):
                raise PricingConfigError(
                    f"Pricing entry for '{key}' must be a ModelPricing instance."
                )
            entry.validate()

    @classmethod
    def load_default(cls) -> PricingTable:
        """Load the repository's default versioned pricing table."""
        return cls.from_yaml(DEFAULT_PRICING_PATH)

    @classmethod
    def from_yaml(cls, path: Path | str) -> PricingTable:
        """Load and validate a PricingTable from a YAML file."""
        file_path = Path(path)
        if not file_path.is_file():
            raise PricingConfigError(f"Pricing table file not found: {file_path}")

        try:
            raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise PricingConfigError(
                f"Failed to parse pricing table YAML '{file_path}': {exc}"
            ) from exc

        if not isinstance(raw, Mapping):
            raise PricingConfigError(
                f"Invalid pricing table '{file_path}': top-level YAML structure must be a mapping."
            )

        for req_field in ("version", "updated_at", "currency", "unit", "models"):
            if req_field not in raw:
                raise PricingConfigError(
                    f"Missing required pricing field '{req_field}' in '{file_path}'."
                )

        raw_models = raw["models"]
        if not isinstance(raw_models, Mapping) or not raw_models:
            raise PricingConfigError(
                f"Invalid pricing field 'models' in '{file_path}': must be a non-empty mapping."
            )

        parsed_models: dict[str, ModelPricing] = {}
        for model_name, model_cfg in raw_models.items():
            if not isinstance(model_name, str) or not model_name.strip():
                raise PricingConfigError(
                    f"Invalid model key {model_name!r} in '{file_path}': must be a non-empty string."
                )
            if not isinstance(model_cfg, Mapping):
                raise PricingConfigError(
                    f"Invalid pricing entry for model '{model_name}' in '{file_path}': must be a mapping."
                )
            for tariff_key in ("input_per_1m", "output_per_1m"):
                if tariff_key not in model_cfg:
                    raise PricingConfigError(
                        f"Missing required tariff '{tariff_key}' for model '{model_name}' in '{file_path}'."
                    )
            input_rate = model_cfg["input_per_1m"]
            output_rate = model_cfg["output_per_1m"]
            if not _is_non_bool_number(input_rate) or not _is_non_bool_number(output_rate):
                raise PricingConfigError(
                    f"Tariffs for model '{model_name}' in '{file_path}' must be numeric."
                )
            provider = model_cfg.get("provider")
            normalized_key = model_name.strip()
            parsed_models[normalized_key] = ModelPricing(
                model=normalized_key,
                input_per_1m=float(input_rate),
                output_per_1m=float(output_rate),
                provider=provider.strip() if isinstance(provider, str) else provider,
            )

        return cls(
            version=str(raw["version"]),
            updated_at=str(raw["updated_at"]),
            currency=str(raw["currency"]),
            unit=str(raw["unit"]),
            models=parsed_models,
        )

    def get_model_pricing(self, model: str) -> ModelPricing | None:
        """Resolve pricing entry by exact model name or dated-snapshot prefix match."""
        if not isinstance(model, str) or not model.strip():
            return None
        candidate = model.strip()
        if candidate in self.models:
            return self.models[candidate]

        lowered = candidate.lower()
        lower_map = {k.lower(): v for k, v in self.models.items()}
        if lowered in lower_map:
            return lower_map[lowered]

        # Match versioned/dated snapshots like 'gpt-4o-mini-2024-07-18' -> 'gpt-4o-mini'
        # Prefer the longest matching prefix to avoid matching 'gpt-4o' before 'gpt-4o-mini'.
        prefix_matches = [
            (len(known_lower), entry)
            for known_lower, entry in lower_map.items()
            if lowered.startswith(f"{known_lower}-")
        ]
        if prefix_matches:
            prefix_matches.sort(key=lambda item: item[0], reverse=True)
            return prefix_matches[0][1]
        return None

    def calculate_cost(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float | None:
        """Compute monetary cost in USD, returning 0.0 for local/mock providers or None if unpriced."""
        if not _is_strict_int(input_tokens) or input_tokens < 0:
            raise PricingConfigError("Field 'input_tokens' must be an integer >= 0.")
        if not _is_strict_int(output_tokens) or output_tokens < 0:
            raise PricingConfigError("Field 'output_tokens' must be an integer >= 0.")

        normalized_provider = (provider or "").strip().lower()
        if normalized_provider in ZERO_COST_PROVIDERS:
            return 0.0

        pricing = self.get_model_pricing(model)
        if pricing is None:
            warnings.warn(
                f"Model '{model}' (provider='{provider}') is not listed in pricing table "
                f"v{self.version}; recording cost_usd=None.",
                UserWarning,
                stacklevel=2,
            )
            return None

        cost = (
            input_tokens * pricing.input_per_1m + output_tokens * pricing.output_per_1m
        ) / 1_000_000.0
        return round(cost, 12)
