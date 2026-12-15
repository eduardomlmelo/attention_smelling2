"""Canonical prepared dataset instance and globally unique deterministic sample_id helpers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from shared import SchemaValidationError, VALID_TRACKS

_WHITESPACE_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")


def normalize_code_smell_key(name: str) -> str:
    """Normalize a code smell display or key name to canonical snake_case."""
    if not isinstance(name, str) or not name.strip():
        raise SchemaValidationError("Field 'code_smell' must be a non-empty string.")
    cleaned = _WHITESPACE_RE.sub("_", name.strip().lower().replace("-", "_"))
    cleaned = _SLUG_RE.sub("_", cleaned).strip("_")
    aliases = {
        "long_list": "long_parameter_list",
        "multi_abstraction": "multifaceted_abstraction",
    }
    return aliases.get(cleaned, cleaned)


def build_deterministic_sample_id(
    dataset_prefix: str,
    code_smell: str,
    raw_id: Any = None,
    source_code: str = "",
    expected_label: int = 0,
    occurrence_index: int = 0,
) -> str:
    """
    Build a deterministic, globally unique sample_id scoped by dataset prefix and code_smell.

    Guarantees zero collisions between DACOSx (`dacosx:...`) and Crowdsmelling
    (`crowdsmelling:...`), even for shared smells such as `long_method`.
    """
    prefix = _SLUG_RE.sub("", str(dataset_prefix).strip().lower())
    if not prefix:
        raise SchemaValidationError("Field 'dataset_prefix' must be a non-empty string.")
    smell_slug = normalize_code_smell_key(code_smell)

    raw_str = ""
    if raw_id is not None:
        candidate = str(raw_id).strip()
        if candidate and candidate.lower() not in ("nan", "none", "null"):
            raw_str = candidate

    if raw_str:
        base_id = f"{prefix}:{smell_slug}:{raw_str}"
    else:
        payload = f"{smell_slug}|{source_code}|{int(expected_label)}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        base_id = f"{prefix}:{smell_slug}:{digest}"

    if occurrence_index > 0:
        return f"{base_id}#{occurrence_index}"
    return base_id


@dataclass
class PreparedSample:
    """Normalized dataset sample ready for prompt rendering and LLM evaluation."""

    sample_id: str
    track: str
    dataset: str
    code_smell: str
    source_code: str
    expected_label: int
    metrics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise SchemaValidationError("PreparedSample 'sample_id' must be a non-empty string.")
        if self.track not in VALID_TRACKS:
            raise SchemaValidationError(
                f"PreparedSample 'track' must be one of {VALID_TRACKS}, got {self.track!r}."
            )
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise SchemaValidationError("PreparedSample 'dataset' must be a non-empty string.")
        if not isinstance(self.code_smell, str) or not self.code_smell.strip():
            raise SchemaValidationError("PreparedSample 'code_smell' must be a non-empty string.")
        if not isinstance(self.source_code, str) or not self.source_code.strip():
            raise SchemaValidationError("PreparedSample 'source_code' must be a non-empty string.")
        if isinstance(self.expected_label, bool) or self.expected_label not in (0, 1):
            raise SchemaValidationError("PreparedSample 'expected_label' must be binary (0 or 1).")
        if not isinstance(self.metrics, dict):
            raise SchemaValidationError("PreparedSample 'metrics' must be a dictionary.")
