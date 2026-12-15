"""Experimental track for Crowdsmelling code smell detection (`crowdsmelling`)."""

from __future__ import annotations

LONG_METHOD_KEY = "long_method"
GOD_CLASS_KEY = "god_class"
FEATURE_ENVY_KEY = "feature_envy"

CANONICAL_CODE_SMELLS: tuple[str, ...] = (
    LONG_METHOD_KEY,
    GOD_CLASS_KEY,
    FEATURE_ENVY_KEY,
)

CANONICAL_EXPERIMENTS: tuple[str, ...] = ("EXP1", "EXP2", "EXP3", "EXP4")

__all__ = [
    "LONG_METHOD_KEY",
    "GOD_CLASS_KEY",
    "FEATURE_ENVY_KEY",
    "CANONICAL_CODE_SMELLS",
    "CANONICAL_EXPERIMENTS",
]
