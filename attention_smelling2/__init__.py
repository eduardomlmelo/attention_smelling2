"""Experimental track for DACOSx code smell detection (`attention_smelling2`)."""

from __future__ import annotations

LONG_METHOD_KEY = "long_method"
LONG_LIST_KEY = "long_parameter_list"
MULTI_ABSTRACTION_KEY = "multifaceted_abstraction"

CANONICAL_CODE_SMELLS: tuple[str, ...] = (
    LONG_METHOD_KEY,
    LONG_LIST_KEY,
    MULTI_ABSTRACTION_KEY,
)

CANONICAL_EXPERIMENTS: tuple[str, ...] = ("EXP1", "EXP2", "EXP3", "EXP4")

__all__ = [
    "LONG_METHOD_KEY",
    "LONG_LIST_KEY",
    "MULTI_ABSTRACTION_KEY",
    "CANONICAL_CODE_SMELLS",
    "CANONICAL_EXPERIMENTS",
]
