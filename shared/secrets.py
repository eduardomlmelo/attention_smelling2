"""Environment loading, provider credential resolution, and secret sanitization."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping

from dotenv import load_dotenv

from shared import SENSITIVE_KEY_PATTERNS, SecretResolutionError, VALID_BACKENDS

REDACTED_VALUE = "***REDACTED***"

_SENSITIVE_TOKEN_SET: frozenset[str] = frozenset(
    {
        *SENSITIVE_KEY_PATTERNS,
        "passwd",
        "apikey",
        "credentials",
        "auth",
    }
)


def load_env_file(env_path: Path | str | None = None, *, override: bool = False) -> bool:
    """Load environment variables from a .env file without overriding existing env vars by default."""
    if env_path is not None:
        candidate = Path(env_path)
    else:
        cwd_env = Path.cwd() / ".env"
        repo_env = Path(__file__).resolve().parent.parent / ".env"
        candidate = cwd_env if cwd_env.is_file() else repo_env

    if not candidate.is_file():
        return False
    return bool(load_dotenv(dotenv_path=candidate, override=override))


def resolve_provider_secrets(
    backend: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str | None]:
    """Resolve and validate required credentials/endpoints for the configured LLM backend."""
    if backend not in VALID_BACKENDS:
        raise SecretResolutionError(
            f"Unsupported backend '{backend}'. Expected one of: {', '.join(VALID_BACKENDS)}."
        )

    source = os.environ if env is None else env

    if backend == "mock":
        return {}

    if backend == "openai":
        token = (source.get("AS_OPENAI_API_TOKEN") or "").strip()
        if not token:
            raise SecretResolutionError(
                "Missing required OpenAI credential: set environment variable 'AS_OPENAI_API_TOKEN' "
                "(see .env.example)."
            )
        return {"api_key": token}

    if backend == "gemini":
        key = (source.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise SecretResolutionError(
                "Missing required Gemini credential: set environment variable 'GEMINI_API_KEY' "
                "(see .env.example)."
            )
        return {"api_key": key}

    # backend in ("jev", "local")
    resolved_url = (endpoint_url or source.get("JEV_API_URL") or "").strip()
    if not resolved_url:
        raise SecretResolutionError(
            "Missing required local/Jev endpoint URL: set 'llm.endpoint_url' in config YAML or "
            "environment variable 'JEV_API_URL' (see .env.example)."
        )
    api_token = (source.get("JEV_API_TOKEN") or "").strip() or None
    return {"endpoint_url": resolved_url, "api_token": api_token}


def is_sensitive_key(key: str) -> bool:
    """Return True when a configuration key name denotes a credential or secret."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower()
    parts = [part for part in re.split(r"[^a-z0-9]+", snake) if part]
    return any(part in _SENSITIVE_TOKEN_SET for part in parts)


def sanitize_secrets(data: Any) -> Any:
    """Recursively mask sensitive dictionary entries before writing snapshots to disk."""
    if isinstance(data, dict):
        sanitized: dict[Any, Any] = {}
        for k, v in data.items():
            if is_sensitive_key(str(k)):
                sanitized[k] = REDACTED_VALUE if v not in (None, "") else v
            else:
                sanitized[k] = sanitize_secrets(v)
        return sanitized
    if isinstance(data, list):
        return [sanitize_secrets(item) for item in data]
    if isinstance(data, tuple):
        return [sanitize_secrets(item) for item in data]
    return data
