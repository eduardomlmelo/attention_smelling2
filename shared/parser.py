"""Deterministic common binary parser and normalizer for LLM responses."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shared import SchemaValidationError, VALID_PARSE_STATUSES
from shared.schemas import InstancePrediction

if TYPE_CHECKING:
    from shared.backends.base import LLMResponse

_POSITIVE_TOKENS: frozenset[str] = frozenset(
    {
        "1",
        "yes",
        "y",
        "sim",
        "s",
        "true",
        "verdadeiro",
        "present",
        "presente",
        "positive",
        "positivo",
    }
)
_NEGATIVE_TOKENS: frozenset[str] = frozenset(
    {
        "0",
        "no",
        "n",
        "nao",
        "false",
        "falso",
        "absent",
        "ausente",
        "negative",
        "negativo",
    }
)
_JSON_LABEL_KEYS: tuple[str, ...] = (
    "label",
    "prediction",
    "predicted_label",
    "answer",
    "result",
    "has_smell",
    "code_smell",
    "smell",
    "verdict",
    "classification",
)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_KV_LINE_RE = re.compile(
    r"^(?:answer|label|prediction|predicted_label|resposta|resultado|result|verdict|smell|classification)\s*[:=-]\s*(.+)$",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _clean_text(text: str) -> str:
    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def _strip_wrappers(token: str) -> str:
    prev = None
    cur = token.strip()
    while prev != cur:
        prev = cur
        cur = cur.strip()
        if len(cur) >= 2 and (
            (cur[0] == cur[-1] and cur[0] in ("`", '"', "'"))
            or (cur.startswith("**") and cur.endswith("**") and len(cur) >= 4)
            or (cur.startswith("__") and cur.endswith("__") and len(cur) >= 4)
            or (cur.startswith("*") and cur.endswith("*") and len(cur) >= 2)
        ):
            if cur.startswith("**") or cur.startswith("__"):
                cur = cur[2:-2]
            else:
                cur = cur[1:-1]
        cur = cur.rstrip(".!;:")
    return cur.strip()


def _match_single_token(value: Any) -> int | None:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int):
        return value if value in (0, 1) else None
    if not isinstance(value, str):
        return None
    cleaned = _strip_accents(_strip_wrappers(value)).lower()
    if cleaned in _POSITIVE_TOKENS:
        return 1
    if cleaned in _NEGATIVE_TOKENS:
        return 0
    return None


def _try_parse_json_label(cleaned: str) -> tuple[int | None, str | None]:
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        return None, None
    try:
        payload = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, None
    if not isinstance(payload, dict):
        return None, None

    matched_labels: set[int] = set()
    for key in _JSON_LABEL_KEYS:
        if key in payload:
            lbl = _match_single_token(payload[key])
            if lbl is None:
                return None, "invalid_json_label_value"
            matched_labels.add(lbl)
    if len(matched_labels) > 1:
        return None, "ambiguous_json_labels"
    if len(matched_labels) == 1:
        return next(iter(matched_labels)), None
    return None, "missing_recognized_json_label"


@dataclass(frozen=True)
class ParseResult:
    """Deterministic normalization outcome for a single LLM response."""

    predicted_label: int | None
    parse_status: str
    raw_response: str
    reason: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.parse_status not in VALID_PARSE_STATUSES:
            raise SchemaValidationError(
                f"Field 'parse_status' must be one of {VALID_PARSE_STATUSES}, got {self.parse_status!r}."
            )
        if not isinstance(self.raw_response, str):
            raise SchemaValidationError("Field 'raw_response' must be a string.")
        if self.parse_status != "empty" and self.raw_response == "":
            raise SchemaValidationError(
                "Field 'raw_response' cannot be empty unless parse_status == 'empty'."
            )
        if self.parse_status == "ok":
            if (
                not isinstance(self.predicted_label, int)
                or isinstance(self.predicted_label, bool)
                or self.predicted_label not in (0, 1)
            ):
                raise SchemaValidationError(
                    "Field 'predicted_label' must be 0 or 1 when parse_status == 'ok'."
                )
        elif self.predicted_label is not None:
            raise SchemaValidationError(
                "Field 'predicted_label' must be None when parse_status != 'ok'."
            )


def parse_binary_response(
    raw_response: str | None,
    *,
    api_error: bool = False,
    error_message: str | None = None,
) -> ParseResult:
    """
    Normalize a raw LLM output into a binary label (0/1) with explicit parse_status.

    Never raises on malformed, empty, or ambiguous response payloads.
    """
    if api_error:
        msg = (
            str(error_message)
            if error_message is not None and str(error_message) != ""
            else (
                str(raw_response)
                if raw_response is not None and str(raw_response) != ""
                else "api_error"
            )
        )
        reason = str(error_message).strip() if error_message and str(error_message).strip() else "api_error"
        return ParseResult(
            predicted_label=None,
            parse_status="api_error",
            raw_response=msg,
            reason=reason,
        )

    if raw_response is None:
        return ParseResult(
            predicted_label=None,
            parse_status="empty",
            raw_response="",
            reason="empty_response",
        )

    raw_str = raw_response if isinstance(raw_response, str) else str(raw_response)
    if not raw_str.strip():
        return ParseResult(
            predicted_label=None,
            parse_status="empty",
            raw_response="",
            reason="empty_response",
        )

    cleaned = _clean_text(raw_str)

    # 1. Exact single-token match
    direct = _match_single_token(cleaned)
    if direct is not None:
        return ParseResult(
            predicted_label=direct,
            parse_status="ok",
            raw_response=raw_str,
            reason=None,
        )

    # 2. Structured JSON object match
    json_label, json_err = _try_parse_json_label(cleaned)
    if json_label is not None:
        return ParseResult(
            predicted_label=json_label,
            parse_status="ok",
            raw_response=raw_str,
            reason=None,
        )
    if json_err is not None:
        return ParseResult(
            predicted_label=None,
            parse_status="parse_error",
            raw_response=raw_str,
            reason=json_err,
        )

    # 3. Line-level explicit key-value verdicts and standalone line conflict checks
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    kv_labels: set[int] = set()
    standalone_labels: set[int] = set()
    for line in lines:
        line_ascii = _strip_accents(line)
        kv_match = _KV_LINE_RE.match(line_ascii)
        if kv_match:
            lbl = _match_single_token(kv_match.group(1))
            if lbl is None:
                return ParseResult(
                    predicted_label=None,
                    parse_status="parse_error",
                    raw_response=raw_str,
                    reason="ambiguous_key_value_label",
                )
            kv_labels.add(lbl)
        else:
            tok_lbl = _match_single_token(line)
            if tok_lbl is not None:
                standalone_labels.add(tok_lbl)

    combined = kv_labels | standalone_labels
    if len(combined) > 1:
        return ParseResult(
            predicted_label=None,
            parse_status="parse_error",
            raw_response=raw_str,
            reason="ambiguous_conflicting_labels",
        )
    if len(kv_labels) == 1:
        return ParseResult(
            predicted_label=next(iter(kv_labels)),
            parse_status="ok",
            raw_response=raw_str,
            reason=None,
        )

    return ParseResult(
        predicted_label=None,
        parse_status="parse_error",
        raw_response=raw_str,
        reason="unrecognized_or_ambiguous_response",
    )


def parse_llm_response(response: LLMResponse) -> ParseResult:
    """Normalize an LLMResponse from shared.backends into a ParseResult."""
    if response.status == "api_error":
        return parse_binary_response(
            response.text,
            api_error=True,
            error_message=response.error_message,
        )
    if response.status == "empty":
        return parse_binary_response("")
    return parse_binary_response(response.text)


def build_instance_prediction(
    *,
    sample_id: str,
    track: str,
    dataset: str,
    experiment: str,
    code_smell: str,
    model: str,
    expected_label: int,
    raw_response: str | None = None,
    llm_response: LLMResponse | None = None,
    code: str = "",
    api_error: bool = False,
    error_message: str | None = None,
) -> InstancePrediction:
    """Normalize a response and build a validated canonical InstancePrediction."""
    if llm_response is not None:
        parsed = parse_llm_response(llm_response)
        tel = llm_response.telemetry
        input_tokens = tel.input_tokens
        output_tokens = tel.output_tokens
        total_tokens = tel.total_tokens
        tokens_estimated = tel.tokens_estimated
        cost_usd = tel.cost_usd
        latency_seconds = tel.latency_seconds
    else:
        parsed = parse_binary_response(
            raw_response,
            api_error=api_error,
            error_message=error_message,
        )
        input_tokens = None
        output_tokens = None
        total_tokens = None
        tokens_estimated = False
        cost_usd = None
        latency_seconds = None

    is_correct = int(parsed.predicted_label == expected_label) if parsed.parse_status == "ok" else None

    return InstancePrediction(
        sample_id=sample_id,
        track=track,
        dataset=dataset,
        experiment=experiment,
        code_smell=code_smell,
        model=model,
        code=code,
        expected_label=expected_label,
        predicted_label=parsed.predicted_label,
        is_correct=is_correct,
        parse_status=parsed.parse_status,
        raw_response=parsed.raw_response,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        tokens_estimated=tokens_estimated,
        cost_usd=cost_usd,
        latency_seconds=latency_seconds,
    )
