"""Shared Privacy primitives: spans, overlap resolution, errors, and Placeholder contract."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

SECRET_ENTITY_TYPE = "SECRET"

SpanSource = Literal["secret", "deterministic", "neural_ner"]

_SOURCE_PRIORITY: dict[SpanSource, int] = {
    "secret": 0,
    "deterministic": 1,
    "neural_ner": 2,
}

_ENTITY_PRIORITY: dict[str, int] = {
    "NIK": 4,
    "NPWP": 3,
    "PAYMENT_CARD": 2,
    "PHONE": 1,
}

PLACEHOLDER_PREFIX = "<IV_"
PLACEHOLDER_PATTERN = re.compile(r"<IV_[A-Z0-9_]+_\d+>", re.IGNORECASE)

SECRET_BLOCKED_MESSAGE = (
    "Request blocked because a Secret was detected and strict_block_secrets is enabled."
)


class PrivacyEngineUnavailableError(Exception):
    """Raised when privacy inspection fails or times out (Fail-Closed 503)."""


class SecretBlockedError(Exception):
    """Raised when a Secret is detected and strict_block_secrets is enabled (HTTP 400)."""

    def __init__(
        self,
        message: str = SECRET_BLOCKED_MESSAGE,
        *,
        entity_counts: Mapping[str, int] | None = None,
        secrets_detected: int = 0,
    ) -> None:
        super().__init__(message)
        self.entity_counts: dict[str, int] = dict(entity_counts or {})
        self.secrets_detected: int = secrets_detected


@dataclass(frozen=True)
class DetectedSpan:
    """Normalized Sensitive Entity span returned by Layer 1 or Layer 2 detection."""

    entity_type: str
    start: int
    end: int
    score: float
    text: str
    source: SpanSource = "deterministic"


@dataclass(frozen=True)
class MaskedSpan:
    """Resolved Sensitive Entity span with its assigned Placeholder or Redaction marker."""

    entity_type: str
    source: SpanSource
    start: int
    end: int
    score: float
    placeholder: str


def format_placeholder(entity_type: str, index: int) -> str:
    """Format a reversible Personal Data Placeholder for a given entity type and 1-based index."""
    return f"{PLACEHOLDER_PREFIX}{entity_type}_{index}>"


def format_secret_marker(index: int) -> str:
    """Format an irreversible Secret Redaction marker for a 1-based index."""
    return f"<REDACTED_SECRET_{index}>"


def normalize_placeholder(placeholder: str) -> str:
    """Normalize a Placeholder for case-insensitive lookup."""
    return placeholder.upper()


def normalize_placeholder_mapping(mapping: Mapping[str, str]) -> dict[str, str]:
    """Return a case-normalized Placeholder -> raw value lookup dictionary."""
    return {
        normalize_placeholder(placeholder): raw_value for placeholder, raw_value in mapping.items()
    }


def spans_overlap(first: DetectedSpan, second: DetectedSpan) -> bool:
    """Return True when two spans share at least one character offset."""
    return not (first.end <= second.start or first.start >= second.end)


def resolve_overlaps(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Resolve overlapping spans (Secret > Deterministic > Neural NER, then score/len/priority)."""
    ordered = sorted(
        spans,
        key=lambda s: (
            0
            if s.entity_type == SECRET_ENTITY_TYPE or s.source == "secret"
            else _SOURCE_PRIORITY.get(s.source, 1),
            -s.score,
            -(s.end - s.start),
            -_ENTITY_PRIORITY.get(s.entity_type, 0),
            s.start,
        ),
    )
    accepted: list[DetectedSpan] = []
    for candidate in ordered:
        if any(spans_overlap(candidate, existing) for existing in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda s: s.start)
