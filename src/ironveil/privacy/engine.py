"""PrivacyEngine public seam and non-streaming Rehydration helpers."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ironveil.privacy.deterministic import DeterministicIndonesianDetector

_PLACEHOLDER_PATTERN = re.compile(r"<IV_[A-Z0-9_]+_\d+>", re.IGNORECASE)


class PrivacyEngineUnavailableError(Exception):
    """Raised when privacy inspection fails or times out (Fail-Closed 503)."""


@dataclass(frozen=True)
class MaskResult:
    """Result of masking Personal Data across all Request messages."""

    messages: list[dict[str, Any]]
    mapping: dict[str, str] = field(default_factory=dict)
    entity_counts: dict[str, int] = field(default_factory=dict)
    total_entities_masked: int = 0
    secrets_redacted: int = 0


class PrivacyEngine(Protocol):
    """Boundary for inspecting and masking Request messages before upstream egress."""

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        strict_block_secrets: bool = False,
    ) -> MaskResult:
        """Mask Personal Data across all roles in messages[] and return a MaskResult."""
        ...


class DefaultPrivacyEngine:
    """Layer 1 deterministic PrivacyEngine assigning consistent per-Request Placeholders."""

    def __init__(self, detector: DeterministicIndonesianDetector | None = None) -> None:
        self._detector = detector or DeterministicIndonesianDetector()

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        strict_block_secrets: bool = False,
    ) -> MaskResult:
        del strict_block_secrets
        masked_messages = copy.deepcopy(messages)
        value_to_placeholder: dict[tuple[str, str], str] = {}
        placeholder_to_value: dict[str, str] = {}
        type_indices: dict[str, int] = {}
        entity_counts: dict[str, int] = {}
        total_masked = 0

        def mask_text(text: str) -> str:
            nonlocal total_masked
            spans = self._detector.detect(text)
            if not spans:
                return text

            parts: list[str] = []
            cursor = 0
            for span in spans:
                parts.append(text[cursor : span.start])
                key = (span.entity_type, span.text)
                placeholder = value_to_placeholder.get(key)
                if placeholder is None:
                    next_index = type_indices.get(span.entity_type, 0) + 1
                    type_indices[span.entity_type] = next_index
                    placeholder = f"<IV_{span.entity_type}_{next_index}>"
                    value_to_placeholder[key] = placeholder
                    placeholder_to_value[placeholder] = span.text

                entity_counts[span.entity_type] = entity_counts.get(span.entity_type, 0) + 1
                total_masked += 1
                parts.append(placeholder)
                cursor = span.end

            parts.append(text[cursor:])
            return "".join(parts)

        for message in masked_messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = mask_text(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = mask_text(part["text"])

        return MaskResult(
            messages=masked_messages,
            mapping=placeholder_to_value,
            entity_counts=entity_counts,
            total_entities_masked=total_masked,
            secrets_redacted=0,
        )


def rehydrate_text(text: str, mapping: Mapping[str, str]) -> str:
    """Restore Placeholders in text using case-insensitive fallback lookup."""
    if not text or not mapping:
        return text

    normalized = {placeholder.upper(): raw_value for placeholder, raw_value in mapping.items()}

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return normalized.get(token.upper(), token)

    return _PLACEHOLDER_PATTERN.sub(_replace, text)


def rehydrate_chat_completion(
    payload: dict[str, Any],
    mapping: Mapping[str, str],
) -> dict[str, Any]:
    """Return a copy of an OpenAI chat completion payload with Rehydration applied."""
    if not mapping:
        return payload

    restored = copy.deepcopy(payload)
    choices = restored.get("choices")
    if not isinstance(choices, list):
        return restored

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = rehydrate_text(content, mapping)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part["text"] = rehydrate_text(part["text"], mapping)

    return restored
