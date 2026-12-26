"""PrivacyEngine public seam and non-streaming Rehydration helpers."""

from __future__ import annotations

import copy
import logging
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from ironveil.privacy.deterministic import (
    SECRET_ENTITY_TYPE,
    DetectedSpan,
    DeterministicIndonesianDetector,
    SpanSource,
    resolve_overlaps,
)
from ironveil.privacy.errors import PrivacyEngineUnavailableError
from ironveil.privacy.ner_onnx import NeuralNerDetector
from ironveil.privacy.secrets import SecretDetector

logger = logging.getLogger("ironveil.privacy")

_PLACEHOLDER_PATTERN = re.compile(r"<IV_[A-Z0-9_]+_\d+>", re.IGNORECASE)
SECRET_BLOCKED_MESSAGE = (
    "Request blocked because a Secret was detected and strict_block_secrets is enabled."
)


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
class MaskedSpan:
    """Resolved Sensitive Entity span with its assigned Placeholder or Redaction marker."""

    entity_type: str
    source: SpanSource
    start: int
    end: int
    score: float
    placeholder: str


@dataclass(frozen=True)
class MaskResult:
    """Result of masking Personal Data across all Request messages."""

    messages: list[dict[str, Any]]
    mapping: dict[str, str] = field(default_factory=dict)
    entity_counts: dict[str, int] = field(default_factory=dict)
    total_entities_masked: int = 0
    secrets_redacted: int = 0
    spans: list[MaskedSpan] = field(default_factory=list)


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

    def is_ready(self) -> bool:
        """Return True when the PrivacyEngine and its configured detectors are ready."""
        ...


def _transform_message_content(
    message: dict[str, Any],
    transform: Callable[[str], str],
) -> None:
    """Apply a string transform to OpenAI message content (plain string or multipart text)."""
    content = message.get("content")
    if isinstance(content, str):
        message["content"] = transform(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part["text"] = transform(part["text"])


class DefaultPrivacyEngine:
    """PrivacyEngine combining Layer 1 deterministic/Secret and optional Layer 2 Neural NER."""

    def __init__(
        self,
        detector: DeterministicIndonesianDetector | None = None,
        secret_detector: SecretDetector | None = None,
        neural_detector: NeuralNerDetector | None = None,
    ) -> None:
        self._detector = detector or DeterministicIndonesianDetector()
        self._secret_detector = secret_detector or SecretDetector()
        self._neural_detector = neural_detector

    def is_ready(self) -> bool:
        """Return True when Layer 1 and any configured Layer 2 Neural NER detector are ready."""
        if self._neural_detector is None:
            return True
        try:
            return bool(self._neural_detector.is_ready())
        except Exception as exc:
            logger.warning(
                "privacy_engine_readiness_check_failed error=%s",
                type(exc).__name__,
            )
            return False

    def _detect_layer1(self, text: str) -> list[DetectedSpan]:
        if not text:
            return []
        return [*self._detector.detect(text), *self._secret_detector.detect(text)]

    def _detect_neural(self, text: str) -> list[DetectedSpan]:
        if self._neural_detector is None or not text:
            return []
        try:
            raw_spans = self._neural_detector.detect(text)
        except PrivacyEngineUnavailableError:
            raise
        except Exception as exc:
            raise PrivacyEngineUnavailableError(
                f"Layer 2 Neural NER detection failed: {type(exc).__name__}"
            ) from exc
        return [
            span if span.source == "neural_ner" else replace(span, source="neural_ner")
            for span in raw_spans
        ]

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        strict_block_secrets: bool = False,
    ) -> MaskResult:
        if self._neural_detector is not None and not self.is_ready():
            raise PrivacyEngineUnavailableError("Layer 2 Neural NER detector is not ready.")

        masked_messages = copy.deepcopy(messages)
        value_to_placeholder: dict[tuple[str, str], str] = {}
        placeholder_to_value: dict[str, str] = {}
        secret_to_marker: dict[str, str] = {}
        type_indices: dict[str, int] = {}
        entity_counts: dict[str, int] = {}
        masked_spans: list[MaskedSpan] = []
        total_masked = 0
        secrets_redacted = 0

        def _detect_all(text: str, executor: ThreadPoolExecutor | None) -> list[DetectedSpan]:
            if not text:
                return []
            if executor is None:
                return self._detect_layer1(text)
            layer1_future = executor.submit(self._detect_layer1, text)
            layer2_future = executor.submit(self._detect_neural, text)
            return [*layer1_future.result(), *layer2_future.result()]

        def _run_masking(executor: ThreadPoolExecutor | None) -> None:
            nonlocal total_masked, secrets_redacted

            def sanitize_text(text: str) -> str:
                nonlocal total_masked, secrets_redacted
                all_spans = _detect_all(text, executor)
                if not all_spans:
                    return text

                spans = resolve_overlaps(all_spans)

                parts: list[str] = []
                cursor = 0
                for span in spans:
                    parts.append(text[cursor : span.start])
                    if span.entity_type == SECRET_ENTITY_TYPE:
                        replacement = secret_to_marker.get(span.text)
                        if replacement is None:
                            next_secret_idx = len(secret_to_marker) + 1
                            replacement = f"<REDACTED_SECRET_{next_secret_idx}>"
                            secret_to_marker[span.text] = replacement
                        secrets_redacted += 1
                    else:
                        key = (span.entity_type, span.text)
                        replacement = value_to_placeholder.get(key)
                        if replacement is None:
                            next_index = type_indices.get(span.entity_type, 0) + 1
                            type_indices[span.entity_type] = next_index
                            replacement = f"<IV_{span.entity_type}_{next_index}>"
                            value_to_placeholder[key] = replacement
                            placeholder_to_value[replacement] = span.text

                        entity_counts[span.entity_type] = entity_counts.get(span.entity_type, 0) + 1
                        total_masked += 1

                    masked_spans.append(
                        MaskedSpan(
                            entity_type=span.entity_type,
                            source=span.source,
                            start=span.start,
                            end=span.end,
                            score=span.score,
                            placeholder=replacement,
                        )
                    )
                    parts.append(replacement)
                    cursor = span.end

                parts.append(text[cursor:])
                return "".join(parts)

            for message in masked_messages:
                if isinstance(message, dict):
                    _transform_message_content(message, sanitize_text)

        if self._neural_detector is not None:
            with ThreadPoolExecutor(max_workers=2) as executor:
                _run_masking(executor)
        else:
            _run_masking(None)

        if strict_block_secrets and secrets_redacted > 0:
            raise SecretBlockedError(
                entity_counts=entity_counts,
                secrets_detected=secrets_redacted,
            )

        return MaskResult(
            messages=masked_messages,
            mapping=placeholder_to_value,
            entity_counts=entity_counts,
            total_entities_masked=total_masked,
            secrets_redacted=secrets_redacted,
            spans=masked_spans,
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
        if isinstance(message, dict):
            _transform_message_content(message, lambda text: rehydrate_text(text, mapping))

    return restored
