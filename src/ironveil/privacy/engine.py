"""PrivacyEngine public seam and non-streaming Rehydration helpers."""

from __future__ import annotations

import copy
import logging
import re
import threading
import weakref
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Self

from ironveil.privacy.deterministic import DeterministicIndonesianDetector
from ironveil.privacy.ner_onnx import NeuralNerDetector
from ironveil.privacy.primitives import (
    PLACEHOLDER_PATTERN,
    SECRET_ENTITY_TYPE,
    DetectedSpan,
    MaskedSpan,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    format_placeholder,
    format_secret_marker,
    normalize_placeholder,
    normalize_placeholder_mapping,
    resolve_overlaps,
)
from ironveil.privacy.secrets import SecretDetector

logger = logging.getLogger("ironveil.privacy")

DEFAULT_EXECUTOR_MAX_WORKERS = 4


def _shutdown_executor_quietly(executor: ThreadPoolExecutor) -> None:
    executor.shutdown(wait=False, cancel_futures=True)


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


@dataclass(frozen=True)
class _TextSegment:
    container: dict[str, Any]
    key: str
    text: str


def _extract_text_segments(messages: list[dict[str, Any]]) -> list[_TextSegment]:
    """Extract all text segments from OpenAI messages[] in deterministic traversal order."""
    segments: list[_TextSegment] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            segments.append(_TextSegment(container=message, key="content", text=content))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    segments.append(_TextSegment(container=part, key="text", text=part["text"]))
    return segments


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
        *,
        max_workers: int = DEFAULT_EXECUTOR_MAX_WORKERS,
    ) -> None:
        if max_workers < 2:
            raise ValueError("max_workers must be at least 2.")
        self._detector = detector or DeterministicIndonesianDetector()
        self._secret_detector = secret_detector or SecretDetector()
        self._neural_detector = neural_detector
        self._max_workers = max_workers
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._executor_finalizer: weakref.finalize | None = None
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        """Shut down the owned thread-pool executor cleanly (idempotent)."""
        with self._executor_lock:
            self._closed = True
            executor = self._executor
            self._executor = None
            finalizer = self._executor_finalizer
            self._executor_finalizer = None

        if finalizer is not None:
            finalizer.detach()
        if executor is not None:
            executor.shutdown(wait=True)

    def _acquire_executor(self) -> tuple[ThreadPoolExecutor, bool]:
        with self._executor_lock:
            if self._closed:
                return (
                    ThreadPoolExecutor(
                        max_workers=self._max_workers,
                        thread_name_prefix="ironveil-privacy-fallback",
                    ),
                    True,
                )
            if self._executor is None:
                executor = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="ironveil-privacy",
                )
                self._executor = executor
                self._executor_finalizer = weakref.finalize(
                    self,
                    _shutdown_executor_quietly,
                    executor,
                )
            return self._executor, False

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

    def _detect_segments(self, segments: list[_TextSegment]) -> list[list[DetectedSpan]]:
        spans_by_segment: list[list[DetectedSpan]] = [[] for _ in segments]
        non_empty = [(idx, seg.text) for idx, seg in enumerate(segments) if seg.text]
        if not non_empty:
            return spans_by_segment

        if self._neural_detector is None:
            for idx, text in non_empty:
                spans_by_segment[idx] = self._detect_layer1(text)
            return spans_by_segment

        executor, ephemeral = self._acquire_executor()
        try:
            submitted: list[tuple[int, Future[list[DetectedSpan]], Future[list[DetectedSpan]]]] = []
            all_futures: list[Future[list[DetectedSpan]]] = []
            for idx, text in non_empty:
                layer1_future = executor.submit(self._detect_layer1, text)
                layer2_future = executor.submit(self._detect_neural, text)
                submitted.append((idx, layer1_future, layer2_future))
                all_futures.extend((layer1_future, layer2_future))

            done, not_done = wait(all_futures, return_when=FIRST_EXCEPTION)
            for future in done:
                exc = future.exception()
                if exc is not None:
                    for pending in not_done:
                        pending.cancel()
                    raise exc

            for idx, layer1_future, layer2_future in submitted:
                spans_by_segment[idx] = [*layer1_future.result(), *layer2_future.result()]
        except BaseException:
            if ephemeral:
                executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            if ephemeral:
                executor.shutdown(wait=True)

        return spans_by_segment

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        strict_block_secrets: bool = False,
    ) -> MaskResult:
        if self._neural_detector is not None and not self.is_ready():
            raise PrivacyEngineUnavailableError("Layer 2 Neural NER detector is not ready.")

        masked_messages = copy.deepcopy(messages)
        segments = _extract_text_segments(masked_messages)
        spans_by_segment = self._detect_segments(segments)

        value_to_placeholder: dict[tuple[str, str], str] = {}
        placeholder_to_value: dict[str, str] = {}
        secret_to_marker: dict[str, str] = {}
        type_indices: dict[str, int] = {}
        entity_counts: dict[str, int] = {}
        masked_spans: list[MaskedSpan] = []
        total_masked = 0
        secrets_redacted = 0

        for seg, all_spans in zip(segments, spans_by_segment, strict=True):
            if not all_spans:
                continue

            spans = resolve_overlaps(all_spans)
            text = seg.text
            parts: list[str] = []
            cursor = 0
            for span in spans:
                parts.append(text[cursor : span.start])
                if span.entity_type == SECRET_ENTITY_TYPE:
                    replacement = secret_to_marker.get(span.text)
                    if replacement is None:
                        next_secret_idx = len(secret_to_marker) + 1
                        replacement = format_secret_marker(next_secret_idx)
                        secret_to_marker[span.text] = replacement
                    secrets_redacted += 1
                else:
                    key = (span.entity_type, span.text)
                    replacement = value_to_placeholder.get(key)
                    if replacement is None:
                        next_index = type_indices.get(span.entity_type, 0) + 1
                        type_indices[span.entity_type] = next_index
                        replacement = format_placeholder(span.entity_type, next_index)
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
            seg.container[seg.key] = "".join(parts)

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

    normalized = normalize_placeholder_mapping(mapping)

    def _replace(match: re.Match[str]) -> str:
        placeholder = match.group(0)
        return normalized.get(normalize_placeholder(placeholder), placeholder)

    return PLACEHOLDER_PATTERN.sub(_replace, text)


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
