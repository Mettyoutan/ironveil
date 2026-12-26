"""Layer 2 Neural NER protocol and offline fake adapter."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Protocol

from ironveil.privacy.deterministic import DetectedSpan, resolve_overlaps


class NeuralNerDetector(Protocol):
    """Boundary for Layer 2 neural NER detection (PERSON, ADDRESS)."""

    def detect(self, text: str) -> list[DetectedSpan]:
        """Detect unstructured Personal Data spans in a single text string."""
        ...

    def is_ready(self) -> bool:
        """Return True when the detector is initialized and healthy."""
        ...


class FakeNeuralNerDetector:
    """Lightweight offline NeuralNerDetector adapter for unit and integration tests."""

    def __init__(
        self,
        *,
        entities: Mapping[str, str] | None = None,
        spans_fn: Callable[[str], list[DetectedSpan]] | None = None,
        ready: bool = True,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
        score: float = 0.90,
    ) -> None:
        self._entities = dict(entities or {})
        self._spans_fn = spans_fn
        self._ready = ready
        self._error = error
        self._delay_seconds = delay_seconds
        self._score = score

    def is_ready(self) -> bool:
        return self._ready

    def detect(self, text: str) -> list[DetectedSpan]:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        if not text:
            return []

        if self._spans_fn is not None:
            return [replace(span, source="neural_ner") for span in self._spans_fn(text)]

        candidates: list[DetectedSpan] = []
        for phrase, entity_type in self._entities.items():
            if not phrase:
                continue
            search_from = 0
            while True:
                idx = text.find(phrase, search_from)
                if idx == -1:
                    break
                end = idx + len(phrase)
                candidates.append(
                    DetectedSpan(
                        entity_type=entity_type,
                        start=idx,
                        end=end,
                        score=self._score,
                        text=text[idx:end],
                        source="neural_ner",
                    )
                )
                search_from = end

        return resolve_overlaps(candidates)
