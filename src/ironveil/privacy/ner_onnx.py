"""Layer 2 Neural NER protocol, GLiNER ONNX adapter, and offline fake adapter."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, cast

from ironveil.privacy.postprocess import postprocess_neural_spans
from ironveil.privacy.primitives import (
    DetectedSpan,
    PrivacyEngineUnavailableError,
    resolve_overlaps,
)

logger = logging.getLogger("ironveil.privacy.ner_onnx")

DEFAULT_GLINER_MODEL_ID = "onnx-community/gliner_multi-v2.1"
DEFAULT_GLINER_ONNX_FILE = "onnx/model.onnx"
_GLINER_QUERY_LABELS: tuple[str, ...] = ("person", "address")
_LABEL_TO_CANONICAL: dict[str, str] = {
    "person": "PERSON",
    "address": "ADDRESS",
}


class NeuralNerDetector(Protocol):
    """Boundary for Layer 2 neural NER detection (PERSON, ADDRESS)."""

    def detect(self, text: str) -> list[DetectedSpan]:
        """Detect unstructured Personal Data spans in a single text string."""
        ...

    def is_ready(self) -> bool:
        """Return True when the detector is initialized and healthy."""
        ...


class _GlinerModel(Protocol):
    """Minimal subset of GLiNER used by GlinerOnnxDetector."""

    def predict_entities(
        self,
        text: str,
        labels: Sequence[str],
        *,
        threshold: float = 0.5,
    ) -> list[dict[str, Any]]: ...


GlinerModelLoader = Callable[[str, str, bool], _GlinerModel]


def _default_gliner_loader(
    source: str,
    onnx_model_file: str,
    local_files_only: bool,
) -> _GlinerModel:
    from gliner import GLiNER

    model = GLiNER.from_pretrained(
        source,
        load_onnx_model=True,
        onnx_model_file=onnx_model_file,
        load_tokenizer=True,
        local_files_only=local_files_only,
    )
    return cast(_GlinerModel, model)


def _resolve_onnx_model_file(
    *,
    model_path: str | Path | None,
    explicit_file: str | None,
) -> str:
    if explicit_file:
        return explicit_file
    if model_path is not None:
        base = Path(model_path)
        if (base / DEFAULT_GLINER_ONNX_FILE).is_file():
            return DEFAULT_GLINER_ONNX_FILE
        if (base / "model.onnx").is_file():
            return "model.onnx"
    return DEFAULT_GLINER_ONNX_FILE


def _normalize_label(raw_label: Any) -> str | None:
    if not isinstance(raw_label, str):
        return None
    return _LABEL_TO_CANONICAL.get(raw_label.strip().lower())


class GlinerOnnxDetector:
    """Production Layer 2 Neural NER adapter backed by GLiNER ONNX Runtime."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_GLINER_MODEL_ID,
        model_path: str | Path | None = None,
        threshold: float = 0.5,
        onnx_model_file: str | None = None,
        model_loader: GlinerModelLoader | None = None,
        postprocess: bool = True,
    ) -> None:
        self._model_id = model_id
        self._model_path = str(model_path) if model_path is not None else None
        self._threshold = float(threshold)
        self._postprocess = bool(postprocess)
        self._onnx_model_file = _resolve_onnx_model_file(
            model_path=model_path,
            explicit_file=onnx_model_file,
        )
        self._lock = threading.Lock()
        self._model: _GlinerModel | None = None
        self._error_type: str | None = None

        loader = model_loader or _default_gliner_loader
        source = self._model_path if self._model_path is not None else self._model_id
        local_files_only = self._model_path is not None

        try:
            self._model = loader(source, self._onnx_model_file, local_files_only)
        except Exception as exc:
            self._error_type = type(exc).__name__
            logger.warning(
                "gliner_onnx_load_failed source=%s local_only=%s error=%s",
                source,
                local_files_only,
                self._error_type,
            )

    def is_ready(self) -> bool:
        with self._lock:
            return self._model is not None and self._error_type is None

    def detect(self, text: str) -> list[DetectedSpan]:
        with self._lock:
            if self._model is None or self._error_type is not None:
                raise PrivacyEngineUnavailableError(
                    f"GLiNER ONNX detector is unavailable ({self._error_type or 'uninitialized'})."
                )
            if not text:
                return []

            try:
                raw_entities = self._model.predict_entities(
                    text,
                    list(_GLINER_QUERY_LABELS),
                    threshold=self._threshold,
                )
            except PrivacyEngineUnavailableError as exc:
                self._error_type = type(exc).__name__
                raise
            except Exception as exc:
                error_type = type(exc).__name__
                self._error_type = error_type
                logger.warning("gliner_onnx_inference_failed error=%s", error_type)
                raise PrivacyEngineUnavailableError(
                    f"GLiNER ONNX inference failed: {error_type}"
                ) from exc

        spans: list[DetectedSpan] = []
        text_len = len(text)
        for entity in raw_entities:
            if not isinstance(entity, Mapping):
                continue
            canonical_type = _normalize_label(entity.get("label"))
            if canonical_type is None:
                continue

            raw_start = entity.get("start")
            raw_end = entity.get("end")
            raw_score = entity.get("score")
            if (
                not isinstance(raw_start, int)
                or not isinstance(raw_end, int)
                or not isinstance(raw_score, int | float)
            ):
                continue

            score = float(raw_score)
            if score < self._threshold:
                continue
            if raw_start < 0 or raw_end <= raw_start or raw_end > text_len:
                continue

            spans.append(
                DetectedSpan(
                    entity_type=canonical_type,
                    start=raw_start,
                    end=raw_end,
                    score=score,
                    text=text[raw_start:raw_end],
                    source="neural_ner",
                )
            )

        if self._postprocess:
            try:
                spans = postprocess_neural_spans(text, spans)
            except PrivacyEngineUnavailableError:
                raise
            except Exception as exc:
                error_type = type(exc).__name__
                logger.warning("gliner_onnx_postprocess_failed error=%s", error_type)
                raise PrivacyEngineUnavailableError(
                    f"GLiNER ONNX post-processing failed: {error_type}"
                ) from exc

        return resolve_overlaps(spans)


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
