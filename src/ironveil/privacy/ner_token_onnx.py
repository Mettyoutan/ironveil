"""Layer 2 Neural NER adapter backed by a BIO token-classification ONNX model."""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from ironveil.privacy.ner_onnx import _resolve_onnx_model_file
from ironveil.privacy.postprocess import postprocess_neural_spans
from ironveil.privacy.primitives import (
    DetectedSpan,
    PrivacyEngineUnavailableError,
    resolve_overlaps,
)

logger = logging.getLogger("ironveil.privacy.ner_token_onnx")

DEFAULT_TOKEN_NER_MODEL_ID = "Metiutan/ironveil-mdeberta-v3-ner-v2"
DEFAULT_TOKEN_NER_ONNX_FILE = "onnx/model.onnx"
DEFAULT_TOKEN_NER_ID2LABEL: dict[str, str] = {
    "0": "O",
    "1": "B-PERSON",
    "2": "I-PERSON",
    "3": "B-ADDRESS",
    "4": "I-ADDRESS",
}
_DEFAULT_MAX_LENGTH = 512
_SUPPORTED_ENTITY_TYPES: frozenset[str] = frozenset({"PERSON", "ADDRESS"})


@dataclass(frozen=True)
class TokenPredictionBatch:
    """Single-sequence token offsets, raw logits, and integer label mapping."""

    offsets: Sequence[tuple[int, int]]
    logits: Sequence[Sequence[float]]
    id2label: Mapping[int, str]


class _TokenClassificationRunner(Protocol):
    """Minimal inference runner seam used by TokenClassificationNerOnnxDetector."""

    def predict_token_logits(self, text: str) -> TokenPredictionBatch: ...


TokenClassificationNerLoader = Callable[[str, str, bool], _TokenClassificationRunner]


_BioPrefix = Literal["O", "B", "I"]
_DecodedTokenKind = Literal["SPECIAL", "WS", "O", "B", "I"]


@dataclass(frozen=True, slots=True)
class _DecodedToken:
    start: int
    end: int
    kind: _DecodedTokenKind
    entity: str | None = None
    prob: float = 0.0


def _parse_bio_tag(raw_label: str) -> tuple[_BioPrefix, str | None]:
    normalized = raw_label.strip().upper()
    if normalized == "O" or not normalized:
        return ("O", None)
    if "-" in normalized:
        prefix, entity = normalized.split("-", 1)
        if entity in _SUPPORTED_ENTITY_TYPES:
            if prefix == "B":
                return ("B", entity)
            if prefix == "I":
                return ("I", entity)
    return ("O", None)


def _resolve_bio_id2label(config_path: Path) -> dict[int, str]:
    """Load and validate BIO id2label mapping from config.json (Fail-Closed)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Token NER model config.json not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse Token NER config.json: {type(exc).__name__}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("Token NER config.json root must be a JSON object.")

    raw_id2label = raw.get("id2label")
    if not isinstance(raw_id2label, Mapping) or not raw_id2label:
        raise ValueError("Token NER config.json is missing a non-empty id2label mapping.")

    parsed: dict[int, str] = {}
    found_entities: set[str] = set()
    has_outside = False
    for key, value in raw_id2label.items():
        if not isinstance(value, str):
            continue
        try:
            idx = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer label index in id2label: {key!r}") from exc
        tag = value.strip().upper()
        parsed[idx] = tag
        prefix, entity = _parse_bio_tag(tag)
        if prefix == "O" and tag == "O":
            has_outside = True
        elif entity is not None:
            found_entities.add(entity)

    if not has_outside:
        raise ValueError("Token NER config.json id2label must define an 'O' label.")
    missing = _SUPPORTED_ENTITY_TYPES - found_entities
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(
            f"Token NER config.json id2label is missing required BIO labels for: {missing_str}."
        )
    return parsed


def _softmax_argmax(logits: Sequence[float]) -> tuple[int, float]:
    values = [float(v) for v in logits]
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Model returned empty or non-finite token logits.")

    best_idx = 0
    best_logit = values[0]
    for idx in range(1, len(values)):
        if values[idx] > best_logit:
            best_logit = values[idx]
            best_idx = idx

    exps = [math.exp(v - best_logit) for v in values]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Softmax denominator is non-finite.")
    return best_idx, exps[best_idx] / total


def _trim_span_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    text_len = len(text)
    clamped_start = max(0, min(start, text_len))
    clamped_end = max(0, min(end, text_len))
    if clamped_end <= clamped_start:
        return None
    while clamped_start < clamped_end and text[clamped_start].isspace():
        clamped_start += 1
    while clamped_end > clamped_start and text[clamped_end - 1].isspace():
        clamped_end -= 1
    if clamped_end <= clamped_start:
        return None
    return clamped_start, clamped_end


def _align_word_boundaries(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Align span bounds with enclosing alphanumeric word boundaries.

    Multi-word spans with a mid-word edge expand outward to the enclosing word
    boundary; single-word mid-word fragments return None and are dropped.
    """
    snapped_start, snapped_end = start, end
    while snapped_start > 0 and text[snapped_start].isalnum() and text[snapped_start - 1].isalnum():
        snapped_start -= 1
    while (
        snapped_end < len(text) and text[snapped_end - 1].isalnum() and text[snapped_end].isalnum()
    ):
        snapped_end += 1
    if (snapped_start != start or snapped_end != end) and not any(
        ch.isspace() for ch in text[start:end]
    ):
        return None
    return snapped_start, snapped_end


def _decode_bio_spans(
    text: str,
    batch: TokenPredictionBatch,
    *,
    threshold: float,
) -> list[DetectedSpan]:
    """Decode BIO token-level logits into character-aligned DetectedSpan instances."""
    if len(batch.offsets) != len(batch.logits):
        raise ValueError(
            f"Token offsets length ({len(batch.offsets)}) does not match "
            f"logits length ({len(batch.logits)})."
        )

    decoded_tokens: list[_DecodedToken] = []
    for (raw_start, raw_end), token_logits in zip(batch.offsets, batch.logits, strict=True):
        # Special tokens ([CLS], [SEP], [PAD]) carry (0, 0) or empty offsets.
        if raw_end <= raw_start:
            decoded_tokens.append(_DecodedToken(0, 0, "SPECIAL"))
            continue
        # SentencePiece can emit standalone whitespace tokens labeled 'O' between
        # consecutive words of the same entity (e.g. B-PERSON, (' ', O), I-PERSON).
        if text[raw_start:raw_end].isspace():
            decoded_tokens.append(_DecodedToken(raw_start, raw_end, "WS"))
            continue
        pred_idx, prob = _softmax_argmax(token_logits)
        raw_label = batch.id2label.get(pred_idx, "O")
        prefix, entity = _parse_bio_tag(raw_label)
        decoded_tokens.append(_DecodedToken(raw_start, raw_end, prefix, entity, prob))

    spans: list[DetectedSpan] = []
    cur_entity: str | None = None
    cur_start: int = 0
    cur_end: int = 0
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_entity, cur_start, cur_end, cur_scores
        if cur_entity is None or not cur_scores:
            cur_entity = None
            cur_scores = []
            return
        mean_score = sum(cur_scores) / len(cur_scores)
        if mean_score >= threshold:
            trimmed = _trim_span_bounds(text, cur_start, cur_end)
            if trimmed is not None:
                aligned = _align_word_boundaries(text, trimmed[0], trimmed[1])
                if aligned is not None:
                    s_start, s_end = aligned
                    spans.append(
                        DetectedSpan(
                            entity_type=cur_entity,
                            start=s_start,
                            end=s_end,
                            score=mean_score,
                            text=text[s_start:s_end],
                            source="neural_ner",
                        )
                    )
        cur_entity = None
        cur_scores = []

    for idx, token in enumerate(decoded_tokens):
        if token.kind == "SPECIAL":
            _flush()
            continue

        if token.kind == "WS":
            if cur_entity is not None:
                next_idx = idx + 1
                while next_idx < len(decoded_tokens) and decoded_tokens[next_idx].kind == "WS":
                    next_idx += 1
                if (
                    next_idx < len(decoded_tokens)
                    and decoded_tokens[next_idx].kind == "I"
                    and decoded_tokens[next_idx].entity == cur_entity
                ):
                    continue
            _flush()
            continue

        if token.kind == "O" or token.entity is None:
            _flush()
            continue

        if token.kind == "B":
            # Merge zero-gap same-word subword continuations of the same entity type.
            if cur_entity == token.entity and token.start == cur_end:
                cur_end = token.end
                cur_scores.append(token.prob)
            else:
                _flush()
                cur_entity = token.entity
                cur_start = token.start
                cur_end = token.end
                cur_scores = [token.prob]
        else:  # token.kind == "I"
            if cur_entity == token.entity:
                cur_end = max(cur_end, token.end)
                cur_scores.append(token.prob)
            else:
                _flush()
                cur_entity = token.entity
                cur_start = token.start
                cur_end = token.end
                cur_scores = [token.prob]

    _flush()
    return spans


class _DefaultTokenClassificationRunner:
    """Production ONNX Runtime + HuggingFace fast-tokenizer runner for BIO token classification."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        session: Any,
        id2label: dict[int, str],
        max_length: int = _DEFAULT_MAX_LENGTH,
    ) -> None:
        self._tokenizer = tokenizer
        self._session = session
        self._id2label = id2label
        self._max_length = max_length
        self._input_names = {inp.name for inp in session.get_inputs()}

    def predict_token_logits(self, text: str) -> TokenPredictionBatch:
        import numpy as np

        encoded = self._tokenizer(
            text,
            return_tensors="np",
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=self._max_length,
            stride=64,
            padding=True,
        )
        raw_offsets = encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping", None)
        feeds = {
            name: np.asarray(value, dtype=np.int64)
            for name, value in encoded.items()
            if name in self._input_names
        }
        outputs = self._session.run(None, feeds)
        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim == 2:
            logits = logits[np.newaxis, :, :]
        elif logits.ndim != 3:
            raise ValueError(f"Unexpected token logits rank: {logits.ndim}")

        offsets_arr = np.asarray(raw_offsets)
        if offsets_arr.ndim == 2:
            offsets_arr = offsets_arr[np.newaxis, :, :]
        elif offsets_arr.ndim != 3:
            raise ValueError(f"Unexpected offset_mapping rank: {offsets_arr.ndim}")

        merged_offsets: list[tuple[int, int]] = []
        merged_logits: list[tuple[float, ...]] = []
        last_covered_end = 0

        for win_idx in range(logits.shape[0]):
            win_offsets = offsets_arr[win_idx].tolist()
            win_logits = logits[win_idx].tolist()
            for pair, row in zip(win_offsets, win_logits, strict=True):
                start, end = int(pair[0]), int(pair[1])
                if end <= start:
                    # Skip special/padding tokens ([CLS], [SEP], [PAD]) so window boundaries
                    # do not inject synthetic SPECIAL flushes that split straddling entities.
                    continue
                if win_idx > 0 and start < last_covered_end:
                    continue
                merged_offsets.append((start, end))
                merged_logits.append(tuple(float(v) for v in row))
                if end > last_covered_end:
                    last_covered_end = end

        return TokenPredictionBatch(
            offsets=tuple(merged_offsets),
            logits=tuple(merged_logits),
            id2label=self._id2label,
        )


def _default_token_ner_loader(
    source: str,
    onnx_model_file: str,
    local_files_only: bool,
) -> _TokenClassificationRunner:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        local_files_only=local_files_only,
        use_fast=True,
    )

    if local_files_only:
        base = Path(source)
        model_file = base / onnx_model_file
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {model_file}")
        config_file = base / "config.json"
    else:
        model_file = Path(
            hf_hub_download(
                repo_id=source,
                filename=onnx_model_file,
                local_files_only=False,
            )
        )
        config_file = Path(
            hf_hub_download(
                repo_id=source,
                filename="config.json",
                local_files_only=False,
            )
        )

    id2label = _resolve_bio_id2label(config_file)
    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    return _DefaultTokenClassificationRunner(
        tokenizer=tokenizer,
        session=session,
        id2label=id2label,
    )


class TokenClassificationNerOnnxDetector:
    """Production Layer 2 Neural NER adapter backed by a BIO token-classification ONNX model."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_TOKEN_NER_MODEL_ID,
        model_path: str | Path | None = None,
        threshold: float = 0.5,
        onnx_model_file: str | None = None,
        model_loader: TokenClassificationNerLoader | None = None,
        postprocess: bool = True,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self._model_id = model_id
        self._model_path = str(model_path) if model_path is not None else None
        self._threshold = float(threshold)
        self._postprocess = bool(postprocess)
        self._onnx_model_file = _resolve_onnx_model_file(
            model_path=model_path,
            explicit_file=onnx_model_file,
        )
        self._lock = threading.Lock()
        self._runner: _TokenClassificationRunner | None = None
        self._error_type: str | None = None

        loader = model_loader or _default_token_ner_loader
        source = self._model_path if self._model_path is not None else self._model_id
        local_files_only = self._model_path is not None

        try:
            self._runner = loader(source, self._onnx_model_file, local_files_only)
        except Exception as exc:  # noqa: BLE001
            self._error_type = type(exc).__name__
            logger.warning(
                "token_ner_onnx_load_failed source=%s local_only=%s error=%s",
                source,
                local_files_only,
                self._error_type,
            )

    def is_ready(self) -> bool:
        with self._lock:
            return self._runner is not None and self._error_type is None

    def detect(self, text: str) -> list[DetectedSpan]:
        with self._lock:
            if self._runner is None or self._error_type is not None:
                raise PrivacyEngineUnavailableError(
                    "Token-classification ONNX NER detector is unavailable "
                    f"({self._error_type or 'uninitialized'})."
                )
            if not text:
                return []

            try:
                batch = self._runner.predict_token_logits(text)
                spans = _decode_bio_spans(text, batch, threshold=self._threshold)
            except PrivacyEngineUnavailableError as exc:
                self._error_type = type(exc).__name__
                raise
            except Exception as exc:
                error_type = type(exc).__name__
                self._error_type = error_type
                logger.warning("token_ner_onnx_inference_failed error=%s", error_type)
                raise PrivacyEngineUnavailableError(
                    f"Token-classification ONNX NER inference failed: {error_type}"
                ) from exc

        if self._postprocess:
            try:
                spans = postprocess_neural_spans(text, spans)
            except Exception as exc:
                error_type = type(exc).__name__
                logger.warning("token_ner_onnx_postprocess_failed error=%s", error_type)
                raise PrivacyEngineUnavailableError(
                    f"Token-classification ONNX NER post-processing failed: {error_type}"
                ) from exc

        return resolve_overlaps(spans)
