"""Synthetic Indonesian evaluation dataset schema, loader, and validator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ironveil.eval.metrics import EvalSpan

VALID_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "NIK",
        "NPWP",
        "PHONE",
        "PAYMENT_CARD",
        "PERSON",
        "ADDRESS",
        "SECRET",
    }
)

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "structured_personal_data",
        "unstructured_personal_data",
        "secret",
        "mixed",
        "hard_negative",
    }
)

DEFAULT_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "datasets"
    / "v1_indonesian_synthetic.jsonl"
)

V2_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "datasets"
    / "v2_indonesian_synthetic.jsonl"
)

V2_HOLDOUT_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[3] / "benchmarks" / "datasets" / "v2_indonesian_holdout.jsonl"
)


class DatasetValidationError(ValueError):
    """Raised when an evaluation dataset file contains malformed or invalid annotations."""


@dataclass(frozen=True)
class GroundTruthSpan:
    """Validated ground-truth Sensitive Entity span in a synthetic sample."""

    entity_type: str
    start: int
    end: int
    text: str

    def to_eval_span(self) -> EvalSpan:
        return EvalSpan(entity_type=self.entity_type, start=self.start, end=self.end)


@dataclass(frozen=True)
class DatasetSample:
    """Single validated JSONL sample from an evaluation dataset."""

    sample_id: str
    category: str
    text: str
    spans: tuple[GroundTruthSpan, ...]

    @property
    def is_hard_negative(self) -> bool:
        return self.category == "hard_negative"

    def eval_spans(self) -> tuple[EvalSpan, ...]:
        return tuple(span.to_eval_span() for span in self.spans)


def _validate_span(raw_span: Any, *, text: str, sample_id: str, line_no: int) -> GroundTruthSpan:
    if not isinstance(raw_span, dict):
        raise DatasetValidationError(f"Line {line_no} ({sample_id}): span must be an object.")

    entity_type = raw_span.get("entity_type")
    start = raw_span.get("start")
    end = raw_span.get("end")
    span_text = raw_span.get("text")

    if not isinstance(entity_type, str) or entity_type not in VALID_ENTITY_TYPES:
        raise DatasetValidationError(
            f"Line {line_no} ({sample_id}): unsupported entity_type {entity_type!r}."
        )
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        raise DatasetValidationError(
            f"Line {line_no} ({sample_id}): start and end must be integers."
        )
    if start < 0 or end <= start or end > len(text):
        raise DatasetValidationError(
            f"Line {line_no} ({sample_id}): span bounds [{start}, {end}) out of range "
            f"for text length {len(text)}."
        )
    if not isinstance(span_text, str):
        raise DatasetValidationError(f"Line {line_no} ({sample_id}): span text must be a string.")
    actual = text[start:end]
    if actual != span_text:
        raise DatasetValidationError(
            f"Line {line_no} ({sample_id}): span substring mismatch at [{start}, {end}): "
            f"expected {span_text!r}, got {actual!r}."
        )

    return GroundTruthSpan(entity_type=entity_type, start=start, end=end, text=span_text)


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[DatasetSample]:
    """Load and strictly validate a JSONL evaluation dataset."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetValidationError(f"Dataset file not found: {dataset_path}")

    samples: list[DatasetSample] = []
    seen_ids: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"Line {line_no}: invalid JSON ({exc.msg}).") from exc

            if not isinstance(record, dict):
                raise DatasetValidationError(f"Line {line_no}: row must be a JSON object.")

            sample_id = record.get("id")
            category = record.get("category")
            text = record.get("text")
            raw_spans = record.get("spans")

            if not isinstance(sample_id, str) or not sample_id.strip():
                raise DatasetValidationError(f"Line {line_no}: missing non-empty string 'id'.")
            if sample_id in seen_ids:
                raise DatasetValidationError(f"Line {line_no}: duplicate sample id {sample_id!r}.")
            seen_ids.add(sample_id)

            if not isinstance(category, str) or category not in VALID_CATEGORIES:
                raise DatasetValidationError(
                    f"Line {line_no} ({sample_id}): unsupported category {category!r}."
                )
            if not isinstance(text, str) or not text.strip():
                raise DatasetValidationError(
                    f"Line {line_no} ({sample_id}): 'text' must be a non-empty string."
                )
            if not isinstance(raw_spans, list):
                raise DatasetValidationError(f"Line {line_no} ({sample_id}): 'spans' must be list.")

            if category == "hard_negative" and raw_spans:
                raise DatasetValidationError(
                    f"Line {line_no} ({sample_id}): hard_negative sample must have empty spans."
                )

            validated_spans = [
                _validate_span(item, text=text, sample_id=sample_id, line_no=line_no)
                for item in raw_spans
            ]
            validated_spans.sort(key=lambda s: (s.start, s.end))

            for prev, curr in zip(validated_spans, validated_spans[1:], strict=False):
                if curr.start < prev.end:
                    raise DatasetValidationError(
                        f"Line {line_no} ({sample_id}): overlapping ground-truth spans "
                        f"[{prev.start}, {prev.end}) and [{curr.start}, {curr.end})."
                    )

            samples.append(
                DatasetSample(
                    sample_id=sample_id,
                    category=category,
                    text=text,
                    spans=tuple(validated_spans),
                )
            )

    if not samples:
        raise DatasetValidationError(f"Dataset file is empty: {dataset_path}")

    return samples
