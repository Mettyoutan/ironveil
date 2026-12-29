"""Shared BIO schema, span-to-token alignment, and entity-level metrics for Track B.2 NER."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

NerEntityType = Literal["PERSON", "ADDRESS"]
NerCategory = Literal["person", "address", "mixed", "hard_negative", "public_per"]
NerLanguage = Literal["id", "en", "mixed"]

VALID_NER_ENTITIES: frozenset[str] = frozenset({"PERSON", "ADDRESS"})

ID2LABEL: dict[int, str] = {
    0: "O",
    1: "B-PERSON",
    2: "I-PERSON",
    3: "B-ADDRESS",
    4: "I-ADDRESS",
}
LABEL2ID: dict[str, int] = {label: idx for idx, label in ID2LABEL.items()}
IGNORE_INDEX = -100


@dataclass(frozen=True)
class NerSpan:
    """Character-level Personal Data span for PERSON or ADDRESS."""

    entity_type: NerEntityType
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class NerSample:
    """Single validated NER training/validation sample."""

    sample_id: str
    text: str
    spans: tuple[NerSpan, ...]
    language: NerLanguage
    category: NerCategory
    source: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "text": self.text,
            "spans": [
                {
                    "entity_type": span.entity_type,
                    "start": span.start,
                    "end": span.end,
                    "text": span.text,
                }
                for span in self.spans
            ],
            "language": self.language,
            "category": self.category,
            "source": self.source,
        }


def validate_ner_spans(
    text: str, spans: Sequence[NerSpan], *, sample_id: str
) -> tuple[NerSpan, ...]:
    """Validate span bounds, exact substring match, and non-overlap."""
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    prev_end = -1
    for span in ordered:
        if span.entity_type not in VALID_NER_ENTITIES:
            raise ValueError(f"{sample_id}: unsupported entity_type {span.entity_type!r}")
        if span.start < 0 or span.end <= span.start or span.end > len(text):
            raise ValueError(
                f"{sample_id}: span [{span.start}, {span.end}) out of range "
                f"for text len {len(text)}"
            )
        actual = text[span.start : span.end]
        if actual != span.text:
            raise ValueError(
                f"{sample_id}: span text mismatch at [{span.start}, {span.end}): "
                f"expected {span.text!r}, got {actual!r}"
            )
        if span.start < prev_end:
            raise ValueError(f"{sample_id}: overlapping spans detected around offset {span.start}")
        prev_end = span.end
    return tuple(ordered)


def parse_ner_sample(row: Mapping[str, Any], *, fallback_id: str) -> NerSample:
    """Parse and validate a JSONL dictionary into a NerSample."""
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{fallback_id}: missing non-empty 'text'")
    sample_id = str(row.get("id") or fallback_id)
    raw_spans = row.get("spans", [])
    if not isinstance(raw_spans, list):
        raise ValueError(f"{sample_id}: 'spans' must be a list")

    parsed_spans: list[NerSpan] = []
    for item in raw_spans:
        if not isinstance(item, Mapping):
            raise ValueError(f"{sample_id}: each span must be an object")
        entity_type = item.get("entity_type")
        start = item.get("start")
        end = item.get("end")
        span_text = item.get("text")
        if (
            entity_type not in ("PERSON", "ADDRESS")
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(span_text, str)
        ):
            raise ValueError(f"{sample_id}: malformed span entry {item!r}")
        parsed_spans.append(
            NerSpan(
                entity_type=entity_type,
                start=start,
                end=end,
                text=span_text,
            )
        )

    validated = validate_ner_spans(text, parsed_spans, sample_id=sample_id)
    raw_lang = row.get("language", "id")
    language: NerLanguage
    if raw_lang == "en":
        language = "en"
    elif raw_lang == "mixed":
        language = "mixed"
    else:
        language = "id"

    raw_cat = row.get("category", "mixed")
    category: NerCategory
    if raw_cat == "person":
        category = "person"
    elif raw_cat == "address":
        category = "address"
    elif raw_cat == "hard_negative":
        category = "hard_negative"
    elif raw_cat == "public_per":
        category = "public_per"
    else:
        category = "mixed"
    source = str(row.get("source", "unknown"))
    return NerSample(
        sample_id=sample_id,
        text=text,
        spans=validated,
        language=language,
        category=category,
        source=source,
    )


def align_char_spans_to_bio_labels(
    text: str,
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[NerSpan],
) -> list[int]:
    """Align character-level NerSpans to tokenizer offset_mapping BIO label IDs.

    Special tokens with (0, 0) or empty offsets receive IGNORE_INDEX (-100).
    Leading/trailing whitespace inside SentencePiece token offsets is trimmed before
    checking span overlap so B-/I- tags align cleanly with exact character boundaries.
    """
    labels: list[int] = []
    started_spans: set[int] = set()

    for raw_start, raw_end in offsets:
        if raw_end <= raw_start:
            labels.append(IGNORE_INDEX)
            continue

        # Trim whitespace inside SentencePiece offsets (e.g. " Budi" -> "Budi")
        t_start = raw_start
        t_end = raw_end
        while t_start < t_end and text[t_start].isspace():
            t_start += 1
        while t_end > t_start and text[t_end - 1].isspace():
            t_end -= 1
        if t_end <= t_start:
            labels.append(LABEL2ID["O"])
            continue

        matched_idx: int | None = None
        best_overlap = 0
        for idx, span in enumerate(spans):
            overlap = min(t_end, span.end) - max(t_start, span.start)
            if overlap > best_overlap:
                best_overlap = overlap
                matched_idx = idx

        if matched_idx is None:
            labels.append(LABEL2ID["O"])
            continue

        span = spans[matched_idx]
        if matched_idx not in started_spans:
            started_spans.add(matched_idx)
            labels.append(LABEL2ID[f"B-{span.entity_type}"])
        else:
            labels.append(LABEL2ID[f"I-{span.entity_type}"])

    return labels


def _extract_bio_entities(label_ids: Sequence[int]) -> set[tuple[str, int, int]]:
    """Extract (entity_type, token_start, token_end) tuples from a BIO label ID sequence."""
    entities: set[tuple[str, int, int]] = set()
    cur_type: str | None = None
    cur_start = 0

    for idx, label_id in enumerate(label_ids):
        tag = ID2LABEL.get(int(label_id), "O")
        if tag.startswith("B-"):
            if cur_type is not None:
                entities.add((cur_type, cur_start, idx))
            cur_type = tag[2:]
            cur_start = idx
        elif tag.startswith("I-"):
            entity = tag[2:]
            if cur_type != entity:
                if cur_type is not None:
                    entities.add((cur_type, cur_start, idx))
                cur_type = entity
                cur_start = idx
        else:
            if cur_type is not None:
                entities.add((cur_type, cur_start, idx))
                cur_type = None

    if cur_type is not None:
        entities.add((cur_type, cur_start, len(label_ids)))
    return entities


def compute_bio_entity_metrics(
    true_label_seqs: Sequence[Sequence[int]],
    pred_label_seqs: Sequence[Sequence[int]],
) -> dict[str, float]:
    """Compute exact entity-level precision, recall, and F1 (micro and per-entity)."""
    if len(true_label_seqs) != len(pred_label_seqs) or not true_label_seqs:
        raise ValueError("true_label_seqs and pred_label_seqs must be non-empty and equal length.")

    tp_by_type: dict[str, int] = {"PERSON": 0, "ADDRESS": 0}
    fp_by_type: dict[str, int] = {"PERSON": 0, "ADDRESS": 0}
    fn_by_type: dict[str, int] = {"PERSON": 0, "ADDRESS": 0}

    for true_seq, pred_seq in zip(true_label_seqs, pred_label_seqs, strict=True):
        filtered_true: list[int] = []
        filtered_pred: list[int] = []
        for t_id, p_id in zip(true_seq, pred_seq, strict=True):
            if int(t_id) == IGNORE_INDEX:
                continue
            filtered_true.append(int(t_id))
            filtered_pred.append(int(p_id))

        gold = _extract_bio_entities(filtered_true)
        pred = _extract_bio_entities(filtered_pred)
        for entity_type in ("PERSON", "ADDRESS"):
            g_set = {e for e in gold if e[0] == entity_type}
            p_set = {e for e in pred if e[0] == entity_type}
            tp_by_type[entity_type] += len(g_set & p_set)
            fp_by_type[entity_type] += len(p_set - g_set)
            fn_by_type[entity_type] += len(g_set - p_set)

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return round(prec, 6), round(rec, 6), round(f1, 6)

    p_prec, p_rec, p_f1 = _prf(tp_by_type["PERSON"], fp_by_type["PERSON"], fn_by_type["PERSON"])
    a_prec, a_rec, a_f1 = _prf(tp_by_type["ADDRESS"], fp_by_type["ADDRESS"], fn_by_type["ADDRESS"])
    total_tp = sum(tp_by_type.values())
    total_fp = sum(fp_by_type.values())
    total_fn = sum(fn_by_type.values())
    m_prec, m_rec, m_f1 = _prf(total_tp, total_fp, total_fn)

    return {
        "precision": m_prec,
        "recall": m_rec,
        "f1": m_f1,
        "person_precision": p_prec,
        "person_recall": p_rec,
        "person_f1": p_f1,
        "address_precision": a_prec,
        "address_recall": a_rec,
        "address_f1": a_f1,
    }
