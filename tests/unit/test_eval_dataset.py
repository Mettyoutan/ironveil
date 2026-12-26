"""Dataset loader and versioned synthetic Indonesian dataset validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ironveil.eval.dataset import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    load_dataset,
)
from ironveil.privacy.deterministic import is_valid_kemendagri_nik, is_valid_luhn

_REQUIRED_ENTITY_TYPES = frozenset(
    {"NIK", "NPWP", "PHONE", "PAYMENT_CARD", "PERSON", "ADDRESS", "SECRET"}
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_load_dataset_rejects_span_substring_mismatch(tmp_path: Path) -> None:
    dataset_file = _write_jsonl(
        tmp_path / "bad_offset.jsonl",
        [
            {
                "id": "bad-1",
                "category": "structured_personal_data",
                "text": "NIK nasabah 3273011508920001 terdaftar.",
                "spans": [
                    {
                        "entity_type": "NIK",
                        "start": 12,
                        "end": 27,  # off by 1
                        "text": "3273011508920001",
                    }
                ],
            }
        ],
    )
    with pytest.raises(DatasetValidationError, match="substring"):
        load_dataset(dataset_file)


def test_load_dataset_rejects_overlapping_ground_truth_spans(tmp_path: Path) -> None:
    dataset_file = _write_jsonl(
        tmp_path / "overlap.jsonl",
        [
            {
                "id": "overlap-1",
                "category": "unstructured_personal_data",
                "text": "Nama Budi Santoso.",
                "spans": [
                    {"entity_type": "PERSON", "start": 5, "end": 17, "text": "Budi Santoso"},
                    {"entity_type": "PERSON", "start": 10, "end": 17, "text": "Santoso"},
                ],
            }
        ],
    )
    with pytest.raises(DatasetValidationError, match="overlap"):
        load_dataset(dataset_file)


def test_load_dataset_rejects_unknown_entity_type_and_duplicate_id(tmp_path: Path) -> None:
    bad_entity = _write_jsonl(
        tmp_path / "bad_entity.jsonl",
        [
            {
                "id": "e1",
                "category": "unstructured_personal_data",
                "text": "PT Nusantara Raya",
                "spans": [
                    {
                        "entity_type": "ORGANIZATION",
                        "start": 0,
                        "end": 17,
                        "text": "PT Nusantara Raya",
                    }
                ],
            }
        ],
    )
    with pytest.raises(DatasetValidationError, match="entity_type"):
        load_dataset(bad_entity)

    dup_id = _write_jsonl(
        tmp_path / "dup.jsonl",
        [
            {"id": "dup-1", "category": "hard_negative", "text": "Halo dunia.", "spans": []},
            {"id": "dup-1", "category": "hard_negative", "text": "Halo lagi.", "spans": []},
        ],
    )
    with pytest.raises(DatasetValidationError, match="duplicate"):
        load_dataset(dup_id)


def test_load_dataset_rejects_hard_negative_with_spans(tmp_path: Path) -> None:
    bad_hn = _write_jsonl(
        tmp_path / "bad_hn.jsonl",
        [
            {
                "id": "hn-1",
                "category": "hard_negative",
                "text": "NIK 3273011508920001",
                "spans": [
                    {
                        "entity_type": "NIK",
                        "start": 4,
                        "end": 20,
                        "text": "3273011508920001",
                    }
                ],
            }
        ],
    )
    with pytest.raises(DatasetValidationError, match="hard_negative"):
        load_dataset(bad_hn)


def test_versioned_v1_synthetic_dataset_is_valid_and_covers_all_required_categories() -> None:
    assert DEFAULT_DATASET_PATH.is_file(), f"Missing dataset at {DEFAULT_DATASET_PATH}"

    samples = load_dataset(DEFAULT_DATASET_PATH)
    assert len(samples) >= 35

    entity_types_seen: set[str] = set()
    nik_values: list[str] = []
    npwp_values: list[str] = []
    phone_values: list[str] = []
    card_values: list[str] = []
    hard_negatives = [s for s in samples if s.is_hard_negative]

    for sample in samples:
        for span in sample.spans:
            entity_types_seen.add(span.entity_type)
            raw = sample.text[span.start : span.end]
            assert raw == span.text
            if span.entity_type == "NIK":
                nik_values.append(raw)
            elif span.entity_type == "NPWP":
                npwp_values.append(raw)
            elif span.entity_type == "PHONE":
                phone_values.append(raw)
            elif span.entity_type == "PAYMENT_CARD":
                card_values.append(raw)

    assert _REQUIRED_ENTITY_TYPES.issubset(entity_types_seen)

    # NIK coverage: both male (day 01..31) and female (+40, day 41..71) valid Kemendagri NIKs.
    assert all(is_valid_kemendagri_nik(nik) for nik in nik_values)
    assert any(1 <= int(nik[6:8]) <= 31 for nik in nik_values)
    assert any(41 <= int(nik[6:8]) <= 71 for nik in nik_values)

    # NPWP coverage: both formatted and compact 15-digit.
    assert any("." in v and "-" in v for v in npwp_values)
    assert any(v.isdigit() and len(v) == 15 for v in npwp_values)

    # PHONE coverage: both mobile (08/+62 8) and landline.
    assert any("8" in v[:5] for v in phone_values)
    assert any(
        v.startswith(("021", "(021)", "022", "(022)", "+62 21", "+6221", "031", "(031)"))
        for v in phone_values
    )

    # PAYMENT_CARD coverage: all Luhn-valid synthetic cards.
    assert len(card_values) >= 2
    assert all(is_valid_luhn("".join(ch for ch in c if ch.isdigit())) for c in card_values)

    # Hard negatives: substantial coverage with zero spans.
    assert len(hard_negatives) >= 10
    assert all(len(s.spans) == 0 for s in hard_negatives)
