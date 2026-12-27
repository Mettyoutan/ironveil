"""Dataset loader and versioned synthetic Indonesian dataset validation tests."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from ironveil.eval.dataset import (
    DEFAULT_DATASET_PATH,
    V2_DATASET_PATH,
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


_V2_EXPECTED_CATEGORY_COUNTS: dict[str, int] = {
    "unstructured_personal_data": 45,
    "hard_negative": 35,
    "mixed": 30,
    "structured_personal_data": 20,
    "secret": 10,
}

_LAYER1_ENTITY_TYPES = frozenset({"NIK", "NPWP", "PHONE", "PAYMENT_CARD", "SECRET"})
_LAYER2_ENTITY_TYPES = frozenset({"PERSON", "ADDRESS"})

_HONORIFIC_PREFIX_RE = re.compile(
    r"^(?:pak|bu|bapak|ibu|dr\.|prof\.|h\.|hj\.|mas|mbak|sdr\.|sdri\.)\s+",
    re.IGNORECASE,
)
_TITLE_SUFFIX_RE = re.compile(
    r"(?:,\s*|\s+)(?:S\.H\.|S\.E\.|S\.Kom\.|S\.T\.|M\.M\.|M\.H\.|M\.B\.A\.|Ph\.D\.)$",
    re.IGNORECASE,
)
_CODE_SWITCH_MARKER_RE = re.compile(
    r"\b(?:please|follow\s+up|escalate|ticket|onboarding|payroll|deploy|"
    r"incident|verify|confirm|customer|support|delivery|shipment|review|"
    r"meeting|schedule|refund|billing|issue|urgent|thanks|kindly|attached|forward)\b",
    re.IGNORECASE,
)


def _count_sentences(text: str) -> int:
    # Split on sentence-ending punctuation followed by whitespace or end-of-string,
    # avoiding decimal/abbreviation dots like "Jl.", "No.", "Dr.", "Rp.", "S.H.", "09.254".
    cleaned = re.sub(
        r"\b(?:Jl|No|Kav|Dr|Prof|H|Hj|S\.H|S\.E|S\.Kom|S\.T|M\.M|M\.H|PT|CV|Kec|Kel|Kab|Blok|Lt|RT|RW|Apt|St|Tn|Ny|Sdr|Sdri|Rp)\.",
        "ABBR",
        text,
        flags=re.IGNORECASE,
    )
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if p.strip()]
    return len(parts)


def test_default_dataset_path_remains_v1() -> None:
    assert DEFAULT_DATASET_PATH.name == "v1_indonesian_synthetic.jsonl"
    assert V2_DATASET_PATH.name == "v2_indonesian_synthetic.jsonl"
    assert DEFAULT_DATASET_PATH != V2_DATASET_PATH


def test_versioned_v2_synthetic_dataset_passes_loader_and_invariants() -> None:
    assert V2_DATASET_PATH.is_file(), f"Missing Dataset v2 at {V2_DATASET_PATH}"

    v1_samples = load_dataset(DEFAULT_DATASET_PATH)
    v2_samples = load_dataset(V2_DATASET_PATH)

    # Exact total count and locked category distribution.
    assert len(v2_samples) == 140
    category_counts = Counter(sample.category for sample in v2_samples)
    assert dict(category_counts) == _V2_EXPECTED_CATEGORY_COUNTS

    # Zero ID and zero text overlap with Dataset v1.
    v1_ids = {s.sample_id for s in v1_samples}
    v2_ids = {s.sample_id for s in v2_samples}
    assert v1_ids.isdisjoint(v2_ids)

    v1_texts = {s.text.strip() for s in v1_samples}
    v2_texts = {s.text.strip() for s in v2_samples}
    assert v1_texts.isdisjoint(v2_texts)

    # Descriptive scenario prefixes in sample IDs (at least two segments, kebab-case).
    assert all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", s.sample_id) for s in v2_samples)

    # Entity coverage and synthetic format validation.
    entity_types_seen: set[str] = set()
    nik_values: list[str] = []
    npwp_values: list[str] = []
    phone_values: list[str] = []
    card_values: list[str] = []
    person_values: list[str] = []
    address_values: list[str] = []
    secret_values: list[str] = []

    for sample in v2_samples:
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
            elif span.entity_type == "PERSON":
                person_values.append(raw)
            elif span.entity_type == "ADDRESS":
                address_values.append(raw)
            elif span.entity_type == "SECRET":
                secret_values.append(raw)

    assert entity_types_seen == _REQUIRED_ENTITY_TYPES

    # NIK: all valid Kemendagri, both male and female date encodings.
    assert len(nik_values) >= 8
    assert all(is_valid_kemendagri_nik(nik) for nik in nik_values)
    assert any(1 <= int(nik[6:8]) <= 31 for nik in nik_values)
    assert any(41 <= int(nik[6:8]) <= 71 for nik in nik_values)

    # NPWP: both formatted and compact 15-digit.
    assert any("." in v and "-" in v for v in npwp_values)
    assert any(v.isdigit() and len(v) == 15 for v in npwp_values)

    # PHONE: both mobile and landline.
    assert any(re.match(r"^(?:\+62[\s-]?|62[\s-]?|0)8", v) for v in phone_values)
    assert any(
        v.startswith(
            ("021", "(021)", "022", "(022)", "+62 21", "+6221", "031", "(031)", "024", "(024)")
        )
        for v in phone_values
    )

    # PAYMENT_CARD: all Luhn-valid synthetic cards.
    assert len(card_values) >= 4
    assert all(is_valid_luhn("".join(ch for ch in c if ch.isdigit())) for c in card_values)

    # SECRET: non-empty synthetic secrets.
    assert len(secret_values) >= 10

    # PERSON: name-only (no honorifics/titles), includes lowercase, single-word, 3+ words.
    assert len(person_values) >= 20
    assert all(not _HONORIFIC_PREFIX_RE.search(p) for p in person_values)
    assert all(not _TITLE_SUFFIX_RE.search(p) for p in person_values)
    assert any(p == p.lower() for p in person_values)
    assert any(len(p.split()) == 1 for p in person_values)
    assert any(len(p.split()) >= 3 for p in person_values)

    # Honorifics/titles appear adjacent to PERSON spans in text (excluded from the span itself).
    honorific_context_count = 0
    for sample in v2_samples:
        for span in sample.spans:
            if span.entity_type == "PERSON":
                prefix = sample.text[max(0, span.start - 10) : span.start]
                suffix = sample.text[span.end : min(len(sample.text), span.end + 10)]
                if re.search(
                    r"\b(?:pak|bu|bapak|ibu|dr\.|prof\.)\s+$", prefix, re.IGNORECASE
                ) or re.match(r"^(?:,\s*|\s+)(?:S\.H\.|S\.E\.|S\.Kom\.|S\.T\.|M\.M\.)", suffix):
                    honorific_context_count += 1
    assert honorific_context_count >= 5

    # ADDRESS: full contiguous + partial specific (RT/RW, housing/apt, postal code, comma-less).
    assert len(address_values) >= 15
    assert any("," in a for a in address_values)
    assert any("," not in a for a in address_values)
    assert any(re.search(r"\bRT\s*0?\d+", a, re.IGNORECASE) for a in address_values)
    assert any(
        re.search(r"\b(?:perum|perumahan|cluster|apartemen|apt\.?|tower)\b", a, re.IGNORECASE)
        for a in address_values
    )
    assert any(re.search(r"\b\d{5}\b", a) for a in address_values)


def test_versioned_v2_mixed_hard_negatives_and_code_switching() -> None:
    v2_samples = load_dataset(V2_DATASET_PATH)

    # Mixed: 30 samples, each 2-4 sentences combining Layer 1 and Layer 2 entities.
    mixed = [s for s in v2_samples if s.category == "mixed"]
    assert len(mixed) == 30
    for sample in mixed:
        types = {span.entity_type for span in sample.spans}
        assert types & _LAYER1_ENTITY_TYPES, f"{sample.sample_id} missing Layer 1 entity"
        assert types & _LAYER2_ENTITY_TYPES, f"{sample.sample_id} missing Layer 2 entity"
        sentence_count = _count_sentences(sample.text)
        assert 2 <= sentence_count <= 4, (
            f"{sample.sample_id} has {sentence_count} sentences (expected 2-4)"
        )

    # Hard negatives: 35 samples, all with empty spans, covering required trap classes.
    hard_negatives = [s for s in v2_samples if s.is_hard_negative]
    assert len(hard_negatives) == 35
    assert all(len(s.spans) == 0 for s in hard_negatives)

    hn_texts_lower = [s.text.lower() for s in hard_negatives]
    for role_word in ("pemohon", "nasabah", "pic", "admin", "karyawan"):
        assert any(re.search(rf"\b{role_word}\b", t) for t in hn_texts_lower), (
            f"Hard negatives missing generic role word: {role_word}"
        )

    # 6-8 Indonesian institution/organization names containing person or place words.
    org_hns = [s for s in hard_negatives if s.sample_id.startswith("hn-org-")]
    assert 6 <= len(org_hns) <= 8

    # Standalone branch/city names.
    branch_hns = [s for s in hard_negatives if s.sample_id.startswith("hn-branch-")]
    assert len(branch_hns) >= 4

    # Numeric identifiers: tracking/resi, virtual account, invoice, booking code.
    assert any(re.search(r"\b(?:resi|tracking)\b", t) for t in hn_texts_lower)
    assert any(re.search(r"\b(?:virtual account|briva|va)\b", t) for t in hn_texts_lower)
    assert any(re.search(r"\binvoice\b", t) for t in hn_texts_lower)
    assert any(re.search(r"\bbooking\b", t) for t in hn_texts_lower)

    # Code-switching: ~15-20% across unstructured, mixed, and hard_negative categories.
    target_categories = {"unstructured_personal_data", "mixed", "hard_negative"}
    target_samples = [s for s in v2_samples if s.category in target_categories]
    cs_samples = [s for s in target_samples if _CODE_SWITCH_MARKER_RE.search(s.text)]
    cs_ratio = len(cs_samples) / len(target_samples)
    assert 0.14 <= cs_ratio <= 0.22, (
        f"Code-switching ratio {cs_ratio:.3f} ({len(cs_samples)}/{len(target_samples)}) "
        "outside target ~15-20%"
    )
