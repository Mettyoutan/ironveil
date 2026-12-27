"""Dataset loader and versioned synthetic Indonesian dataset validation tests."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from ironveil.eval.dataset import (
    DEFAULT_DATASET_PATH,
    V2_DATASET_PATH,
    V2_HOLDOUT_DATASET_PATH,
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
    # avoiding decimal/abbreviation dots like "Jl.", "No.", "Km.", "Dr.", "S.H.", "09.254".
    cleaned = re.sub(
        r"\b(?:Jl|No|Kav|Km|Dr|Prof|H|Hj|S\.H|S\.E|S\.Kom|S\.T|M\.M|M\.H|PT|CV|"
        r"Kec|Kel|Kab|Blok|Lt|RT|RW|Apt|St|Tn|Ny|Sdr|Sdri|Rp)\.",
        "ABBR",
        text,
        flags=re.IGNORECASE,
    )
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if p.strip()]
    return len(parts)


def test_default_dataset_path_remains_v1() -> None:
    assert DEFAULT_DATASET_PATH.name == "v1_indonesian_synthetic.jsonl"
    assert V2_DATASET_PATH.name == "v2_indonesian_synthetic.jsonl"
    assert V2_HOLDOUT_DATASET_PATH.name == "v2_indonesian_holdout.jsonl"
    assert len({DEFAULT_DATASET_PATH, V2_DATASET_PATH, V2_HOLDOUT_DATASET_PATH}) == 3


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
    values_by_entity: defaultdict[str, list[str]] = defaultdict(list)

    for sample in v2_samples:
        for span in sample.spans:
            raw = sample.text[span.start : span.end]
            assert raw == span.text
            values_by_entity[span.entity_type].append(raw)

    assert set(values_by_entity) == _REQUIRED_ENTITY_TYPES

    nik_values = values_by_entity["NIK"]
    npwp_values = values_by_entity["NPWP"]
    phone_values = values_by_entity["PHONE"]
    card_values = values_by_entity["PAYMENT_CARD"]
    person_values = values_by_entity["PERSON"]
    address_values = values_by_entity["ADDRESS"]
    secret_values = values_by_entity["SECRET"]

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

    # Mixed: 30 samples, each 2-4 sentences combining Layer 1 and Layer 2 entities,
    # with genuine variance across 2-, 3-, and 4-sentence lengths.
    mixed = [s for s in v2_samples if s.category == "mixed"]
    assert len(mixed) == 30
    mixed_sentence_lengths: set[int] = set()
    for sample in mixed:
        types = {span.entity_type for span in sample.spans}
        assert types & _LAYER1_ENTITY_TYPES, f"{sample.sample_id} missing Layer 1 entity"
        assert types & _LAYER2_ENTITY_TYPES, f"{sample.sample_id} missing Layer 2 entity"
        sentence_count = _count_sentences(sample.text)
        assert 2 <= sentence_count <= 4, (
            f"{sample.sample_id} has {sentence_count} sentences (expected 2-4)"
        )
        mixed_sentence_lengths.add(sentence_count)
    assert mixed_sentence_lengths == {2, 3, 4}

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


def test_versioned_v2_holdout_dataset_passes_loader_and_invariants() -> None:
    assert V2_HOLDOUT_DATASET_PATH.is_file(), (
        f"Missing holdout dataset at {V2_HOLDOUT_DATASET_PATH}"
    )

    v1_samples = load_dataset(DEFAULT_DATASET_PATH)
    v2_samples = load_dataset(V2_DATASET_PATH)
    holdout_samples = load_dataset(V2_HOLDOUT_DATASET_PATH)

    # Holdout count must be within the 60-80 sample specification.
    assert 60 <= len(holdout_samples) <= 80

    # Zero sample ID or text overlap with Dataset v2 (and Dataset v1).
    existing_ids = {s.sample_id for s in v1_samples} | {s.sample_id for s in v2_samples}
    holdout_ids = {s.sample_id for s in holdout_samples}
    assert holdout_ids.isdisjoint(existing_ids)

    existing_texts = {s.text.strip() for s in v1_samples} | {s.text.strip() for s in v2_samples}
    holdout_texts = {s.text.strip() for s in holdout_samples}
    assert holdout_texts.isdisjoint(existing_texts)

    # Descriptive kebab-case sample IDs.
    assert all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", s.sample_id) for s in holdout_samples)

    v2_values_by_entity: defaultdict[str, set[str]] = defaultdict(set)
    for sample in v2_samples:
        for span in sample.spans:
            v2_values_by_entity[span.entity_type].add(span.text.lower())

    values_by_entity: defaultdict[str, list[str]] = defaultdict(list)
    for sample in holdout_samples:
        for span in sample.spans:
            raw = sample.text[span.start : span.end]
            assert raw == span.text
            values_by_entity[span.entity_type].append(raw)

    assert set(values_by_entity) == _REQUIRED_ENTITY_TYPES

    # Unseen positive values for PERSON, ADDRESS, and all Layer 1 entity types vs Dataset v2.
    for entity_type in _REQUIRED_ENTITY_TYPES:
        holdout_lower = {v.lower() for v in values_by_entity[entity_type]}
        overlap = holdout_lower & v2_values_by_entity[entity_type]
        assert not overlap, f"Holdout {entity_type} values overlap with Dataset v2: {overlap}"

    # NIK: valid Kemendagri, male + female date encodings.
    nik_values = values_by_entity["NIK"]
    assert len(nik_values) >= 4
    assert all(is_valid_kemendagri_nik(nik) for nik in nik_values)
    assert any(1 <= int(nik[6:8]) <= 31 for nik in nik_values)
    assert any(41 <= int(nik[6:8]) <= 71 for nik in nik_values)

    # NPWP: formatted and compact 15-digit.
    npwp_values = values_by_entity["NPWP"]
    assert len(npwp_values) >= 4
    assert any("." in v and "-" in v for v in npwp_values)
    assert any(v.isdigit() and len(v) == 15 for v in npwp_values)

    # PHONE: mobile and landline.
    phone_values = values_by_entity["PHONE"]
    assert len(phone_values) >= 4
    assert any(re.match(r"^(?:\+62[\s-]?|62[\s-]?|0)8", v) for v in phone_values)
    assert any(
        v.startswith(
            ("021", "(021)", "022", "(022)", "+62 21", "+6221", "031", "(031)", "024", "(024)")
        )
        for v in phone_values
    )

    # PAYMENT_CARD: Luhn-valid synthetic cards.
    card_values = values_by_entity["PAYMENT_CARD"]
    assert len(card_values) >= 3
    assert all(is_valid_luhn("".join(ch for ch in c if ch.isdigit())) for c in card_values)

    # SECRET: synthetic credentials.
    assert len(values_by_entity["SECRET"]) >= 5

    # PERSON: name-only spans, both with and without Indonesian honorifics in context.
    person_values = values_by_entity["PERSON"]
    assert len(person_values) >= 12
    assert all(not _HONORIFIC_PREFIX_RE.search(p) for p in person_values)
    assert all(not _TITLE_SUFFIX_RE.search(p) for p in person_values)

    honorific_person_count = 0
    plain_person_count = 0
    for sample in holdout_samples:
        for span in sample.spans:
            if span.entity_type != "PERSON":
                continue
            prefix = sample.text[max(0, span.start - 10) : span.start]
            if re.search(r"\b(?:pak|bu|bapak|ibu|dr\.|prof\.|mas|mbak)\s+$", prefix, re.IGNORECASE):
                honorific_person_count += 1
            else:
                plain_person_count += 1
    assert honorific_person_count >= 5
    assert plain_person_count >= 5

    # ADDRESS: must cover Perumahan, Perum, Cluster, Komplek, Apartemen, Apt., Jl., Gang, RT/RW.
    address_values = values_by_entity["ADDRESS"]
    assert len(address_values) >= 12
    required_address_patterns = {
        "Perumahan": r"\bPerumahan\b",
        "Perum": r"\bPerum\b",
        "Cluster": r"\bCluster\b",
        "Komplek": r"\bKomplek\b",
        "Apartemen": r"\bApartemen\b",
        "Apt.": r"\bApt\.",
        "Jl.": r"\bJl\.",
        "Gang": r"\bGang\b",
        "RT/RW": r"\bRT\s*0?\d+\s*/\s*RW\s*0?\d+\b",
    }
    for label, pattern in required_address_patterns.items():
        assert any(re.search(pattern, addr, re.IGNORECASE) for addr in address_values), (
            f"Holdout ADDRESS samples missing required pattern: {label}"
        )


def test_versioned_v2_holdout_hard_negatives_cover_all_failure_mode_families() -> None:
    holdout_samples = load_dataset(V2_HOLDOUT_DATASET_PATH)

    hard_negatives = [s for s in holdout_samples if s.is_hard_negative]
    assert len(hard_negatives) >= 20
    assert all(len(s.spans) == 0 for s in hard_negatives)

    # All required hard-negative families present with dedicated prefixes.
    role_hns = [s for s in hard_negatives if s.sample_id.startswith("holdout-hn-role-")]
    honorific_hns = [s for s in hard_negatives if s.sample_id.startswith("holdout-hn-honorific-")]
    branch_hns = [s for s in hard_negatives if s.sample_id.startswith("holdout-hn-branch-")]
    org_hns = [s for s in hard_negatives if s.sample_id.startswith("holdout-hn-org-")]
    id_hns = [s for s in hard_negatives if s.sample_id.startswith("holdout-hn-id-")]

    assert len(role_hns) >= 4
    assert len(honorific_hns) >= 4
    assert len(branch_hns) >= 4
    assert len(org_hns) >= 4
    assert len(id_hns) >= 4

    # Standalone honorifics and honorific+role pairs present in honorific hard negatives.
    honorific_texts = [s.text for s in honorific_hns]
    assert any(re.search(r"\b(?:Pak|Bu|Bapak|Ibu)\b(?:[.!?]|$)", t) for t in honorific_texts), (
        "Missing standalone honorific hard negative"
    )
    assert any(
        re.search(
            r"\b(?:Pak|Bu|Bapak|Ibu|Mas|Mbak)\s+"
            r"(?:satpam|resepsionis|kurir|kasir|petugas|teknisi|dokter|manajer)\b",
            t,
            re.IGNORECASE,
        )
        for t in honorific_texts
    ), "Missing honorific+role hard negative"

    # 16-digit non-NIK numeric IDs present in numeric-ID hard negatives.
    assert sum(1 for s in id_hns if re.search(r"\b\d{16}\b", s.text)) >= 4
