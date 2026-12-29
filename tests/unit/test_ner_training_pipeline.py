"""Unit tests for Track B.2 NER training schema, zero-leakage gate, and ONNX export validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.ner.build_dataset import _tokens_and_bio_to_per_sample, build_ner_dataset
from training.ner.export_and_publish import (
    build_ner_model_card,
    validate_exported_ner_artifact_dir,
)
from training.ner.schema import (
    ID2LABEL,
    IGNORE_INDEX,
    LABEL2ID,
    NerSample,
    NerSpan,
    align_char_spans_to_bio_labels,
    compute_bio_entity_metrics,
)
from training.ner.synthetic_corpus import generate_synthetic_ner_corpus
from training.prompt_injection.leakage import DEFAULT_BENCHMARK_DIR


def test_align_char_spans_to_bio_labels_handles_sentencepiece_spaces_and_special_tokens() -> None:
    text = "Nasabah Arif Budiman tinggal di Jl. Kenanga No. 5."
    arif_start = text.index("Arif")
    budiman_start = text.index("Budiman")
    addr_start = text.index("Jl.")
    addr_end = text.rindex(".")

    spans = (
        NerSpan("PERSON", arif_start, budiman_start + len("Budiman"), "Arif Budiman"),
        NerSpan("ADDRESS", addr_start, addr_end, "Jl. Kenanga No. 5"),
    )
    offsets = (
        (0, 0),  # [CLS]
        (0, 7),  # Nasabah
        (arif_start - 1, arif_start + 4),  # " Arif"
        (budiman_start - 1, budiman_start + 7),  # " Budiman"
        (budiman_start + 7, addr_start - 1),  # " tinggal di"
        (addr_start - 1, addr_start + 11),  # " Jl. Kenanga"
        (addr_start + 11, addr_end),  # " No. 5"
        (addr_end, len(text)),  # "."
        (0, 0),  # [SEP]
    )

    labels = align_char_spans_to_bio_labels(text, offsets, spans)

    assert labels == [
        IGNORE_INDEX,
        LABEL2ID["O"],
        LABEL2ID["B-PERSON"],
        LABEL2ID["I-PERSON"],
        LABEL2ID["O"],
        LABEL2ID["B-ADDRESS"],
        LABEL2ID["I-ADDRESS"],
        LABEL2ID["O"],
        IGNORE_INDEX,
    ]


def test_compute_bio_entity_metrics_matches_hand_computed_values() -> None:
    # Gold: 1 PERSON (matched), 1 ADDRESS (missed)
    # Pred: 1 PERSON (matched), 1 extra PERSON (FP)
    # PERSON: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    # ADDRESS: TP=0, FP=0, FN=1 -> P=0.0, R=0.0, F1=0.0
    # Micro: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    true_seqs = [
        [IGNORE_INDEX, LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"], LABEL2ID["O"], IGNORE_INDEX],
        [IGNORE_INDEX, LABEL2ID["B-ADDRESS"], LABEL2ID["I-ADDRESS"], LABEL2ID["O"], IGNORE_INDEX],
    ]
    pred_seqs = [
        [LABEL2ID["O"], LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"], LABEL2ID["B-PERSON"], 0],
        [LABEL2ID["O"], LABEL2ID["O"], LABEL2ID["O"], LABEL2ID["O"], 0],
    ]

    metrics = compute_bio_entity_metrics(true_seqs, pred_seqs)

    assert metrics["person_precision"] == pytest.approx(0.5)
    assert metrics["person_recall"] == pytest.approx(1.0)
    assert metrics["address_recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.5)


def test_tokens_and_bio_to_per_sample_keeps_only_per_and_drops_loc_org() -> None:
    tag_names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
    tokens = ["Joko", "Widodo", "berkunjung", "ke", "Jakarta", "bersama", "Kementerian", "Keuangan"]
    ner_tags = [1, 2, 0, 0, 5, 0, 3, 4]

    sample = _tokens_and_bio_to_per_sample(
        sample_id="wikiann_id_000001",
        tokens=tokens,
        ner_tags=ner_tags,
        tag_names=tag_names,
        language="id",
        source="wikiann:id",
    )

    assert sample is not None
    assert len(sample.spans) == 1
    assert sample.spans[0].entity_type == "PERSON"
    assert sample.spans[0].text == "Joko Widodo"


def test_build_ner_dataset_passes_zero_leakage_gate_against_all_frozen_benchmarks(
    tmp_path: Path,
) -> None:
    manifest = build_ner_dataset(
        output_dir=tmp_path,
        benchmark_dir=DEFAULT_BENCHMARK_DIR,
        val_ratio=0.12,
        seed=42,
        skip_public=True,
    )

    assert manifest["zero_leakage_gate"]["passed"] is True
    assert manifest["zero_leakage_gate"]["violations"] == 0
    # Must check all frozen benchmarks (v1 + v2 synthetic + v2 holdout + prompt injection)
    assert manifest["zero_leakage_gate"]["checked_benchmarks"] >= 200
    assert (tmp_path / "train.jsonl").is_file()
    assert (tmp_path / "val.jsonl").is_file()
    assert (tmp_path / "manifest.json").is_file()
    assert manifest["train"]["entity_spans"]["PERSON"] > 0
    assert manifest["train"]["entity_spans"]["ADDRESS"] > 0
    assert manifest["train"]["by_category"]["hard_negative"] > 0


def test_build_ner_dataset_fails_closed_when_benchmark_text_leaks(tmp_path: Path) -> None:
    holdout_path = DEFAULT_BENCHMARK_DIR / "v2_indonesian_holdout.jsonl"
    first_row = json.loads(holdout_path.read_text(encoding="utf-8").splitlines()[0])
    leaked_sample = NerSample(
        sample_id="leaked_001",
        text=first_row["text"],
        spans=(),
        language="id",
        category="hard_negative",
        source="injected_leak",
    )

    out_dir = tmp_path / "leaked_out"
    with pytest.raises(ValueError, match="ZERO-LEAKAGE GATE FAILED"):
        build_ner_dataset(
            output_dir=out_dir,
            benchmark_dir=DEFAULT_BENCHMARK_DIR,
            skip_public=True,
            extra_samples=(leaked_sample,),
        )

    assert not (out_dir / "train.jsonl").exists()


def test_validate_exported_ner_artifact_dir_and_model_card(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx-bytes")
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {str(k): v for k, v in ID2LABEL.items()}}),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    validated = validate_exported_ner_artifact_dir(tmp_path)
    assert validated == ID2LABEL

    card = build_ner_model_card(
        repo_id="Metiutan/ironveil-mdeberta-v3-ner-v2",
        train_summary={
            "best_val_metrics": {"f1": 0.96, "person_recall": 0.99, "address_recall": 0.92}
        },
    )
    assert "NER_ONNX_BACKEND=token_classification" in card
    assert "Metiutan/ironveil-mdeberta-v3-ner-v2" in card


def test_validate_exported_ner_artifact_dir_rejects_missing_fast_tokenizer(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx-bytes")
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {str(k): v for k, v in ID2LABEL.items()}}),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=r"tokenizer\.json"):
        validate_exported_ner_artifact_dir(tmp_path)


def test_synthetic_ner_corpus_covers_lowercase_address_affixes_and_eponymous_hard_negatives() -> (
    None
):
    import re

    samples = generate_synthetic_ner_corpus(seed=42)

    # 1. Lowercase augmentation (~20-25%) across PERSON, ADDRESS, and mixed categories
    for category in ("person", "address", "mixed"):
        cat_samples = [s for s in samples if s.category == category]
        lower_count = sum(1 for s in cat_samples if s.text == s.text.lower())
        ratio = lower_count / len(cat_samples)
        assert 0.18 <= ratio <= 0.30, f"{category} lowercase ratio {ratio:.3f} outside [0.18, 0.30]"

    # 2. Address prefixes & trailing Indonesian city + 5-digit postal code inside ADDRESS spans
    address_spans = [
        span.text
        for s in samples
        if s.language != "en"
        for span in s.spans
        if span.entity_type == "ADDRESS"
    ]
    lower_addr_spans = [a.lower() for a in address_spans]
    for prefix in ("apartemen ", "apt. ", "perum ", "perumahan ", "cluster ", "gang "):
        assert any(a.startswith(prefix) for a in lower_addr_spans), (
            f"Missing ADDRESS span starting with {prefix!r}"
        )

    postal_ratio = sum(1 for a in address_spans if re.search(r"\b\d{5}$", a)) / len(address_spans)
    assert postal_ratio >= 0.45, f"Postal suffix ratio {postal_ratio:.3f} < 0.45"

    # 3. Eponymous institution hard negatives (RSUP Dr., RSUD Dr., Bandara Internasional, etc.)
    hard_negatives = [s for s in samples if s.category == "hard_negative"]
    assert all(len(s.spans) == 0 for s in hard_negatives)
    hn_texts = [s.text.lower() for s in hard_negatives]
    for marker in ("rsup dr.", "rsud dr.", "bandara internasional", "universitas "):
        matches = sum(1 for t in hn_texts if marker in t)
        assert matches >= 5, (
            f"Expected >= 5 hard-negative samples containing {marker!r}, got {matches}"
        )
