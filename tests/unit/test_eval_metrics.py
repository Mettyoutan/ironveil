"""Unit tests for the pure zero-I/O evaluation metrics seam."""

from __future__ import annotations

import pytest

from ironveil.eval.metrics import (
    EvalSpan,
    SampleEvaluation,
    evaluate_predictions,
    format_markdown_report,
    percentile,
    report_to_dict,
)


def test_evaluate_predictions_computes_exact_per_entity_micro_macro_and_fpr() -> None:
    samples = [
        # NIK: 1 TP; PERSON: 1 TP
        SampleEvaluation(
            sample_id="s1",
            is_hard_negative=False,
            ground_truth=(
                EvalSpan(entity_type="NIK", start=4, end=20),
                EvalSpan(entity_type="PERSON", start=30, end=42),
            ),
            predicted=(
                EvalSpan(entity_type="NIK", start=4, end=20),
                EvalSpan(entity_type="PERSON", start=30, end=42),
            ),
            latency_ms=10.0,
        ),
        # NIK: 1 FN (missed); PERSON: 1 FP (wrong boundary) + 1 FN (missed ground truth)
        SampleEvaluation(
            sample_id="s2",
            is_hard_negative=False,
            ground_truth=(
                EvalSpan(entity_type="NIK", start=0, end=16),
                EvalSpan(entity_type="PERSON", start=20, end=30),
            ),
            predicted=(EvalSpan(entity_type="PERSON", start=20, end=28),),
            latency_ms=20.0,
        ),
        # Hard negative: clean (no FP)
        SampleEvaluation(
            sample_id="hn1",
            is_hard_negative=True,
            ground_truth=(),
            predicted=(),
            latency_ms=30.0,
        ),
        # Hard negative: falsely flagged with 1 NIK span
        SampleEvaluation(
            sample_id="hn2",
            is_hard_negative=True,
            ground_truth=(),
            predicted=(EvalSpan(entity_type="NIK", start=10, end=26),),
            latency_ms=40.0,
        ),
    ]

    report = evaluate_predictions("layer1", samples)

    assert report.mode == "layer1"
    assert report.total_samples == 4
    assert report.hard_negative_samples == 2
    assert report.hard_negative_false_positives == 1
    assert report.hard_negative_fpr == pytest.approx(0.5)

    # NIK: tp=1, fp=1 (from hn2), fn=1 (from s2) -> P=0.5, R=0.5, F1=0.5
    nik = report.per_entity["NIK"]
    assert (nik.tp, nik.fp, nik.fn) == (1, 1, 1)
    assert nik.precision == pytest.approx(0.5)
    assert nik.recall == pytest.approx(0.5)
    assert nik.f1 == pytest.approx(0.5)

    # PERSON: tp=1, fp=1 (wrong boundary), fn=1 (missed) -> P=0.5, R=0.5, F1=0.5
    person = report.per_entity["PERSON"]
    assert (person.tp, person.fp, person.fn) == (1, 1, 1)
    assert person.precision == pytest.approx(0.5)
    assert person.recall == pytest.approx(0.5)
    assert person.f1 == pytest.approx(0.5)

    # Micro: tp=2, fp=2, fn=2 -> P=0.5, R=0.5, F1=0.5
    assert (report.micro.tp, report.micro.fp, report.micro.fn) == (2, 2, 2)
    assert report.micro.precision == pytest.approx(0.5)
    assert report.micro.recall == pytest.approx(0.5)
    assert report.micro.f1 == pytest.approx(0.5)

    # Macro: average of NIK and PERSON
    assert report.macro.precision == pytest.approx(0.5)
    assert report.macro.recall == pytest.approx(0.5)
    assert report.macro.f1 == pytest.approx(0.5)

    # Latency on [10, 20, 30, 40]: p50=25.0, p95=38.5, mean=25.0
    assert report.latency.count == 4
    assert report.latency.p50_ms == pytest.approx(25.0)
    assert report.latency.p95_ms == pytest.approx(38.5)
    assert report.latency.mean_ms == pytest.approx(25.0)
    assert report.latency.min_ms == pytest.approx(10.0)
    assert report.latency.max_ms == pytest.approx(40.0)


def test_evaluate_predictions_handles_entity_type_mismatch_and_zero_division() -> None:
    samples = [
        SampleEvaluation(
            sample_id="s1",
            is_hard_negative=False,
            ground_truth=(EvalSpan(entity_type="SECRET", start=0, end=24),),
            predicted=(EvalSpan(entity_type="PERSON", start=0, end=24),),
            latency_ms=5.0,
        )
    ]

    report = evaluate_predictions("layer1+layer2", samples)

    # SECRET had 1 FN, 0 TP, 0 FP -> P=0.0, R=0.0, F1=0.0
    assert (report.per_entity["SECRET"].tp, report.per_entity["SECRET"].fp) == (0, 0)
    assert report.per_entity["SECRET"].fn == 1
    assert report.per_entity["SECRET"].precision == 0.0
    assert report.per_entity["SECRET"].recall == 0.0
    assert report.per_entity["SECRET"].f1 == 0.0

    # PERSON had 1 FP, 0 TP, 0 FN -> P=0.0, R=0.0, F1=0.0
    assert report.per_entity["PERSON"].fp == 1
    assert report.per_entity["PERSON"].precision == 0.0
    assert report.per_entity["PERSON"].recall == 0.0
    assert report.per_entity["PERSON"].f1 == 0.0

    assert report.hard_negative_samples == 0
    assert report.hard_negative_fpr == 0.0


def test_percentile_linear_interpolation_and_empty_input() -> None:
    assert percentile([], 50.0) == 0.0
    assert percentile([12.5], 95.0) == pytest.approx(12.5)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50.0) == pytest.approx(3.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95.0) == pytest.approx(4.8)


def test_markdown_and_json_report_formatting() -> None:
    samples = [
        SampleEvaluation(
            sample_id="s1",
            is_hard_negative=False,
            ground_truth=(EvalSpan(entity_type="NIK", start=0, end=16),),
            predicted=(EvalSpan(entity_type="NIK", start=0, end=16),),
            latency_ms=12.5,
        ),
        SampleEvaluation(
            sample_id="hn1",
            is_hard_negative=True,
            ground_truth=(),
            predicted=(),
            latency_ms=7.5,
        ),
    ]
    report = evaluate_predictions("layer1", samples)

    payload = report_to_dict(report)
    assert payload["mode"] == "layer1"
    assert payload["hard_negative_fpr"] == 0.0
    assert payload["per_entity"]["NIK"]["f1"] == pytest.approx(1.0)
    assert payload["latency"]["p50_ms"] == pytest.approx(10.0)

    md = format_markdown_report([report])
    assert "layer1" in md
    assert "NIK" in md
    assert "Macro P" in md
    assert "Macro R" in md
    assert "Macro F1" in md
    assert "p50" in md.lower()
    assert "p95" in md.lower()
    assert "FPR" in md


def test_evaluate_predictions_computes_char_level_metrics_for_split_address_spans() -> None:
    # "Jl. Sudirman No. 45, Jakarta Selatan" -> [0, 36) (36 chars)
    # Predicted split: "Jl. Sudirman No. 45" [0, 19) (19 chars)
    #                + "Jakarta Selatan" [21, 36) (15 chars)
    # Overlap = 34 chars, FP = 0 chars, FN = 2 chars (", ")
    # Also include an exact NIK [40, 56) (16 chars) -> TP = 16, FP = 0, FN = 0
    samples = [
        SampleEvaluation(
            sample_id="split-addr",
            is_hard_negative=False,
            ground_truth=(
                EvalSpan(entity_type="ADDRESS", start=0, end=36),
                EvalSpan(entity_type="NIK", start=40, end=56),
            ),
            predicted=(
                EvalSpan(entity_type="ADDRESS", start=0, end=19),
                EvalSpan(entity_type="ADDRESS", start=21, end=36),
                EvalSpan(entity_type="NIK", start=40, end=56),
            ),
            latency_ms=10.0,
        )
    ]

    report = evaluate_predictions("layer1+layer2", samples)

    # Exact-span ADDRESS remains 0.0 (0 TP, 2 FP, 1 FN)
    exact_addr = report.per_entity["ADDRESS"]
    assert (exact_addr.tp, exact_addr.fp, exact_addr.fn) == (0, 2, 1)
    assert exact_addr.f1 == 0.0

    # Character-level ADDRESS: TP=34, FP=0, FN=2 -> P=1.0, R=34/36, F1=68/70
    char_addr = report.char_per_entity["ADDRESS"]
    assert (char_addr.tp, char_addr.fp, char_addr.fn) == (34, 0, 2)
    assert char_addr.precision == pytest.approx(1.0)
    assert char_addr.recall == pytest.approx(34 / 36)
    assert char_addr.f1 == pytest.approx(68 / 70)

    # Character-level NIK: TP=16, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
    char_nik = report.char_per_entity["NIK"]
    assert (char_nik.tp, char_nik.fp, char_nik.fn) == (16, 0, 0)
    assert char_nik.f1 == pytest.approx(1.0)

    # Character-level Micro: TP=50, FP=0, FN=2 -> P=1.0, R=50/52, F1=100/102
    assert (report.char_micro.tp, report.char_micro.fp, report.char_micro.fn) == (50, 0, 2)
    assert report.char_micro.precision == pytest.approx(1.0)
    assert report.char_micro.recall == pytest.approx(50 / 52)
    assert report.char_micro.f1 == pytest.approx(100 / 102)

    # Character-level Macro: average of ADDRESS and NIK
    assert report.char_macro.precision == pytest.approx(1.0)
    assert report.char_macro.recall == pytest.approx(((34 / 36) + 1.0) / 2.0)
    assert report.char_macro.f1 == pytest.approx(((68 / 70) + 1.0) / 2.0)


def test_char_level_metrics_deduplicate_overlaps_and_handle_partial_boundaries() -> None:
    samples = [
        # Overlapping + repeated predictions within the same sample and entity type
        SampleEvaluation(
            sample_id="overlap-dedup",
            is_hard_negative=False,
            ground_truth=(
                EvalSpan(entity_type="PERSON", start=0, end=10),
                EvalSpan(entity_type="PERSON", start=0, end=10),
            ),
            predicted=(
                EvalSpan(entity_type="PERSON", start=0, end=8),
                EvalSpan(entity_type="PERSON", start=4, end=10),
                EvalSpan(entity_type="PERSON", start=0, end=8),
            ),
            latency_ms=4.0,
        ),
        # Partial boundary overlap: GT [10, 20) vs Pred [15, 25) -> TP=5, FP=5, FN=5
        SampleEvaluation(
            sample_id="partial-overlap",
            is_hard_negative=False,
            ground_truth=(EvalSpan(entity_type="ADDRESS", start=10, end=20),),
            predicted=(EvalSpan(entity_type="ADDRESS", start=15, end=25),),
            latency_ms=6.0,
        ),
    ]

    report = evaluate_predictions("layer1+layer2", samples)

    char_person = report.char_per_entity["PERSON"]
    assert (char_person.tp, char_person.fp, char_person.fn) == (10, 0, 0)
    assert char_person.precision == pytest.approx(1.0)
    assert char_person.recall == pytest.approx(1.0)
    assert char_person.f1 == pytest.approx(1.0)

    char_addr = report.char_per_entity["ADDRESS"]
    assert (char_addr.tp, char_addr.fp, char_addr.fn) == (5, 5, 5)
    assert char_addr.precision == pytest.approx(0.5)
    assert char_addr.recall == pytest.approx(0.5)
    assert char_addr.f1 == pytest.approx(0.5)

    # Micro: TP=15, FP=5, FN=5 -> P=0.75, R=0.75, F1=0.75
    assert (report.char_micro.tp, report.char_micro.fp, report.char_micro.fn) == (15, 5, 5)
    assert report.char_micro.precision == pytest.approx(0.75)
    assert report.char_micro.recall == pytest.approx(0.75)
    assert report.char_micro.f1 == pytest.approx(0.75)

    # Macro: average of PERSON (1.0) and ADDRESS (0.5) = 0.75
    assert report.char_macro.precision == pytest.approx(0.75)
    assert report.char_macro.recall == pytest.approx(0.75)
    assert report.char_macro.f1 == pytest.approx(0.75)


def test_char_level_metrics_treat_type_mismatch_as_fp_and_fn_and_handle_empty_inputs() -> None:
    mismatch_samples = [
        SampleEvaluation(
            sample_id="mismatch",
            is_hard_negative=False,
            ground_truth=(EvalSpan(entity_type="SECRET", start=0, end=24),),
            predicted=(EvalSpan(entity_type="PERSON", start=0, end=24),),
            latency_ms=5.0,
        )
    ]
    mismatch_report = evaluate_predictions("layer1+layer2", mismatch_samples)

    assert (
        mismatch_report.char_per_entity["SECRET"].tp,
        mismatch_report.char_per_entity["SECRET"].fp,
        mismatch_report.char_per_entity["SECRET"].fn,
    ) == (0, 0, 24)
    assert mismatch_report.char_per_entity["SECRET"].f1 == 0.0

    assert (
        mismatch_report.char_per_entity["PERSON"].tp,
        mismatch_report.char_per_entity["PERSON"].fp,
        mismatch_report.char_per_entity["PERSON"].fn,
    ) == (0, 24, 0)
    assert mismatch_report.char_per_entity["PERSON"].f1 == 0.0

    assert (
        mismatch_report.char_micro.tp,
        mismatch_report.char_micro.fp,
        mismatch_report.char_micro.fn,
    ) == (0, 24, 24)
    assert mismatch_report.char_micro.precision == 0.0
    assert mismatch_report.char_micro.recall == 0.0
    assert mismatch_report.char_micro.f1 == 0.0
    assert mismatch_report.char_macro.f1 == 0.0

    # Empty sample list and hard-negative-only run
    empty_report = evaluate_predictions("layer1", [])
    assert empty_report.total_samples == 0
    assert empty_report.per_entity == {}
    assert empty_report.char_per_entity == {}
    assert (empty_report.char_micro.tp, empty_report.char_micro.fp, empty_report.char_micro.fn) == (
        0,
        0,
        0,
    )
    assert empty_report.char_micro.f1 == 0.0
    assert empty_report.char_macro.precision == 0.0
    assert empty_report.char_macro.recall == 0.0
    assert empty_report.char_macro.f1 == 0.0

    hn_only_report = evaluate_predictions(
        "layer1",
        [
            SampleEvaluation(
                sample_id="hn1",
                is_hard_negative=True,
                ground_truth=(),
                predicted=(),
                latency_ms=2.0,
            )
        ],
    )
    assert hn_only_report.char_per_entity == {}
    assert hn_only_report.char_micro.f1 == 0.0
    assert hn_only_report.char_macro.f1 == 0.0


def test_report_to_dict_and_markdown_include_additive_char_level_metrics() -> None:
    samples = [
        SampleEvaluation(
            sample_id="split-addr",
            is_hard_negative=False,
            ground_truth=(EvalSpan(entity_type="ADDRESS", start=0, end=36),),
            predicted=(
                EvalSpan(entity_type="ADDRESS", start=0, end=19),
                EvalSpan(entity_type="ADDRESS", start=21, end=36),
            ),
            latency_ms=10.0,
        ),
    ]
    report = evaluate_predictions("layer1+layer2", samples)

    payload = report_to_dict(report)
    # Existing keys remain intact
    for existing_key in (
        "mode",
        "total_samples",
        "hard_negative_samples",
        "hard_negative_false_positives",
        "hard_negative_fpr",
        "micro",
        "macro",
        "per_entity",
        "latency",
    ):
        assert existing_key in payload
    assert payload["per_entity"]["ADDRESS"]["f1"] == 0.0

    # Additive character-level keys
    assert payload["char_micro"] == {
        "tp": 34,
        "fp": 0,
        "fn": 2,
        "precision": 1.0,
        "recall": round(34 / 36, 6),
        "f1": round(68 / 70, 6),
    }
    assert payload["char_macro"] == {
        "precision": 1.0,
        "recall": round(34 / 36, 6),
        "f1": round(68 / 70, 6),
    }
    assert payload["char_per_entity"]["ADDRESS"] == payload["char_micro"]

    md = format_markdown_report([report])
    # Backward-compatible headings and columns preserved
    assert "# IronVeil V1 Baseline Benchmark Report" in md
    assert "## Overall Summary" in md
    assert "## Per-Entity Breakdown (`layer1+layer2`)" in md
    for col in (
        "Micro P",
        "Micro R",
        "Micro F1",
        "Macro P",
        "Macro R",
        "Macro F1",
        "Char Micro P",
        "Char Micro R",
        "Char Micro F1",
        "Char Macro P",
        "Char Macro R",
        "Char Macro F1",
        "Hard-Neg FPR",
        "p50 (ms)",
        "p95 (ms)",
    ):
        assert col in md
    for col in (
        "Entity Type",
        "TP",
        "FP",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "Char TP",
        "Char FP",
        "Char FN",
        "Char P",
        "Char R",
        "Char F1",
    ):
        assert col in md
    # Check formatted values appear on the ADDRESS row (exact 0.0000 alongside char 0.9714)
    address_rows = [line for line in md.splitlines() if line.startswith("| `ADDRESS` |")]
    assert len(address_rows) == 1
    assert (
        "| 0 | 2 | 1 | 0.0000 | 0.0000 | 0.0000 | 34 | 0 | 2 | 1.0000 | 0.9444 | 0.9714 |"
        in (address_rows[0])
    )
