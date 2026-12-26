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
