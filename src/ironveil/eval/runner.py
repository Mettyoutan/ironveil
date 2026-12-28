"""Benchmark runner executing a PrivacyEngine over a validated evaluation dataset."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from ironveil.eval.dataset import DatasetSample
from ironveil.eval.metrics import (
    BenchmarkReport,
    EvalSpan,
    SampleEvaluation,
    ThresholdSweepResult,
    evaluate_predictions,
)

if TYPE_CHECKING:
    from ironveil.privacy.engine import PrivacyEngine


def run_benchmark(
    mode: str,
    engine: PrivacyEngine,
    samples: Sequence[DatasetSample],
    *,
    warmup: int = 1,
) -> BenchmarkReport:
    """Run PrivacyEngine.mask_messages() over every sample and return a BenchmarkReport."""
    if warmup > 0 and samples:
        warmup_messages = [{"role": "user", "content": samples[0].text}]
        for _ in range(warmup):
            engine.mask_messages(warmup_messages, strict_block_secrets=False)

    evaluations: list[SampleEvaluation] = []
    for sample in samples:
        messages = [{"role": "user", "content": sample.text}]
        started = time.perf_counter()
        result = engine.mask_messages(messages, strict_block_secrets=False)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        predicted = tuple(
            EvalSpan(entity_type=span.entity_type, start=span.start, end=span.end)
            for span in result.spans
        )
        evaluations.append(
            SampleEvaluation(
                sample_id=sample.sample_id,
                is_hard_negative=sample.is_hard_negative,
                ground_truth=sample.eval_spans(),
                predicted=predicted,
                latency_ms=elapsed_ms,
            )
        )

    return evaluate_predictions(mode, evaluations)


def validate_thresholds(thresholds: Sequence[float]) -> list[float]:
    """Validate a non-empty sequence of unique finite thresholds in [0.0, 1.0]."""
    if not thresholds:
        raise ValueError("thresholds must contain at least one value.")

    validated: list[float] = []
    seen: set[float] = set()
    for raw in thresholds:
        value = float(raw)
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"Invalid threshold {raw!r}: expected a finite float in [0.0, 1.0].")
        if value in seen:
            raise ValueError(f"Duplicate threshold {value!r}: thresholds must be unique.")
        seen.add(value)
        validated.append(value)
    return validated


def parse_thresholds(raw: str) -> list[float]:
    """Parse and validate a comma-separated string of thresholds in [0.0, 1.0]."""
    if not raw.strip():
        raise ValueError("--thresholds must contain at least one value in [0.0, 1.0].")
    parsed: list[float] = []
    for segment in raw.split(","):
        part = segment.strip()
        if not part:
            raise ValueError(
                f"Invalid --thresholds value {raw!r}: empty entry between commas is not allowed."
            )
        try:
            parsed.append(float(part))
        except ValueError as exc:
            raise ValueError(
                f"Invalid threshold {part!r}: expected a float in [0.0, 1.0]."
            ) from exc
    return validate_thresholds(parsed)


def run_threshold_sweep(
    thresholds: Sequence[float],
    engine_factory: Callable[[float], PrivacyEngine],
    samples: Sequence[DatasetSample],
    *,
    warmup: int = 1,
) -> list[ThresholdSweepResult]:
    """Run PrivacyEngine benchmarks across multiple Layer 2 confidence thresholds."""
    validated = validate_thresholds(thresholds)

    results: list[ThresholdSweepResult] = []
    for threshold in validated:
        engine = engine_factory(threshold)
        report = run_benchmark("layer1+layer2", engine, samples, warmup=warmup)
        results.append(ThresholdSweepResult(threshold=threshold, report=report))
    return results
