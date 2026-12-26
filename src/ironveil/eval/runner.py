"""Benchmark runner executing a PrivacyEngine over a validated evaluation dataset."""

from __future__ import annotations

import time
from collections.abc import Sequence

from ironveil.eval.dataset import DatasetSample
from ironveil.eval.metrics import (
    BenchmarkReport,
    EvalSpan,
    SampleEvaluation,
    evaluate_predictions,
)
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
