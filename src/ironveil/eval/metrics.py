"""Pure, zero-I/O evaluation metrics for PrivacyEngine benchmarks."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalSpan:
    """Entity span used for exact ground-truth vs. predicted comparison."""

    entity_type: str
    start: int
    end: int


@dataclass(frozen=True)
class SampleEvaluation:
    """Per-sample ground truth, predicted spans, and measured inspection latency."""

    sample_id: str
    is_hard_negative: bool
    ground_truth: tuple[EvalSpan, ...]
    predicted: tuple[EvalSpan, ...]
    latency_ms: float


@dataclass(frozen=True)
class EntityMetrics:
    """Precision, Recall, and F1 for a single Sensitive Entity type."""

    entity_type: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class AggregateMetrics:
    """Micro aggregate Precision, Recall, and F1 with total span counts."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class MacroMetrics:
    """Macro-averaged Precision, Recall, and F1 across entity types."""

    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class LatencyStats:
    """Summary statistics for per-sample inspection latency in milliseconds."""

    count: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete evaluation report for a single PrivacyEngine execution mode."""

    mode: str
    total_samples: int
    hard_negative_samples: int
    hard_negative_false_positives: int
    hard_negative_fpr: float
    per_entity: dict[str, EntityMetrics]
    micro: AggregateMetrics
    macro: MacroMetrics
    latency: LatencyStats


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute a linear-interpolated percentile (0..100) over a sequence of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    fraction = rank - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def evaluate_predictions(
    mode: str,
    samples: Sequence[SampleEvaluation],
) -> BenchmarkReport:
    """Compute per-entity/micro/macro P/R/F1, hard-negative FPR, and latency stats."""
    tp_by_entity: Counter[str] = Counter()
    fp_by_entity: Counter[str] = Counter()
    fn_by_entity: Counter[str] = Counter()
    all_entity_types: set[str] = set()

    hard_negative_samples = 0
    hard_negative_fps = 0
    latencies: list[float] = []

    for sample in samples:
        latencies.append(float(sample.latency_ms))
        if sample.is_hard_negative:
            hard_negative_samples += 1
            if sample.predicted:
                hard_negative_fps += 1

        gt_counts = Counter(sample.ground_truth)
        pred_counts = Counter(sample.predicted)

        for span in gt_counts:
            all_entity_types.add(span.entity_type)
        for span in pred_counts:
            all_entity_types.add(span.entity_type)

        for span in set(gt_counts) | set(pred_counts):
            gt_n = gt_counts[span]
            pred_n = pred_counts[span]
            matched = min(gt_n, pred_n)
            if matched:
                tp_by_entity[span.entity_type] += matched
            if pred_n > gt_n:
                fp_by_entity[span.entity_type] += pred_n - gt_n
            if gt_n > pred_n:
                fn_by_entity[span.entity_type] += gt_n - pred_n

    per_entity: dict[str, EntityMetrics] = {}
    for entity_type in sorted(all_entity_types):
        tp = tp_by_entity[entity_type]
        fp = fp_by_entity[entity_type]
        fn = fn_by_entity[entity_type]
        precision, recall, f1 = _prf(tp, fp, fn)
        per_entity[entity_type] = EntityMetrics(
            entity_type=entity_type,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
        )

    total_tp = sum(tp_by_entity.values())
    total_fp = sum(fp_by_entity.values())
    total_fn = sum(fn_by_entity.values())
    micro_p, micro_r, micro_f1 = _prf(total_tp, total_fp, total_fn)
    micro = AggregateMetrics(
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        precision=micro_p,
        recall=micro_r,
        f1=micro_f1,
    )

    entity_count = len(per_entity)
    if entity_count > 0:
        macro_p = sum(m.precision for m in per_entity.values()) / entity_count
        macro_r = sum(m.recall for m in per_entity.values()) / entity_count
        macro_f1 = sum(m.f1 for m in per_entity.values()) / entity_count
    else:
        macro_p = macro_r = macro_f1 = 0.0
    macro = MacroMetrics(
        precision=macro_p,
        recall=macro_r,
        f1=macro_f1,
    )

    latency = LatencyStats(
        count=len(latencies),
        p50_ms=percentile(latencies, 50.0),
        p95_ms=percentile(latencies, 95.0),
        mean_ms=_safe_div(sum(latencies), len(latencies)),
        min_ms=min(latencies) if latencies else 0.0,
        max_ms=max(latencies) if latencies else 0.0,
    )

    return BenchmarkReport(
        mode=mode,
        total_samples=len(samples),
        hard_negative_samples=hard_negative_samples,
        hard_negative_false_positives=hard_negative_fps,
        hard_negative_fpr=_safe_div(hard_negative_fps, hard_negative_samples),
        per_entity=per_entity,
        micro=micro,
        macro=macro,
        latency=latency,
    )


def _counts_prf_dict(metrics: EntityMetrics | AggregateMetrics) -> dict[str, Any]:
    return {
        "tp": metrics.tp,
        "fp": metrics.fp,
        "fn": metrics.fn,
        "precision": round(metrics.precision, 6),
        "recall": round(metrics.recall, 6),
        "f1": round(metrics.f1, 6),
    }


def report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    """Serialize a BenchmarkReport into a JSON-compatible dictionary."""
    return {
        "mode": report.mode,
        "total_samples": report.total_samples,
        "hard_negative_samples": report.hard_negative_samples,
        "hard_negative_false_positives": report.hard_negative_false_positives,
        "hard_negative_fpr": round(report.hard_negative_fpr, 6),
        "micro": _counts_prf_dict(report.micro),
        "macro": {
            "precision": round(report.macro.precision, 6),
            "recall": round(report.macro.recall, 6),
            "f1": round(report.macro.f1, 6),
        },
        "per_entity": {
            entity_type: _counts_prf_dict(m) for entity_type, m in report.per_entity.items()
        },
        "latency": {
            "count": report.latency.count,
            "p50_ms": round(report.latency.p50_ms, 3),
            "p95_ms": round(report.latency.p95_ms, 3),
            "mean_ms": round(report.latency.mean_ms, 3),
            "min_ms": round(report.latency.min_ms, 3),
            "max_ms": round(report.latency.max_ms, 3),
        },
    }


def format_markdown_report(reports: Sequence[BenchmarkReport]) -> str:
    """Render one or more BenchmarkReports as a human-readable Markdown summary."""
    lines: list[str] = [
        "# IronVeil V1 Baseline Benchmark Report",
        "",
        "## Overall Summary",
        "",
        "| Mode | Samples | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | "
        "Hard-Neg FPR | p50 (ms) | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        lines.append(
            f"| `{report.mode}` | {report.total_samples} | "
            f"{report.micro.precision:.4f} | {report.micro.recall:.4f} | "
            f"{report.micro.f1:.4f} | {report.macro.precision:.4f} | "
            f"{report.macro.recall:.4f} | {report.macro.f1:.4f} | "
            f"{report.hard_negative_fpr:.4f} "
            f"({report.hard_negative_false_positives}/{report.hard_negative_samples}) | "
            f"{report.latency.p50_ms:.2f} | {report.latency.p95_ms:.2f} |"
        )

    for report in reports:
        lines.extend(
            [
                "",
                f"## Per-Entity Breakdown (`{report.mode}`)",
                "",
                "| Entity Type | TP | FP | FN | Precision | Recall | F1 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for entity_type, metrics in report.per_entity.items():
            lines.append(
                f"| `{entity_type}` | {metrics.tp} | {metrics.fp} | {metrics.fn} | "
                f"{metrics.precision:.4f} | {metrics.recall:.4f} | {metrics.f1:.4f} |"
            )

    return "\n".join(lines) + "\n"
