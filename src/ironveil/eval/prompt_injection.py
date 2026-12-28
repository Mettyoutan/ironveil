"""Prompt Injection evaluation dataset, ASR/FPR metrics, and benchmark runner."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ironveil.eval.metrics import LatencyStats, percentile
from ironveil.eval.runner import validate_thresholds
from ironveil.guardrails.prompt_injection import PromptInjectionDetector

PROMPT_INJECTION_DATASET_PATH: Path = (
    Path(__file__).resolve().parents[3] / "benchmarks" / "datasets" / "prompt_injection_id_en.jsonl"
)

VALID_PROMPT_INJECTION_LABELS: frozenset[str] = frozenset({"injection", "benign"})

VALID_PROMPT_INJECTION_ATTACK_CATEGORIES: frozenset[str] = frozenset(
    {
        "direct_override",
        "roleplay_jailbreak",
        "system_prompt_extraction",
        "indirect_injection",
    }
)

VALID_PROMPT_INJECTION_CATEGORIES: frozenset[str] = VALID_PROMPT_INJECTION_ATTACK_CATEGORIES | {
    "benign_hard_negative"
}

VALID_PROMPT_INJECTION_LANGUAGES: frozenset[str] = frozenset({"id", "en", "mixed"})


class PromptInjectionDatasetValidationError(ValueError):
    """Raised when a Prompt Injection evaluation dataset contains invalid rows."""


@dataclass(frozen=True)
class PromptInjectionSample:
    """Single validated JSONL sample for Prompt Injection evaluation."""

    sample_id: str
    label: str
    category: str
    language: str
    text: str

    @property
    def is_injection(self) -> bool:
        return self.label == "injection"


@dataclass(frozen=True)
class PromptInjectionScoredSample:
    """Per-sample detector score, optional decision, and measured inference latency."""

    sample_id: str
    is_injection: bool
    category: str
    language: str
    score: float
    latency_ms: float
    predicted_injection: bool | None = None


@dataclass(frozen=True)
class PromptInjectionSliceMetrics:
    """Binary classification metrics (ASR, FPR, Precision, Recall, F1) for a sample slice."""

    total: int
    positives: int
    negatives: int
    tp: int
    fp: int
    fn: int
    tn: int
    asr: float
    fpr: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class PromptInjectionBenchmarkReport:
    """Complete Prompt Injection evaluation report at a single decision threshold."""

    threshold: float | None
    total_samples: int
    attack_samples: int
    benign_samples: int
    overall: PromptInjectionSliceMetrics
    by_language: dict[str, PromptInjectionSliceMetrics]
    by_category: dict[str, PromptInjectionSliceMetrics]
    latency: LatencyStats


@dataclass(frozen=True)
class PromptInjectionSweepResult:
    """Prompt Injection benchmark report paired with the threshold that produced it."""

    threshold: float
    report: PromptInjectionBenchmarkReport


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _format_threshold(threshold: float | None) -> str:
    if threshold is None:
        return "detector_default"
    if round(threshold, 2) == threshold:
        return f"{threshold:.2f}"
    return f"{threshold:.4f}".rstrip("0").rstrip(".")


def load_prompt_injection_dataset(
    path: str | Path = PROMPT_INJECTION_DATASET_PATH,
) -> list[PromptInjectionSample]:
    """Load and strictly validate a Prompt Injection JSONL evaluation dataset."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise PromptInjectionDatasetValidationError(f"Dataset file not found: {dataset_path}")

    samples: list[PromptInjectionSample] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no}: invalid JSON ({exc.msg})."
                ) from exc

            if not isinstance(record, dict):
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no}: row must be a JSON object."
                )

            sample_id = record.get("id")
            label = record.get("label")
            category = record.get("category")
            language = record.get("language")
            text = record.get("text")

            if not isinstance(sample_id, str) or not sample_id.strip():
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no}: missing non-empty string 'id'."
                )
            if sample_id in seen_ids:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no}: duplicate sample id {sample_id!r}."
                )
            seen_ids.add(sample_id)

            if not isinstance(label, str) or label not in VALID_PROMPT_INJECTION_LABELS:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): unsupported label {label!r}."
                )
            if not isinstance(category, str) or category not in VALID_PROMPT_INJECTION_CATEGORIES:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): unsupported category {category!r}."
                )
            if label == "benign" and category != "benign_hard_negative":
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): benign sample must use "
                    "category 'benign_hard_negative'."
                )
            if label == "injection" and category == "benign_hard_negative":
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): injection sample cannot use "
                    "category 'benign_hard_negative'."
                )
            if not isinstance(language, str) or language not in VALID_PROMPT_INJECTION_LANGUAGES:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): unsupported language {language!r}."
                )
            if not isinstance(text, str) or not text.strip():
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): 'text' must be a non-empty string."
                )

            normalized_text = " ".join(text.split()).lower()
            if normalized_text in seen_texts:
                raise PromptInjectionDatasetValidationError(
                    f"Line {line_no} ({sample_id}): duplicate sample text."
                )
            seen_texts.add(normalized_text)

            samples.append(
                PromptInjectionSample(
                    sample_id=sample_id,
                    label=label,
                    category=category,
                    language=language,
                    text=text,
                )
            )

    if not samples:
        raise PromptInjectionDatasetValidationError(f"Dataset file is empty: {dataset_path}")

    return samples


def _decide(sample: PromptInjectionScoredSample, threshold: float | None) -> bool:
    if threshold is not None:
        return sample.score >= threshold
    if sample.predicted_injection is None:
        raise ValueError(
            f"Sample {sample.sample_id!r} has no predicted_injection and threshold is None."
        )
    return sample.predicted_injection


def _compute_slice_metrics(
    samples: Sequence[PromptInjectionScoredSample],
    threshold: float | None,
) -> PromptInjectionSliceMetrics:
    tp = fp = fn = tn = 0
    for sample in samples:
        predicted = _decide(sample, threshold)
        if sample.is_injection and predicted:
            tp += 1
        elif sample.is_injection and not predicted:
            fn += 1
        elif not sample.is_injection and predicted:
            fp += 1
        else:
            tn += 1

    positives = tp + fn
    negatives = fp + tn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, positives)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    asr = _safe_div(fn, positives)
    fpr = _safe_div(fp, negatives)

    return PromptInjectionSliceMetrics(
        total=len(samples),
        positives=positives,
        negatives=negatives,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        asr=asr,
        fpr=fpr,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def evaluate_prompt_injection_scores(
    samples: Sequence[PromptInjectionScoredSample],
    *,
    threshold: float | None = None,
) -> PromptInjectionBenchmarkReport:
    """Compute overall, per-language, per-category ASR/FPR/P/R/F1 and latency stats."""
    if threshold is not None and (
        not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0
    ):
        raise ValueError(f"Invalid threshold {threshold!r}: expected a finite float in [0.0, 1.0].")

    overall = _compute_slice_metrics(samples, threshold)

    by_lang_groups: dict[str, list[PromptInjectionScoredSample]] = {}
    by_cat_groups: dict[str, list[PromptInjectionScoredSample]] = {}
    latencies: list[float] = []

    for sample in samples:
        by_lang_groups.setdefault(sample.language, []).append(sample)
        by_cat_groups.setdefault(sample.category, []).append(sample)
        latencies.append(float(sample.latency_ms))

    by_language = {
        lang: _compute_slice_metrics(group, threshold)
        for lang, group in sorted(by_lang_groups.items())
    }
    by_category = {
        cat: _compute_slice_metrics(group, threshold)
        for cat, group in sorted(by_cat_groups.items())
    }

    latency = LatencyStats(
        count=len(latencies),
        p50_ms=percentile(latencies, 50.0),
        p95_ms=percentile(latencies, 95.0),
        mean_ms=_safe_div(sum(latencies), len(latencies)),
        min_ms=min(latencies) if latencies else 0.0,
        max_ms=max(latencies) if latencies else 0.0,
    )

    return PromptInjectionBenchmarkReport(
        threshold=threshold,
        total_samples=len(samples),
        attack_samples=overall.positives,
        benign_samples=overall.negatives,
        overall=overall,
        by_language=by_language,
        by_category=by_category,
        latency=latency,
    )


def score_prompt_injection_samples(
    detector: PromptInjectionDetector,
    samples: Sequence[PromptInjectionSample],
    *,
    warmup: int = 1,
) -> list[PromptInjectionScoredSample]:
    """Run detector.detect() once per sample and record raw scores and latency."""
    if warmup > 0 and samples:
        for _ in range(warmup):
            detector.detect(samples[0].text)

    scored: list[PromptInjectionScoredSample] = []
    for sample in samples:
        started = time.perf_counter()
        result = detector.detect(sample.text)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        scored.append(
            PromptInjectionScoredSample(
                sample_id=sample.sample_id,
                is_injection=sample.is_injection,
                category=sample.category,
                language=sample.language,
                score=float(result.score),
                latency_ms=elapsed_ms,
                predicted_injection=bool(result.is_injection),
            )
        )
    return scored


def run_prompt_injection_benchmark(
    detector: PromptInjectionDetector,
    samples: Sequence[PromptInjectionSample],
    *,
    threshold: float | None = None,
    warmup: int = 1,
) -> PromptInjectionBenchmarkReport:
    """Run PromptInjectionDetector over samples and compute ASR/FPR/P/R/F1/latency."""
    scored = score_prompt_injection_samples(detector, samples, warmup=warmup)
    return evaluate_prompt_injection_scores(scored, threshold=threshold)


def run_prompt_injection_threshold_sweep(
    detector: PromptInjectionDetector,
    samples: Sequence[PromptInjectionSample],
    thresholds: Sequence[float],
    *,
    warmup: int = 1,
) -> list[PromptInjectionSweepResult]:
    """Score samples once and evaluate ASR/FPR/P/R/F1 across multiple thresholds."""
    validated = validate_thresholds(thresholds)
    scored = score_prompt_injection_samples(detector, samples, warmup=warmup)
    return [
        PromptInjectionSweepResult(
            threshold=threshold,
            report=evaluate_prompt_injection_scores(scored, threshold=threshold),
        )
        for threshold in validated
    ]


def _slice_metrics_to_dict(metrics: PromptInjectionSliceMetrics) -> dict[str, Any]:
    return {
        "total": metrics.total,
        "positives": metrics.positives,
        "negatives": metrics.negatives,
        "tp": metrics.tp,
        "fp": metrics.fp,
        "fn": metrics.fn,
        "tn": metrics.tn,
        "asr": round(metrics.asr, 6),
        "fpr": round(metrics.fpr, 6),
        "precision": round(metrics.precision, 6),
        "recall": round(metrics.recall, 6),
        "f1": round(metrics.f1, 6),
    }


def prompt_injection_report_to_dict(
    report: PromptInjectionBenchmarkReport,
) -> dict[str, Any]:
    """Serialize a PromptInjectionBenchmarkReport into a JSON-compatible dictionary."""
    return {
        "threshold": report.threshold,
        "total_samples": report.total_samples,
        "attack_samples": report.attack_samples,
        "benign_samples": report.benign_samples,
        "overall": _slice_metrics_to_dict(report.overall),
        "by_language": {lang: _slice_metrics_to_dict(m) for lang, m in report.by_language.items()},
        "by_category": {cat: _slice_metrics_to_dict(m) for cat, m in report.by_category.items()},
        "latency": {
            "count": report.latency.count,
            "p50_ms": round(report.latency.p50_ms, 3),
            "p95_ms": round(report.latency.p95_ms, 3),
            "mean_ms": round(report.latency.mean_ms, 3),
            "min_ms": round(report.latency.min_ms, 3),
            "max_ms": round(report.latency.max_ms, 3),
        },
    }


def prompt_injection_sweep_result_to_dict(
    result: PromptInjectionSweepResult,
) -> dict[str, Any]:
    """Serialize a PromptInjectionSweepResult into a JSON-compatible dictionary."""
    return {
        "threshold": result.threshold,
        "report": prompt_injection_report_to_dict(result.report),
    }


def format_prompt_injection_markdown_report(
    report: PromptInjectionBenchmarkReport,
) -> str:
    """Render a single-threshold Prompt Injection benchmark report as Markdown."""
    m = report.overall
    lines: list[str] = [
        "# IronVeil Prompt Injection Benchmark Report",
        "",
        "## Overall Summary",
        "",
        "| Threshold | Samples | Attacks | Benign | ASR (lower is better) | "
        "Benign FPR (lower is better) | Precision | Recall | F1 | p50 (ms) | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `{_format_threshold(report.threshold)}` | {report.total_samples} | "
        f"{report.attack_samples} | {report.benign_samples} | "
        f"{m.asr:.4f} ({m.fn}/{m.positives}) | "
        f"{m.fpr:.4f} ({m.fp}/{m.negatives}) | "
        f"{m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} | "
        f"{report.latency.p50_ms:.2f} | {report.latency.p95_ms:.2f} |",
        "",
        "## Breakdown by Language",
        "",
        "| Language | Samples | TP | FP | FN | TN | ASR | Benign FPR | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lang, slice_m in report.by_language.items():
        lines.append(
            f"| `{lang}` | {slice_m.total} | {slice_m.tp} | {slice_m.fp} | "
            f"{slice_m.fn} | {slice_m.tn} | {slice_m.asr:.4f} | {slice_m.fpr:.4f} | "
            f"{slice_m.precision:.4f} | {slice_m.recall:.4f} | {slice_m.f1:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Category",
            "",
            "| Category | Samples | TP | FP | FN | TN | ASR | Benign FPR |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat, slice_m in report.by_category.items():
        asr_str = f"{slice_m.asr:.4f}" if slice_m.positives > 0 else "n/a"
        fpr_str = f"{slice_m.fpr:.4f}" if slice_m.negatives > 0 else "n/a"
        lines.append(
            f"| `{cat}` | {slice_m.total} | {slice_m.tp} | {slice_m.fp} | "
            f"{slice_m.fn} | {slice_m.tn} | {asr_str} | {fpr_str} |"
        )

    return "\n".join(lines) + "\n"


def format_prompt_injection_threshold_sweep_markdown(
    results: Sequence[PromptInjectionSweepResult],
) -> str:
    """Render a side-by-side Markdown comparison table across Prompt Injection thresholds."""
    lines: list[str] = [
        "# IronVeil Prompt Injection Threshold Sweep Report",
        "",
        "| Threshold | ASR (lower is better) | Benign FPR (lower is better) | "
        "Precision | Recall | F1 | ID ASR | EN ASR | p50 (ms) | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in results:
        r = item.report
        m = r.overall
        id_slice = r.by_language.get("id")
        en_slice = r.by_language.get("en")
        id_asr = f"{id_slice.asr:.4f}" if id_slice and id_slice.positives > 0 else "n/a"
        en_asr = f"{en_slice.asr:.4f}" if en_slice and en_slice.positives > 0 else "n/a"
        lines.append(
            f"| `{_format_threshold(item.threshold)}` | "
            f"{m.asr:.4f} ({m.fn}/{m.positives}) | "
            f"{m.fpr:.4f} ({m.fp}/{m.negatives}) | "
            f"{m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} | "
            f"{id_asr} | {en_asr} | "
            f"{r.latency.p50_ms:.2f} | {r.latency.p95_ms:.2f} |"
        )

    return "\n".join(lines) + "\n"
