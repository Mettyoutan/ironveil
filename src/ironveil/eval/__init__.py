"""Evaluation dataset validation, benchmark runner, and pure zero-I/O metrics."""

from ironveil.eval.dataset import (
    DEFAULT_DATASET_PATH,
    V2_DATASET_PATH,
    VALID_CATEGORIES,
    VALID_ENTITY_TYPES,
    DatasetSample,
    DatasetValidationError,
    GroundTruthSpan,
    load_dataset,
)
from ironveil.eval.metrics import (
    AggregateMetrics,
    BenchmarkReport,
    EntityMetrics,
    EvalSpan,
    LatencyStats,
    MacroMetrics,
    SampleEvaluation,
    evaluate_predictions,
    format_markdown_report,
    percentile,
    report_to_dict,
)
from ironveil.eval.runner import run_benchmark

__all__ = [
    "AggregateMetrics",
    "BenchmarkReport",
    "DEFAULT_DATASET_PATH",
    "V2_DATASET_PATH",
    "DatasetSample",
    "DatasetValidationError",
    "EntityMetrics",
    "EvalSpan",
    "GroundTruthSpan",
    "LatencyStats",
    "MacroMetrics",
    "SampleEvaluation",
    "VALID_CATEGORIES",
    "VALID_ENTITY_TYPES",
    "evaluate_predictions",
    "format_markdown_report",
    "load_dataset",
    "percentile",
    "report_to_dict",
    "run_benchmark",
]
