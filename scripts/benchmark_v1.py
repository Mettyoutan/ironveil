"""Runnable V1 baseline benchmark script for IronVeil PrivacyEngine."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from ironveil.config import Settings
from ironveil.eval import (
    DEFAULT_DATASET_PATH,
    BenchmarkReport,
    format_markdown_report,
    load_dataset,
    report_to_dict,
    run_benchmark,
)
from ironveil.privacy import DefaultPrivacyEngine, GlinerOnnxDetector


def _build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description=(
            "Run IronVeil V1 baseline benchmark (Layer 1 only and/or Layer 1 + Layer 2 GLiNER ONNX)"
            " on the synthetic Indonesian evaluation dataset."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to synthetic JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--mode",
        choices=("layer1", "layer1+layer2", "both"),
        default="layer1",
        help="Execution mode: layer1 (offline), layer1+layer2 (GLiNER ONNX), or both.",
    )
    parser.add_argument(
        "--model-id",
        default=settings.ner_onnx_model_id,
        help="HuggingFace ONNX model ID for GlinerOnnxDetector.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(settings.ner_onnx_model_path) if settings.ner_onnx_model_path else None,
        help="Optional local directory containing GLiNER ONNX model files.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.ner_onnx_threshold,
        help="Confidence threshold for Layer 2 GLiNER ONNX detection.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup inspections before timing (default: 1).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path for the structured JSON benchmark report.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional output path for the Markdown benchmark summary table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    samples = load_dataset(args.dataset)
    reports: list[BenchmarkReport] = []

    if args.mode in ("layer1", "both"):
        layer1_engine = DefaultPrivacyEngine()
        reports.append(run_benchmark("layer1", layer1_engine, samples, warmup=args.warmup))

    if args.mode in ("layer1+layer2", "both"):
        detector = GlinerOnnxDetector(
            model_id=args.model_id,
            model_path=args.model_path,
            threshold=args.threshold,
        )
        if not detector.is_ready():
            print(
                "Error: GlinerOnnxDetector failed to initialize. "
                "Install optional NER dependencies (`uv sync --extra ner`) and verify "
                "model access (--model-id / --model-path).",
                file=sys.stderr,
            )
            return 1
        combined_engine = DefaultPrivacyEngine(neural_detector=detector)
        reports.append(run_benchmark("layer1+layer2", combined_engine, samples, warmup=args.warmup))

    markdown = format_markdown_report(reports)
    print(markdown, end="")

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")

    if args.json_out is not None:
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset": str(args.dataset),
            "sample_count": len(samples),
            "reports": [report_to_dict(report) for report in reports],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
