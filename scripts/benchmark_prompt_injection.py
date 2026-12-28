"""Runnable Prompt Injection ASR/FPR benchmark and threshold sweep CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from ironveil.config import Settings
from ironveil.eval import (
    PROMPT_INJECTION_DATASET_PATH,
    format_prompt_injection_markdown_report,
    format_prompt_injection_threshold_sweep_markdown,
    load_prompt_injection_dataset,
    prompt_injection_report_to_dict,
    prompt_injection_sweep_result_to_dict,
    run_prompt_injection_benchmark,
    run_prompt_injection_threshold_sweep,
    validate_thresholds,
)
from ironveil.guardrails.prompt_injection import OnnxPromptInjectionDetector

_DETECTOR_UNREADY_MESSAGE = (
    "Error: OnnxPromptInjectionDetector failed to initialize. "
    "Install optional NER/ONNX dependencies (`uv sync --extra ner`) and verify "
    "model access (--model-id / --model-path)."
)


def _parse_thresholds(raw: str) -> list[float]:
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


def _build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description=(
            "Run IronVeil Prompt Injection Guardrail benchmark (ASR, benign FPR, "
            "precision/recall/F1, p50/p95 latency) with optional multi-threshold sweep."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROMPT_INJECTION_DATASET_PATH,
        help="Path to Prompt Injection JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--model-id",
        default=settings.prompt_injection_model_id,
        help="HuggingFace ONNX model ID for OnnxPromptInjectionDetector.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=(
            Path(settings.prompt_injection_model_path)
            if settings.prompt_injection_model_path
            else None
        ),
        help="Optional local directory containing Prompt Injection ONNX model files.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.prompt_injection_threshold,
        help="Decision threshold in [0.0, 1.0] for single-run evaluation.",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help=(
            "Comma-separated thresholds in [0.0, 1.0] for a multi-threshold sweep "
            "(e.g. '0.1,0.3,0.5,0.7,0.9')."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup inferences before timing (default: 1).",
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
        help="Optional output path for the Markdown benchmark summary.",
    )
    return parser


def _write_outputs(
    markdown: str,
    json_payload: dict[str, object],
    *,
    markdown_out: Path | None,
    json_out: Path | None,
) -> None:
    print(markdown, end="")

    if markdown_out is not None:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(markdown, encoding="utf-8")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    thresholds: list[float] | None = None
    if args.thresholds is not None:
        try:
            thresholds = _parse_thresholds(args.thresholds)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        try:
            validate_thresholds([args.threshold])
        except ValueError as exc:
            parser.error(str(exc))

    samples = load_prompt_injection_dataset(args.dataset)
    detector = OnnxPromptInjectionDetector(
        model_id=args.model_id,
        model_path=args.model_path,
        threshold=args.threshold,
    )
    if not detector.is_ready():
        print(_DETECTOR_UNREADY_MESSAGE, file=sys.stderr)
        return 1

    base_payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "sample_count": len(samples),
        "model_id": args.model_id,
        "model_path": str(args.model_path) if args.model_path is not None else None,
    }

    if thresholds is not None:
        sweep_results = run_prompt_injection_threshold_sweep(
            detector,
            samples,
            thresholds,
            warmup=args.warmup,
        )
        markdown = format_prompt_injection_threshold_sweep_markdown(sweep_results)
        payload: dict[str, object] = {
            **base_payload,
            "thresholds": thresholds,
            "sweep": [prompt_injection_sweep_result_to_dict(item) for item in sweep_results],
        }
    else:
        report = run_prompt_injection_benchmark(
            detector,
            samples,
            threshold=args.threshold,
            warmup=args.warmup,
        )
        markdown = format_prompt_injection_markdown_report(report)
        payload = {
            **base_payload,
            "threshold": args.threshold,
            "report": prompt_injection_report_to_dict(report),
        }

    _write_outputs(
        markdown,
        payload,
        markdown_out=args.markdown_out,
        json_out=args.json_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
