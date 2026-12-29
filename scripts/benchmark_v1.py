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
    format_threshold_sweep_markdown,
    load_dataset,
    parse_thresholds,
    report_to_dict,
    run_benchmark,
    run_threshold_sweep,
    sweep_result_to_dict,
)
from ironveil.privacy import (
    DefaultPrivacyEngine,
    GlinerOnnxDetector,
    NeuralNerDetector,
    TokenClassificationNerOnnxDetector,
)

_DETECTOR_UNREADY_MESSAGE = (
    "Error: Layer 2 ONNX NER detector failed to initialize. "
    "Install optional NER dependencies (`uv sync --extra ner`) and verify "
    "model access (--backend / --model-id / --model-path)."
)


class _DetectorNotReadyError(RuntimeError):
    """Raised when a Layer 2 ONNX NER detector fails to initialize."""


def _build_layer2_engine(
    *,
    model_id: str,
    model_path: Path | None,
    threshold: float,
    backend: str = "gliner",
    onnx_model_file: str | None = None,
    postprocess: bool = True,
) -> DefaultPrivacyEngine:
    detector: NeuralNerDetector
    if backend == "token_classification":
        detector = TokenClassificationNerOnnxDetector(
            model_id=model_id,
            model_path=model_path,
            threshold=threshold,
            onnx_model_file=onnx_model_file,
            postprocess=postprocess,
        )
    else:
        detector = GlinerOnnxDetector(
            model_id=model_id,
            model_path=model_path,
            threshold=threshold,
            onnx_model_file=onnx_model_file,
            postprocess=postprocess,
        )
    if not detector.is_ready():
        raise _DetectorNotReadyError
    return DefaultPrivacyEngine(neural_detector=detector)


def _build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description=(
            "Run IronVeil benchmark (Layer 1 only, Layer 1 + Layer 2 GLiNER ONNX, both, "
            "or a Layer 2 multi-threshold sweep) on a synthetic Indonesian evaluation dataset."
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
        default=None,
        help=(
            "Execution mode: layer1 (offline, default), layer1+layer2 (GLiNER ONNX), or both. "
            "Defaults to layer1+layer2 when --thresholds is provided."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("gliner", "token_classification"),
        default=settings.ner_onnx_backend,
        help=(
            "Layer 2 Neural NER adapter backend: gliner (default) or token_classification "
            "(BIO mDeBERTa-v3/IndoBERT ONNX)."
        ),
    )
    parser.add_argument(
        "--model-id",
        default=settings.ner_onnx_model_id,
        help="HuggingFace ONNX model ID for the selected Layer 2 NER backend.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(settings.ner_onnx_model_path) if settings.ner_onnx_model_path else None,
        help="Optional local directory containing GLiNER ONNX model files.",
    )
    parser.add_argument(
        "--onnx-model-file",
        type=str,
        default=None,
        help=(
            "Optional relative ONNX model filename inside the repo or local model directory "
            "(e.g. 'onnx/model.onnx' or 'onnx/model_int8.onnx')."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.ner_onnx_threshold,
        help="Confidence threshold for single-run Layer 2 GLiNER ONNX detection.",
    )
    parser.add_argument(
        "--thresholds",
        type=str,
        default=None,
        help=(
            "Comma-separated Layer 2 confidence thresholds in [0.0, 1.0] for a "
            "multi-threshold sweep (e.g. '0.3,0.4,0.5,0.6,0.7')."
        ),
    )
    parser.add_argument(
        "--postprocess",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable Layer 2 deterministic post-processing guardrails (default: enabled). "
            "Use --no-postprocess for before-vs-after A/B evaluation."
        ),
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


def _build_base_payload(dataset: Path, sample_count: int) -> dict[str, object]:
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": str(dataset),
        "sample_count": sample_count,
    }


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

    if args.thresholds is not None:
        if args.mode not in (None, "layer1+layer2"):
            parser.error("--thresholds is only supported with --mode layer1+layer2.")
        try:
            thresholds = parse_thresholds(args.thresholds)
        except ValueError as exc:
            parser.error(str(exc))

        samples = load_dataset(args.dataset)

        try:
            sweep_results = run_threshold_sweep(
                thresholds,
                lambda threshold: _build_layer2_engine(
                    model_id=args.model_id,
                    model_path=args.model_path,
                    threshold=threshold,
                    backend=args.backend,
                    onnx_model_file=args.onnx_model_file,
                    postprocess=args.postprocess,
                ),
                samples,
                warmup=args.warmup,
            )
        except _DetectorNotReadyError:
            print(_DETECTOR_UNREADY_MESSAGE, file=sys.stderr)
            return 1

        markdown = format_threshold_sweep_markdown(sweep_results)
        payload: dict[str, object] = {
            **_build_base_payload(args.dataset, len(samples)),
            "mode": "layer1+layer2",
            "backend": args.backend,
            "postprocess": args.postprocess,
            "thresholds": thresholds,
            "sweep": [sweep_result_to_dict(item) for item in sweep_results],
        }
        if args.onnx_model_file is not None:
            payload["onnx_model_file"] = args.onnx_model_file
        _write_outputs(
            markdown,
            payload,
            markdown_out=args.markdown_out,
            json_out=args.json_out,
        )
        return 0

    mode = args.mode or "layer1"
    samples = load_dataset(args.dataset)
    reports: list[BenchmarkReport] = []

    if mode in ("layer1", "both"):
        layer1_engine = DefaultPrivacyEngine()
        reports.append(run_benchmark("layer1", layer1_engine, samples, warmup=args.warmup))

    if mode in ("layer1+layer2", "both"):
        try:
            combined_engine = _build_layer2_engine(
                model_id=args.model_id,
                model_path=args.model_path,
                threshold=args.threshold,
                backend=args.backend,
                onnx_model_file=args.onnx_model_file,
                postprocess=args.postprocess,
            )
        except _DetectorNotReadyError:
            print(_DETECTOR_UNREADY_MESSAGE, file=sys.stderr)
            return 1
        reports.append(run_benchmark("layer1+layer2", combined_engine, samples, warmup=args.warmup))

    markdown = format_markdown_report(reports)
    single_payload: dict[str, object] = {
        **_build_base_payload(args.dataset, len(samples)),
        "reports": [report_to_dict(report) for report in reports],
    }
    if mode in ("layer1+layer2", "both"):
        single_payload["backend"] = args.backend
        single_payload["postprocess"] = args.postprocess
        if args.onnx_model_file is not None:
            single_payload["onnx_model_file"] = args.onnx_model_file
    _write_outputs(
        markdown,
        single_payload,
        markdown_out=args.markdown_out,
        json_out=args.json_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
