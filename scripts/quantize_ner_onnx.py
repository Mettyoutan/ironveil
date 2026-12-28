"""Generate a local dynamic INT8 quantized variant of a GLiNER ONNX model."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ironveil.config import Settings
from ironveil.privacy.ner_onnx import DEFAULT_GLINER_ONNX_FILE

DEFAULT_INT8_ONNX_FILE = "onnx/model_int8.onnx"
QuantizerFn = Callable[[Path, Path], None]


@dataclass(frozen=True)
class QuantizationSummary:
    """Metadata produced after dynamic INT8 quantization of a GLiNER ONNX model."""

    source_dir: Path
    output_dir: Path
    source_onnx_path: Path
    output_onnx_path: Path
    output_onnx_file: str
    source_bytes: int
    output_bytes: int
    copied_files: tuple[str, ...]

    @property
    def size_reduction_pct(self) -> float:
        if self.source_bytes <= 0:
            return 0.0
        return (1.0 - (self.output_bytes / self.source_bytes)) * 100.0


def _default_dynamic_int8_quantizer(model_input: Path, model_output: Path) -> None:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Dynamic ONNX quantization requires `onnxruntime` and `onnx`. "
            "Run with: uv run --extra ner --with onnx python scripts/quantize_ner_onnx.py ..."
        ) from exc

    model_output.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(model_input),
        model_output=str(model_output),
        weight_type=QuantType.QInt8,
    )


def _copy_non_onnx_metadata(source_dir: Path, output_dir: Path) -> list[str]:
    """Copy tokenizer and config files needed by GlinerOnnxDetector, excluding *.onnx weights."""
    copied: list[str] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        if path.suffix.lower() in {".onnx", ".onnx_data"} or rel.parts[0] == "onnx":
            continue
        if rel.name.startswith("."):
            continue
        dest = output_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied.append(rel.as_posix())
    return copied


def quantize_gliner_onnx(
    *,
    source_dir: Path,
    output_dir: Path,
    source_onnx_file: str = DEFAULT_GLINER_ONNX_FILE,
    output_onnx_file: str = DEFAULT_INT8_ONNX_FILE,
    quantizer: QuantizerFn | None = None,
) -> QuantizationSummary:
    """Quantize a local FP32 GLiNER ONNX model to INT8 and copy tokenizer/config files."""
    resolved_source = source_dir.resolve()
    source_onnx_path = resolved_source / source_onnx_file
    if not source_onnx_path.is_file():
        raise FileNotFoundError(f"Source ONNX model not found: {source_onnx_path}")

    resolved_output = output_dir.resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    copied = _copy_non_onnx_metadata(resolved_source, resolved_output)

    output_onnx_path = resolved_output / output_onnx_file
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    run_quantizer = quantizer or _default_dynamic_int8_quantizer
    run_quantizer(source_onnx_path, output_onnx_path)
    if not output_onnx_path.is_file():
        raise RuntimeError(f"Quantizer did not produce output file: {output_onnx_path}")

    return QuantizationSummary(
        source_dir=resolved_source,
        output_dir=resolved_output,
        source_onnx_path=source_onnx_path,
        output_onnx_path=output_onnx_path,
        output_onnx_file=output_onnx_file,
        source_bytes=source_onnx_path.stat().st_size,
        output_bytes=output_onnx_path.stat().st_size,
        copied_files=tuple(copied),
    )


def _resolve_source_dir(*, model_id: str, source_dir: Path | None, local_files_only: bool) -> Path:
    if source_dir is not None:
        return source_dir

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=model_id,
        local_files_only=local_files_only,
        allow_patterns=[
            "*.json",
            "spm.model",
            "tokenizer*",
            DEFAULT_GLINER_ONNX_FILE,
            "model.onnx",
        ],
    )
    return Path(downloaded)


def _build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description=(
            "Generate a dynamic INT8 quantized ONNX variant of a Layer 2 GLiNER model "
            "into a local directory runnable by GlinerOnnxDetector."
        )
    )
    parser.add_argument(
        "--model-id",
        default=settings.ner_onnx_model_id,
        help="HuggingFace repo ID to resolve when --source-dir is not provided.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Optional local directory containing the FP32 GLiNER ONNX export.",
    )
    parser.add_argument(
        "--source-onnx-file",
        default=DEFAULT_GLINER_ONNX_FILE,
        help=f"Relative path to FP32 ONNX weights (default: {DEFAULT_GLINER_ONNX_FILE}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for quantized INT8 ONNX weights and tokenizer/config files.",
    )
    parser.add_argument(
        "--output-onnx-file",
        default=DEFAULT_INT8_ONNX_FILE,
        help=f"Relative path for INT8 ONNX output (default: {DEFAULT_INT8_ONNX_FILE}).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Resolve --model-id only from local HuggingFace cache without network access.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write quantization metadata summary as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        source_dir = _resolve_source_dir(
            model_id=args.model_id,
            source_dir=args.source_dir,
            local_files_only=args.local_files_only,
        )
        summary = quantize_gliner_onnx(
            source_dir=source_dir,
            output_dir=args.output_dir,
            source_onnx_file=args.source_onnx_file,
            output_onnx_file=args.output_onnx_file,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload = {
        "source_dir": str(summary.source_dir),
        "output_dir": str(summary.output_dir),
        "source_onnx_path": str(summary.source_onnx_path),
        "output_onnx_path": str(summary.output_onnx_path),
        "output_onnx_file": summary.output_onnx_file,
        "source_bytes": summary.source_bytes,
        "output_bytes": summary.output_bytes,
        "size_reduction_pct": round(summary.size_reduction_pct, 2),
        "copied_files": list(summary.copied_files),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    src_mb = summary.source_bytes / (1024 * 1024)
    out_mb = summary.output_bytes / (1024 * 1024)
    print(
        f"Quantized {summary.source_onnx_path} ({src_mb:.2f} MB) -> "
        f"{summary.output_onnx_path} ({out_mb:.2f} MB, -{summary.size_reduction_pct:.1f}%)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
