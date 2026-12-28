"""Unit tests for the local Layer 2 GLiNER ONNX INT8 quantization CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import quantize_ner_onnx  # noqa: E402


def _create_fake_gliner_dir(root: Path, *, onnx_rel: str = "onnx/model.onnx") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    onnx_path = root / onnx_rel
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(b"fake-fp32-onnx-weights" * 100)
    (root / "config.json").write_text('{"model_type": "deberta-v2"}\n', encoding="utf-8")
    (root / "gliner_config.json").write_text('{"max_len": 384}\n', encoding="utf-8")
    (root / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (root / "spm.model").write_bytes(b"fake-spm")
    # Pre-existing quantized sibling must NOT be copied as metadata
    (onnx_path.parent / "model_fp16.onnx").write_bytes(b"ignored-fp16")
    return root


def test_quantize_gliner_onnx_copies_metadata_and_writes_quantized_model(tmp_path: Path) -> None:
    source_dir = _create_fake_gliner_dir(tmp_path / "fp32_model")
    output_dir = tmp_path / "int8_model"
    calls: list[tuple[Path, Path]] = []

    def fake_quantizer(model_input: Path, model_output: Path) -> None:
        calls.append((model_input, model_output))
        model_output.parent.mkdir(parents=True, exist_ok=True)
        model_output.write_bytes(b"fake-int8-onnx" * 20)

    summary = quantize_ner_onnx.quantize_gliner_onnx(
        source_dir=source_dir,
        output_dir=output_dir,
        source_onnx_file="onnx/model.onnx",
        output_onnx_file="onnx/model_int8.onnx",
        quantizer=fake_quantizer,
    )

    assert calls == [
        (source_dir / "onnx/model.onnx", output_dir / "onnx/model_int8.onnx"),
    ]
    assert summary.source_onnx_path == source_dir / "onnx/model.onnx"
    assert summary.output_onnx_path == output_dir / "onnx/model_int8.onnx"
    assert summary.source_bytes == (source_dir / "onnx/model.onnx").stat().st_size
    assert summary.output_bytes == (output_dir / "onnx/model_int8.onnx").stat().st_size
    assert summary.output_bytes < summary.source_bytes

    # Required tokenizer/config metadata copied; sibling ONNX binaries excluded.
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "gliner_config.json").is_file()
    assert (output_dir / "tokenizer.json").is_file()
    assert (output_dir / "tokenizer_config.json").is_file()
    assert (output_dir / "spm.model").is_file()
    assert not (output_dir / "onnx/model.onnx").exists()
    assert not (output_dir / "onnx/model_fp16.onnx").exists()


def test_quantize_gliner_onnx_rejects_missing_source_onnx(tmp_path: Path) -> None:
    source_dir = tmp_path / "empty_model"
    source_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="Source ONNX model not found"):
        quantize_ner_onnx.quantize_gliner_onnx(
            source_dir=source_dir,
            output_dir=tmp_path / "out",
            quantizer=lambda _src, _dst: None,
        )


def test_quantize_cli_runs_end_to_end_with_local_source_and_json_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_dir = _create_fake_gliner_dir(tmp_path / "fp32_cli")
    output_dir = tmp_path / "int8_cli"
    json_out = tmp_path / "summary.json"

    def _fake_quantizer(model_input: Path, model_output: Path) -> None:
        model_output.parent.mkdir(parents=True, exist_ok=True)
        model_output.write_bytes(b"int8-bytes")

    monkeypatch.setattr(quantize_ner_onnx, "_default_dynamic_int8_quantizer", _fake_quantizer)

    exit_code = quantize_ner_onnx.main(
        [
            "--source-dir",
            str(source_dir),
            "--output-dir",
            str(output_dir),
            "--json-out",
            str(json_out),
        ]
    )

    assert exit_code == 0
    assert (output_dir / "onnx/model_int8.onnx").is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["output_onnx_file"] == "onnx/model_int8.onnx"
    assert payload["output_bytes"] == len(b"int8-bytes")
    assert payload["source_bytes"] > payload["output_bytes"]
