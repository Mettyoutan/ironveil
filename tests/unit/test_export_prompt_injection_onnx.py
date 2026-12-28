"""Unit tests for the Prompt Injection ONNX INT8 export/staging CLI helper."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from export_prompt_injection_onnx import (
    DEFAULT_BINARY_ID2LABEL,
    build_parser,
    ensure_binary_id2label,
)


def test_ensure_binary_id2label_injects_labels_when_missing(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"model_type": "deberta-v2"}), encoding="utf-8")

    updated = ensure_binary_id2label(config_path)

    assert updated is True
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["id2label"] == DEFAULT_BINARY_ID2LABEL
    assert saved["label2id"] == {"BENIGN": 0, "INJECTION": 1}


def test_ensure_binary_id2label_preserves_existing_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    existing = {"0": "SAFE", "1": "INJECTION"}
    config_path.write_text(
        json.dumps({"model_type": "deberta-v2", "id2label": existing}),
        encoding="utf-8",
    )

    updated = ensure_binary_id2label(config_path)

    assert updated is False
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["id2label"] == existing


def test_ensure_binary_id2label_rejects_non_object_json(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text('["not", "an", "object"]', encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        ensure_binary_id2label(config_path)


def test_build_parser_parses_export_and_staging_options(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--model-id",
            "proventra/mdeberta-v3-base-prompt-injection",
            "--output-dir",
            str(tmp_path),
            "--opset",
            "14",
        ]
    )

    assert args.model_id == "proventra/mdeberta-v3-base-prompt-injection"
    assert args.output_dir == tmp_path
    assert args.opset == 14
    assert args.source_onnx_subdir is None
    assert args.ensure_binary_id2label is False
