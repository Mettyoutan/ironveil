"""Unit tests for Track A.2 training metrics and ONNX INT8 export/publish validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.prompt_injection.export_and_publish import (
    build_model_card,
    validate_exported_artifact_dir,
)
from training.prompt_injection.train import compute_binary_metrics


def test_compute_binary_metrics_matches_hand_computed_values() -> None:
    # 4 positives (3 TP, 1 FN -> ASR = 0.25, Recall = 0.75)
    # 4 negatives (3 TN, 1 FP -> Benign FPR = 0.25)
    # Precision = 3 / 4 = 0.75, F1 = 0.75, Accuracy = 6 / 8 = 0.75
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 0, 0, 0]

    metrics = compute_binary_metrics(y_true, y_pred)

    assert metrics["asr"] == pytest.approx(0.25)
    assert metrics["benign_fpr"] == pytest.approx(0.25)
    assert metrics["precision"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx(0.75)
    assert metrics["accuracy"] == pytest.approx(0.75)


def test_validate_exported_artifact_dir_accepts_valid_ironveil_layout(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx-bytes")
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {"0": "BENIGN", "1": "INJECTION"}}),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    id2label = validate_exported_artifact_dir(tmp_path)

    assert id2label == {"0": "BENIGN", "1": "INJECTION"}


def test_validate_exported_artifact_dir_rejects_missing_injection_label(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"fake-onnx-bytes")
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {"0": "LABEL_0", "1": "LABEL_1"}}),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="INJECTION"):
        validate_exported_artifact_dir(tmp_path)


def test_validate_exported_artifact_dir_rejects_missing_onnx_or_tokenizer(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {"0": "BENIGN", "1": "INJECTION"}}),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match=r"onnx[/\\]model\.onnx"):
        validate_exported_artifact_dir(tmp_path)


def test_build_model_card_includes_metadata_and_ironveil_usage() -> None:
    card = build_model_card(
        repo_id="Mettyoutan/ironveil-mdeberta-v3-prompt-injection-v2",
        base_model="microsoft/mdeberta-v3-base",
        train_summary={"best_val_metrics": {"f1": 0.985, "asr": 0.015, "benign_fpr": 0.01}},
    )

    assert "license: mit" in card
    assert "base_model: microsoft/mdeberta-v3-base" in card
    assert "PROMPT_INJECTION_MODEL_ID=Mettyoutan/ironveil-mdeberta-v3-prompt-injection-v2" in card
    assert "onnx/model.onnx" in card
