"""Tests for the V1 benchmark runner and CLI script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ironveil.eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from ironveil.eval.runner import run_benchmark
from ironveil.privacy.engine import DefaultPrivacyEngine
from ironveil.privacy.ner_onnx import FakeNeuralNerDetector

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_v1  # noqa: E402


def test_run_benchmark_layer1_and_layer1_plus_layer2_over_synthetic_dataset() -> None:
    samples = load_dataset(DEFAULT_DATASET_PATH)

    layer1_engine = DefaultPrivacyEngine()
    layer1_report = run_benchmark("layer1", layer1_engine, samples, warmup=1)

    assert layer1_report.mode == "layer1"
    assert layer1_report.total_samples == len(samples)
    assert layer1_report.hard_negative_samples >= 10
    assert layer1_report.hard_negative_fpr == 0.0
    assert layer1_report.per_entity["NIK"].recall == 1.0
    assert layer1_report.per_entity["NPWP"].recall == 1.0
    assert layer1_report.per_entity["PHONE"].recall == 1.0
    assert layer1_report.per_entity["PAYMENT_CARD"].recall == 1.0
    assert layer1_report.per_entity["SECRET"].recall == 1.0
    assert layer1_report.per_entity["PERSON"].recall == 0.0
    assert layer1_report.per_entity["ADDRESS"].recall == 0.0
    assert layer1_report.latency.p50_ms >= 0.0
    assert layer1_report.latency.p95_ms >= layer1_report.latency.p50_ms

    # Layer 1 + Layer 2 with an injectable offline FakeNeuralNerDetector detects PERSON/ADDRESS.
    fake_ner = FakeNeuralNerDetector(
        entities={
            "Budi Santoso": "PERSON",
            "Jl. Sudirman No. 45, Jakarta Selatan": "ADDRESS",
        }
    )
    combined_engine = DefaultPrivacyEngine(neural_detector=fake_ner)
    combined_report = run_benchmark("layer1+layer2", combined_engine, samples, warmup=1)

    assert combined_report.mode == "layer1+layer2"
    assert combined_report.per_entity["PERSON"].tp > 0
    assert combined_report.per_entity["ADDRESS"].tp > 0
    assert combined_report.micro.recall > layer1_report.micro.recall
    assert combined_report.hard_negative_fpr == 0.0


def test_benchmark_cli_layer1_writes_markdown_and_json(tmp_path: Path) -> None:
    json_out = tmp_path / "v1_report.json"
    md_out = tmp_path / "v1_report.md"

    exit_code = benchmark_v1.main(
        [
            "--mode",
            "layer1",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--warmup",
            "0",
        ]
    )

    assert exit_code == 0
    assert json_out.is_file()
    assert md_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["dataset"].endswith("v1_indonesian_synthetic.jsonl")
    assert len(payload["reports"]) == 1
    assert payload["reports"][0]["mode"] == "layer1"
    assert payload["reports"][0]["hard_negative_fpr"] == 0.0
    assert "NIK" in payload["reports"][0]["per_entity"]

    markdown = md_out.read_text(encoding="utf-8")
    assert "# IronVeil V1 Baseline Benchmark Report" in markdown
    assert "`layer1`" in markdown
    assert "`NIK`" in markdown


def test_benchmark_cli_both_mode_and_unready_detector(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    json_out = tmp_path / "both_report.json"

    def _fake_ready_detector(**_kwargs: object) -> FakeNeuralNerDetector:
        return FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}, ready=True)

    monkeypatch.setattr(benchmark_v1, "GlinerOnnxDetector", _fake_ready_detector)
    exit_code = benchmark_v1.main(
        [
            "--mode",
            "both",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--json-out",
            str(json_out),
            "--warmup",
            "0",
        ]
    )
    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert [r["mode"] for r in payload["reports"]] == ["layer1", "layer1+layer2"]
    assert payload["reports"][1]["per_entity"]["PERSON"]["tp"] > 0

    def _fake_unready_detector(**_kwargs: object) -> FakeNeuralNerDetector:
        return FakeNeuralNerDetector(ready=False)

    monkeypatch.setattr(benchmark_v1, "GlinerOnnxDetector", _fake_unready_detector)
    assert (
        benchmark_v1.main(
            [
                "--mode",
                "layer1+layer2",
                "--dataset",
                str(DEFAULT_DATASET_PATH),
                "--warmup",
                "0",
            ]
        )
        == 1
    )
