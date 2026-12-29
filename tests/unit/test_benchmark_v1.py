"""Tests for the V1 benchmark runner and CLI script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ironveil.eval import (
    DEFAULT_DATASET_PATH,
    V2_DATASET_PATH,
    DatasetSample,
    GroundTruthSpan,
    format_threshold_sweep_markdown,
    load_dataset,
    run_benchmark,
    run_threshold_sweep,
    sweep_result_to_dict,
)
from ironveil.privacy.engine import DefaultPrivacyEngine
from ironveil.privacy.ner_onnx import FakeNeuralNerDetector
from ironveil.privacy.primitives import DetectedSpan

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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    json_out = tmp_path / "both_report.json"

    def _fake_ready_detector(**_kwargs: object) -> FakeNeuralNerDetector:
        return FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}, ready=True)

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_ready_detector)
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

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_unready_detector)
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


def _threshold_sensitive_detector(threshold: float) -> FakeNeuralNerDetector:
    """Offline detector emitting spans with fixed confidence scores filtered by threshold."""
    scored_phrases: list[tuple[str, str, float]] = [
        ("Rina Wijaya", "PERSON", 0.85),
        ("Jl. Merdeka No. 10, Bandung", "ADDRESS", 0.65),
        ("Kantor Cabang", "ADDRESS", 0.40),
    ]

    def _spans_fn(text: str) -> list[DetectedSpan]:
        found: list[DetectedSpan] = []
        for phrase, entity_type, score in scored_phrases:
            if score < threshold:
                continue
            start = text.find(phrase)
            if start != -1:
                found.append(
                    DetectedSpan(
                        entity_type=entity_type,
                        start=start,
                        end=start + len(phrase),
                        score=score,
                        text=phrase,
                        source="neural_ner",
                    )
                )
        return found

    return FakeNeuralNerDetector(spans_fn=_spans_fn, ready=True)


def test_run_benchmark_single_threshold_over_v2_dataset() -> None:
    v2_samples = load_dataset(V2_DATASET_PATH)
    assert len(v2_samples) == 140

    # Pick a real PERSON and ADDRESS span from Dataset v2 so the offline fake hits both.
    person_text = next(
        span.text for s in v2_samples for span in s.spans if span.entity_type == "PERSON"
    )
    address_text = next(
        span.text for s in v2_samples for span in s.spans if span.entity_type == "ADDRESS"
    )
    fake_ner = FakeNeuralNerDetector(
        entities={person_text: "PERSON", address_text: "ADDRESS"},
        ready=True,
    )
    engine = DefaultPrivacyEngine(neural_detector=fake_ner)
    report = run_benchmark("layer1+layer2", engine, v2_samples, warmup=0)

    assert report.mode == "layer1+layer2"
    assert report.total_samples == 140
    assert report.hard_negative_samples == 35
    assert report.per_entity["PERSON"].tp >= 1
    assert report.per_entity["ADDRESS"].tp >= 1
    assert report.char_per_entity["PERSON"].recall > 0.0
    assert report.char_per_entity["ADDRESS"].recall > 0.0


def test_run_threshold_sweep_and_formatters() -> None:
    samples = [
        DatasetSample(
            sample_id="sweep-person-addr",
            category="mixed",
            text="Nasabah Rina Wijaya tinggal di Jl. Merdeka No. 10, Bandung.",
            spans=(
                GroundTruthSpan(entity_type="PERSON", start=8, end=19, text="Rina Wijaya"),
                GroundTruthSpan(
                    entity_type="ADDRESS",
                    start=31,
                    end=58,
                    text="Jl. Merdeka No. 10, Bandung",
                ),
            ),
        ),
        DatasetSample(
            sample_id="sweep-hard-neg",
            category="hard_negative",
            text="Silakan datang ke Kantor Cabang terdekat untuk verifikasi.",
            spans=(),
        ),
    ]

    results = run_threshold_sweep(
        [0.3, 0.5, 0.8],
        lambda t: DefaultPrivacyEngine(neural_detector=_threshold_sensitive_detector(t)),
        samples,
        warmup=0,
    )

    assert [r.threshold for r in results] == [0.3, 0.5, 0.8]

    # At 0.30: PERSON (0.85) + ADDRESS (0.65) detected, plus hard-neg FP (0.40) -> FPR 1.0
    assert results[0].report.char_per_entity["PERSON"].recall == 1.0
    assert results[0].report.char_per_entity["ADDRESS"].recall == 1.0
    assert results[0].report.hard_negative_fpr == 1.0

    # At 0.50: PERSON (0.85) + ADDRESS (0.65) detected, hard-neg FP suppressed -> FPR 0.0
    assert results[1].report.char_per_entity["PERSON"].recall == 1.0
    assert results[1].report.char_per_entity["ADDRESS"].recall == 1.0
    assert results[1].report.hard_negative_fpr == 0.0

    # At 0.80: PERSON (0.85) detected, ADDRESS (0.65) missed -> ADDRESS recall 0.0, FPR 0.0
    assert results[2].report.char_per_entity["PERSON"].recall == 1.0
    assert results[2].report.char_per_entity["ADDRESS"].recall == 0.0
    assert results[2].report.hard_negative_fpr == 0.0

    markdown = format_threshold_sweep_markdown(results)
    assert "Threshold" in markdown
    assert "Micro F1" in markdown
    assert "Char Micro F1" in markdown
    assert "PERSON Char R" in markdown
    assert "ADDRESS Char R" in markdown
    assert "Hard-Neg FPR" in markdown
    assert "`0.30`" in markdown
    assert "`0.50`" in markdown
    assert "`0.80`" in markdown
    assert "1.0000 (1/1)" in markdown
    assert "0.0000 (0/1)" in markdown

    serialized = sweep_result_to_dict(results[1])
    assert serialized["threshold"] == 0.5
    assert serialized["report"]["mode"] == "layer1+layer2"
    assert serialized["report"]["char_per_entity"]["PERSON"]["recall"] == 1.0
    assert serialized["report"]["hard_negative_fpr"] == 0.0


@pytest.mark.parametrize(
    "bad_thresholds",
    [[], [-0.1], [1.1], [float("nan")], [float("inf")], [0.5, 0.5]],
)
def test_run_threshold_sweep_rejects_invalid_thresholds(bad_thresholds: list[float]) -> None:
    with pytest.raises(ValueError):
        run_threshold_sweep(
            bad_thresholds,
            lambda _t: DefaultPrivacyEngine(),
            [],
            warmup=0,
        )


def test_benchmark_cli_default_dataset_is_v1_and_mode_is_layer1(tmp_path: Path) -> None:
    json_out = tmp_path / "default_report.json"

    exit_code = benchmark_v1.main(["--json-out", str(json_out), "--warmup", "0"])

    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert Path(payload["dataset"]) == DEFAULT_DATASET_PATH
    assert [r["mode"] for r in payload["reports"]] == ["layer1"]


def test_benchmark_cli_threshold_sweep_writes_markdown_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_path = tmp_path / "mini_sweep.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "mini-1",
                        "category": "mixed",
                        "text": "Nasabah Rina Wijaya tinggal di Jl. Merdeka No. 10, Bandung.",
                        "spans": [
                            {
                                "entity_type": "PERSON",
                                "start": 8,
                                "end": 19,
                                "text": "Rina Wijaya",
                            },
                            {
                                "entity_type": "ADDRESS",
                                "start": 31,
                                "end": 58,
                                "text": "Jl. Merdeka No. 10, Bandung",
                            },
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "mini-hn",
                        "category": "hard_negative",
                        "text": "Silakan datang ke Kantor Cabang terdekat untuk verifikasi.",
                        "spans": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    seen_thresholds: list[float] = []

    def _fake_detector(**kwargs: object) -> FakeNeuralNerDetector:
        threshold = kwargs["threshold"]
        assert isinstance(threshold, float)
        seen_thresholds.append(threshold)
        return _threshold_sensitive_detector(threshold)

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_detector)

    json_out = tmp_path / "sweep.json"
    md_out = tmp_path / "sweep.md"
    exit_code = benchmark_v1.main(
        [
            "--dataset",
            str(dataset_path),
            "--thresholds",
            "0.3, 0.5, 0.8",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--warmup",
            "0",
        ]
    )

    assert exit_code == 0
    assert seen_thresholds == [0.3, 0.5, 0.8]
    assert json_out.is_file()
    assert md_out.is_file()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["mode"] == "layer1+layer2"
    assert payload["thresholds"] == [0.3, 0.5, 0.8]
    assert payload["sample_count"] == 2
    assert len(payload["sweep"]) == 3
    assert [entry["threshold"] for entry in payload["sweep"]] == [0.3, 0.5, 0.8]
    assert payload["sweep"][0]["report"]["hard_negative_fpr"] == 1.0
    assert payload["sweep"][1]["report"]["hard_negative_fpr"] == 0.0
    assert payload["sweep"][1]["report"]["char_per_entity"]["PERSON"]["recall"] == 1.0
    assert payload["sweep"][1]["report"]["char_per_entity"]["ADDRESS"]["recall"] == 1.0
    assert payload["sweep"][2]["report"]["char_per_entity"]["ADDRESS"]["recall"] == 0.0

    markdown = md_out.read_text(encoding="utf-8")
    assert "# IronVeil Layer 2 Threshold Sweep Report" in markdown
    assert "PERSON Char R" in markdown
    assert "ADDRESS Char R" in markdown
    assert "`0.30`" in markdown
    assert "`0.50`" in markdown
    assert "`0.80`" in markdown


def test_benchmark_cli_threshold_sweep_unready_detector_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_unready_detector(**_kwargs: object) -> FakeNeuralNerDetector:
        return FakeNeuralNerDetector(ready=False)

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_unready_detector)

    json_out = tmp_path / "should_not_exist.json"
    exit_code = benchmark_v1.main(
        [
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--mode",
            "layer1+layer2",
            "--thresholds",
            "0.3,0.5",
            "--json-out",
            str(json_out),
            "--warmup",
            "0",
        ]
    )

    assert exit_code == 1
    assert not json_out.exists()


@pytest.mark.parametrize(
    ("extra_args", "expected_postprocess"),
    [
        ([], True),
        (["--postprocess"], True),
        (["--no-postprocess"], False),
    ],
)
def test_benchmark_cli_postprocess_flag_forwards_to_detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    expected_postprocess: bool,
) -> None:
    seen_postprocess: list[object] = []

    def _fake_detector(**kwargs: object) -> FakeNeuralNerDetector:
        seen_postprocess.append(kwargs.get("postprocess"))
        return FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}, ready=True)

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_detector)

    json_out = tmp_path / "single.json"
    exit_code = benchmark_v1.main(
        [
            "--mode",
            "layer1+layer2",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--json-out",
            str(json_out),
            "--warmup",
            "0",
            *extra_args,
        ]
    )

    assert exit_code == 0
    assert seen_postprocess == [expected_postprocess]
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["postprocess"] is expected_postprocess

    seen_postprocess.clear()
    sweep_json_out = tmp_path / "sweep.json"
    sweep_exit = benchmark_v1.main(
        [
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--thresholds",
            "0.4,0.5",
            "--json-out",
            str(sweep_json_out),
            "--warmup",
            "0",
            *extra_args,
        ]
    )

    assert sweep_exit == 0
    assert seen_postprocess == [expected_postprocess, expected_postprocess]
    sweep_payload = json.loads(sweep_json_out.read_text(encoding="utf-8"))
    assert sweep_payload["postprocess"] is expected_postprocess


def test_benchmark_cli_onnx_model_file_flag_forwards_to_detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_files: list[object] = []

    def _fake_detector(**kwargs: object) -> FakeNeuralNerDetector:
        seen_files.append(kwargs.get("onnx_model_file"))
        return FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}, ready=True)

    monkeypatch.setattr(benchmark_v1, "build_neural_ner_detector", _fake_detector)

    json_out = tmp_path / "int8_single.json"
    exit_code = benchmark_v1.main(
        [
            "--mode",
            "layer1+layer2",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--onnx-model-file",
            "onnx/model_int8.onnx",
            "--json-out",
            str(json_out),
            "--warmup",
            "0",
        ]
    )

    assert exit_code == 0
    assert seen_files == ["onnx/model_int8.onnx"]
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["onnx_model_file"] == "onnx/model_int8.onnx"

    seen_files.clear()
    sweep_json_out = tmp_path / "int8_sweep.json"
    sweep_exit = benchmark_v1.main(
        [
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--thresholds",
            "0.4,0.5",
            "--onnx-model-file",
            "onnx/model_int8.onnx",
            "--json-out",
            str(sweep_json_out),
            "--warmup",
            "0",
        ]
    )

    assert sweep_exit == 0
    assert seen_files == ["onnx/model_int8.onnx", "onnx/model_int8.onnx"]
    sweep_payload = json.loads(sweep_json_out.read_text(encoding="utf-8"))
    assert sweep_payload["onnx_model_file"] == "onnx/model_int8.onnx"


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--thresholds", ""],
        ["--thresholds", "not-a-float"],
        ["--thresholds", "-0.1,0.5"],
        ["--thresholds", "0.5,1.2"],
        ["--thresholds", "0.3,,0.5"],
        ["--thresholds", "0.3,0.5,"],
        ["--thresholds", "0.5,0.5"],
        ["--mode", "layer1", "--thresholds", "0.3,0.5"],
        ["--mode", "both", "--thresholds", "0.3,0.5"],
    ],
)
def test_benchmark_cli_threshold_sweep_rejects_invalid_args(
    bad_argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        benchmark_v1.main([*bad_argv, "--warmup", "0"])
    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "unrecognized arguments" not in stderr
