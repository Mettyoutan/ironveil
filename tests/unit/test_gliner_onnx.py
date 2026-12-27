"""Unit tests for typed NER ONNX settings and GlinerOnnxDetector adapter."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ironveil.config import Settings
from ironveil.privacy import (
    DefaultPrivacyEngine,
    DetectedSpan,
    GlinerOnnxDetector,
    NeuralNerDetector,
    PrivacyEngineUnavailableError,
    rehydrate_text,
)


class _FakeGlinerModel:
    """Minimal stub matching GLiNER.predict_entities() return shape."""

    def __init__(
        self,
        predictions: list[dict[str, Any]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._predictions = predictions or []
        self._error = error
        self.calls: list[tuple[str, list[str], float]] = []

    def predict_entities(
        self,
        text: str,
        labels: Sequence[str],
        *,
        threshold: float = 0.5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.calls.append((text, list(labels), threshold))
        if self._error is not None:
            raise self._error
        return list(self._predictions)


def test_settings_ner_onnx_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert defaults.ner_onnx_enabled is False
    assert defaults.ner_onnx_model_id == "onnx-community/gliner_multi-v2.1"
    assert defaults.ner_onnx_model_path is None
    assert defaults.ner_onnx_threshold == 0.5

    monkeypatch.setenv("NER_ONNX_ENABLED", "true")
    monkeypatch.setenv("NER_ONNX_MODEL_ID", "custom/gliner-id")
    monkeypatch.setenv("NER_ONNX_MODEL_PATH", "/opt/models/gliner")
    monkeypatch.setenv("NER_ONNX_THRESHOLD", "0.65")

    overridden = Settings(_env_file=None)  # type: ignore[call-arg]
    assert overridden.ner_onnx_enabled is True
    assert overridden.ner_onnx_model_id == "custom/gliner-id"
    assert overridden.ner_onnx_model_path == "/opt/models/gliner"
    assert overridden.ner_onnx_threshold == 0.65


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.1])
def test_settings_rejects_out_of_range_ner_onnx_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ner_onnx_threshold=bad_threshold)  # type: ignore[call-arg]


def test_gliner_onnx_detector_normalizes_labels_filters_threshold_and_conforms_to_protocol() -> (
    None
):
    text = "Nasabah Budi Santoso tinggal di Jl. Sudirman No. 45, Jakarta Selatan (PT Nusantara)."
    budi_start = text.index("Budi Santoso")
    addr_start = text.index("Jl. Sudirman No. 45, Jakarta Selatan")
    org_start = text.index("PT Nusantara")

    fake_model = _FakeGlinerModel(
        predictions=[
            {
                "start": budi_start,
                "end": budi_start + len("Budi Santoso"),
                "text": "Budi Santoso",
                "label": "person",
                "score": 0.91,
            },
            {
                "start": addr_start,
                "end": addr_start + len("Jl. Sudirman No. 45, Jakarta Selatan"),
                "text": "Jl. Sudirman No. 45, Jakarta Selatan",
                "label": "Address",
                "score": 0.72,
            },
            # Below threshold — must be filtered out
            {
                "start": 0,
                "end": 7,
                "text": "Nasabah",
                "label": "person",
                "score": 0.49,
            },
            # Unsupported entity type — must be ignored
            {
                "start": org_start,
                "end": org_start + len("PT Nusantara"),
                "text": "PT Nusantara",
                "label": "organization",
                "score": 0.95,
            },
        ]
    )

    loader_calls: list[tuple[str, str, bool]] = []

    def fake_loader(source: str, onnx_file: str, local_only: bool) -> _FakeGlinerModel:
        loader_calls.append((source, onnx_file, local_only))
        return fake_model

    detector: NeuralNerDetector = GlinerOnnxDetector(
        model_id="onnx-community/gliner_multi-v2.1",
        threshold=0.5,
        model_loader=fake_loader,
    )

    assert detector.is_ready() is True
    assert loader_calls == [("onnx-community/gliner_multi-v2.1", "onnx/model.onnx", False)]

    spans = detector.detect(text)
    assert spans == [
        DetectedSpan(
            entity_type="PERSON",
            start=budi_start,
            end=budi_start + len("Budi Santoso"),
            score=0.91,
            text="Budi Santoso",
            source="neural_ner",
        ),
        DetectedSpan(
            entity_type="ADDRESS",
            start=addr_start,
            end=addr_start + len("Jl. Sudirman No. 45, Jakarta Selatan"),
            score=0.72,
            text="Jl. Sudirman No. 45, Jakarta Selatan",
            source="neural_ner",
        ),
    ]
    assert fake_model.calls == [(text, ["person", "address"], 0.5)]


def test_gliner_onnx_detector_prefers_local_model_path_and_autodetects_onnx_file(
    tmp_path: Path,
) -> None:
    root_model_dir = tmp_path / "root-export"
    root_model_dir.mkdir()
    (root_model_dir / "model.onnx").write_bytes(b"fake-onnx")

    loader_calls: list[tuple[str, str, bool]] = []

    def fake_loader(source: str, onnx_file: str, local_only: bool) -> _FakeGlinerModel:
        loader_calls.append((source, onnx_file, local_only))
        return _FakeGlinerModel()

    detector = GlinerOnnxDetector(
        model_id="onnx-community/gliner_multi-v2.1",
        model_path=str(root_model_dir),
        model_loader=fake_loader,
    )

    assert detector.is_ready() is True
    assert loader_calls == [(str(root_model_dir), "model.onnx", True)]
    assert detector.detect("") == []


def test_gliner_onnx_detector_retains_calibrated_default_threshold() -> None:
    fake_model = _FakeGlinerModel()
    detector = GlinerOnnxDetector(model_loader=lambda *_args: fake_model)

    assert detector.detect("Halo Budi Santoso.") == []
    assert fake_model.calls == [("Halo Budi Santoso.", ["person", "address"], 0.5)]


def test_gliner_onnx_detector_stays_fail_closed_when_model_load_fails() -> None:
    def failing_loader(source: str, onnx_file: str, local_only: bool) -> _FakeGlinerModel:
        raise OSError("model weights missing")

    detector = GlinerOnnxDetector(model_loader=failing_loader)

    assert detector.is_ready() is False
    with pytest.raises(PrivacyEngineUnavailableError):
        detector.detect("Halo Budi Santoso.")


def test_gliner_onnx_detector_marks_unready_and_raises_on_inference_error() -> None:
    detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(error=RuntimeError("ort session crash"))
    )

    assert detector.is_ready() is True
    with pytest.raises(PrivacyEngineUnavailableError):
        detector.detect("Halo Budi Santoso.")
    assert detector.is_ready() is False


def test_gliner_onnx_detector_guards_readiness_and_error_state_under_lock() -> None:
    entered = threading.Event()
    release = threading.Event()
    predict_calls = 0

    class _BlockingCrashingGlinerModel:
        def predict_entities(
            self,
            text: str,
            labels: Sequence[str],
            *,
            threshold: float = 0.5,
        ) -> list[dict[str, Any]]:
            nonlocal predict_calls
            predict_calls += 1
            entered.set()
            release.wait(timeout=2.0)
            raise RuntimeError("ort concurrent crash")

    detector = GlinerOnnxDetector(model_loader=lambda *_args: _BlockingCrashingGlinerModel())

    errors: list[Exception] = []
    ready_results: list[bool] = []

    def _run_detect(text: str) -> None:
        try:
            detector.detect(text)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def _run_ready() -> None:
        ready_results.append(detector.is_ready())

    t1 = threading.Thread(target=_run_detect, args=("Halo Budi Santoso.",))
    t1.start()
    assert entered.wait(timeout=2.0)

    t2 = threading.Thread(target=_run_detect, args=("Halo Siti Rahayu.",))
    t3 = threading.Thread(target=_run_ready)
    t2.start()
    t3.start()
    time.sleep(0.05)

    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    t3.join(timeout=2.0)

    assert predict_calls == 1
    assert len(errors) == 2
    assert all(isinstance(err, PrivacyEngineUnavailableError) for err in errors)
    assert ready_results == [False]
    assert detector.is_ready() is False


def test_gliner_onnx_detector_suppresses_standalone_honorifics_and_supports_ab_toggle() -> None:
    text = "Terima kasih Pak, baik Bu. Kepada Bapak/Ibu dan Sdr. maupun Dr. harap maklum."
    phrases = ["Pak", "Bu", "Bapak/Ibu", "Sdr.", "Dr."]
    predictions = [
        {
            "start": text.index(phrase),
            "end": text.index(phrase) + len(phrase),
            "text": phrase,
            "label": "person",
            "score": 0.82,
        }
        for phrase in phrases
    ]

    default_detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(predictions=predictions),
    )
    assert default_detector.detect(text) == []

    raw_detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(predictions=predictions),
        postprocess=False,
    )
    raw_spans = raw_detector.detect(text)
    assert [span.text for span in raw_spans] == phrases


def test_gliner_onnx_detector_suppresses_generic_roles_and_preserves_honorific_names() -> None:
    text = (
        "Koordinasi antara nasabah, pemohon, seluruh karyawan tetap, kurir, PIC, "
        "koordinator gudang, penanggung jawab logistik, Pak satpam, dan Bu resepsionis "
        "dilaporkan kepada Pak Bambang Hermanto, Ibu Siti Rahma, dan Dr. Hendra Wijaya."
    )
    suppressed_phrases = [
        "nasabah",
        "pemohon",
        "seluruh karyawan tetap",
        "kurir",
        "PIC",
        "koordinator gudang",
        "penanggung jawab logistik",
        "Pak satpam",
        "Bu resepsionis",
    ]
    preserved_phrases = [
        "Pak Bambang Hermanto",
        "Ibu Siti Rahma",
        "Dr. Hendra Wijaya",
    ]
    predictions = [
        {
            "start": text.index(phrase),
            "end": text.index(phrase) + len(phrase),
            "text": phrase,
            "label": "person",
            "score": 0.85,
        }
        for phrase in [*suppressed_phrases, *preserved_phrases]
    ]

    detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(predictions=predictions),
    )

    spans = detector.detect(text)
    assert [span.text for span in spans] == preserved_phrases
    assert all(span.entity_type == "PERSON" for span in spans)


def test_gliner_onnx_detector_suppresses_institution_preceded_person_and_keeps_nearby_person() -> (
    None
):
    text = (
        "Rujukan ke RSUD Dr. Soetomo dan Rumah Sakit Cipto Mangunkusumo, "
        "lalu transit dari Bandara Soekarno-Hatta menuju Universitas Hasanuddin "
        "dan Stasiun Gambir bersama Dr. Hendra Wijaya.\n"
        "RSUD\nBudi Santoso menunggu di loket."
    )
    suppressed_phrases = [
        "Dr. Soetomo",
        "Rumah Sakit Cipto Mangunkusumo",
        "Soekarno-Hatta",
        "Hasanuddin",
        "Gambir",
    ]
    preserved_phrases = [
        "Dr. Hendra Wijaya",
        "Budi Santoso",
    ]
    predictions = [
        {
            "start": text.index(phrase),
            "end": text.index(phrase) + len(phrase),
            "text": phrase,
            "label": "person",
            "score": 0.88,
        }
        for phrase in [*suppressed_phrases, *preserved_phrases]
    ]

    detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(predictions=predictions),
    )

    spans = detector.detect(text)
    assert [span.text for span in spans] == preserved_phrases
    assert all(span.entity_type == "PERSON" for span in spans)


def test_privacy_engine_with_gliner_postprocessing_preserves_layer1_and_rehydration() -> None:
    nik = "3273011508950001"
    secret = "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"
    content = (
        f"Terima kasih Pak, nasabah dan Pak satpam rujuk ke RSUD Dr. Soetomo. "
        f"Hubungi Pak Bambang Hermanto dan Dr. Hendra Wijaya, NIK {nik}, token {secret}."
    )
    predictions = [
        {"text": "Pak", "label": "person", "score": 0.84},
        {"text": "nasabah", "label": "person", "score": 0.81},
        {"text": "Pak satpam", "label": "person", "score": 0.79},
        {"text": "Dr. Soetomo", "label": "person", "score": 0.87},
        {"text": "Pak Bambang Hermanto", "label": "person", "score": 0.92},
        {"text": "Dr. Hendra Wijaya", "label": "person", "score": 0.90},
        # Overlapping Layer 1 NIK and Secret with higher neural confidence
        {"text": nik, "label": "address", "score": 0.99},
        {"text": secret, "label": "person", "score": 0.99},
    ]
    for item in predictions:
        phrase = str(item["text"])
        start = content.index(phrase)
        item["start"] = start
        item["end"] = start + len(phrase)

    detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(predictions=predictions),
    )
    with DefaultPrivacyEngine(neural_detector=detector) as engine:
        result = engine.mask_messages([{"role": "user", "content": content}])

    assert result.messages[0]["content"] == (
        "Terima kasih Pak, nasabah dan Pak satpam rujuk ke RSUD Dr. Soetomo. "
        "Hubungi <IV_PERSON_1> dan <IV_PERSON_2>, NIK <IV_NIK_1>, token <REDACTED_SECRET_1>."
    )
    assert result.mapping == {
        "<IV_PERSON_1>": "Pak Bambang Hermanto",
        "<IV_PERSON_2>": "Dr. Hendra Wijaya",
        "<IV_NIK_1>": nik,
    }
    assert result.entity_counts == {"PERSON": 2, "NIK": 1}
    assert result.secrets_redacted == 1

    upstream_reply = "Baik, kami konfirmasi ke <IV_PERSON_1> dan <IV_PERSON_2> (NIK <IV_NIK_1>)."
    assert rehydrate_text(upstream_reply, result.mapping) == (
        f"Baik, kami konfirmasi ke Pak Bambang Hermanto dan Dr. Hendra Wijaya (NIK {nik})."
    )


def test_privacy_engine_fails_closed_when_gliner_detector_raises() -> None:
    detector = GlinerOnnxDetector(
        model_loader=lambda *_args: _FakeGlinerModel(error=RuntimeError("ort crash")),
    )
    with (
        DefaultPrivacyEngine(neural_detector=detector) as engine,
        pytest.raises(PrivacyEngineUnavailableError),
    ):
        engine.mask_messages([{"role": "user", "content": "Halo Pak Bambang Hermanto."}])
