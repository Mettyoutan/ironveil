"""Integration tests for NER_ONNX_ENABLED lifespan wiring and fail-closed startup."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import ironveil.app as app_module
from ironveil.config import Settings
from ironveil.privacy import DefaultPrivacyEngine, FakeNeuralNerDetector, GlinerOnnxDetector
from ironveil.upstream import FakeUpstream, UpstreamResponse
from tests.integration.harness import (
    SHARED_DETERMINISTIC_DETECTOR,
    build_test_app,
    sample_completion,
)


def test_lifespan_starts_cleanly_with_layer1_only_when_ner_onnx_disabled() -> None:
    harness = build_test_app(
        tenant_name="Lifespan NER Tenant",
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=False,
            readiness_timeout_seconds=1.0,
        ),
        upstream=FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=sample_completion("OK <IV_NIK_1>"))
        ),
        privacy_engine=None,
    )

    with TestClient(harness.app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "NIK 3273011508950001"}],
            },
        )

    assert ready_resp.status_code == 200
    assert ready_resp.json() == {
        "status": "ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "ok"},
    }
    assert chat_resp.status_code == 200
    assert chat_resp.json()["choices"][0]["message"]["content"] == "OK 3273011508950001"


def test_lifespan_fails_closed_when_ner_onnx_enabled_and_model_load_fails(
    tmp_path: Path,
) -> None:
    missing_dir = tmp_path / "missing-gliner-weights"
    harness = build_test_app(
        tenant_name="Lifespan NER Tenant",
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            ner_onnx_backend="gliner",
            ner_onnx_model_path=str(missing_dir),
            readiness_timeout_seconds=1.0,
        ),
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("should not reach"),
            )
        ),
        privacy_engine=None,
    )

    with TestClient(harness.app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Nama saya Budi Santoso."}],
            },
        )

    assert ready_resp.status_code == 503
    assert ready_resp.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "unavailable"},
    }

    assert chat_resp.status_code == 503
    assert chat_resp.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].outcome == "fail_closed"


def test_inference_error_fails_closed_and_marks_ready_unavailable() -> None:
    class _CrashingGlinerModel:
        def predict_entities(
            self,
            text: str,
            labels: Sequence[str],
            *,
            threshold: float = 0.5,
        ) -> list[dict[str, Any]]:
            raise RuntimeError("ort execution provider crash")

    detector = GlinerOnnxDetector(model_loader=lambda *_args: _CrashingGlinerModel())
    harness = build_test_app(
        tenant_name="Lifespan NER Tenant",
        readiness_timeout_seconds=1.0,
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("should not reach"),
            )
        ),
        neural_detector=detector,
    )

    with TestClient(harness.app) as client:
        assert client.get("/ready").status_code == 200

        chat_resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Nama saya Budi Santoso."}],
            },
        )
        ready_after = client.get("/ready")

    assert chat_resp.status_code == 503
    assert chat_resp.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].outcome == "fail_closed"

    assert ready_after.status_code == 503
    assert ready_after.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "unavailable"},
    }


def test_lifespan_teardown_closes_owned_privacy_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        app_module,
        "build_neural_ner_detector",
        lambda **_kwargs: FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}),
    )

    harness = build_test_app(
        tenant_name="Lifespan NER Tenant",
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            readiness_timeout_seconds=1.0,
        ),
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("Halo <IV_PERSON_1>"),
            )
        ),
        privacy_engine=None,
    )

    close_calls = 0
    with TestClient(harness.app) as client:
        engine = harness.app.state.privacy_engine
        assert isinstance(engine, DefaultPrivacyEngine)
        original_close = engine.close

        def _spy_close() -> None:
            nonlocal close_calls
            close_calls += 1
            original_close()

        monkeypatch.setattr(engine, "close", _spy_close)

        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Nama saya Budi Santoso."}],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "Halo Budi Santoso"

    assert close_calls == 1


def test_lifespan_teardown_does_not_close_injected_privacy_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    injected_engine = DefaultPrivacyEngine(
        detector=SHARED_DETERMINISTIC_DETECTOR,
        neural_detector=FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}),
    )
    close_calls = 0
    original_close = injected_engine.close

    def _spy_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_close()

    monkeypatch.setattr(injected_engine, "close", _spy_close)

    harness = build_test_app(
        tenant_name="Lifespan NER Tenant",
        readiness_timeout_seconds=1.0,
        upstream=FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=sample_completion("OK"))
        ),
        privacy_engine=injected_engine,
    )

    try:
        with TestClient(harness.app) as client:
            assert client.get("/ready").status_code == 200
        assert close_calls == 0
    finally:
        original_close()
