"""Integration tests for token-classification Layer 2 NER through HTTP proxy and /ready seams."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ironveil.app as app_module
from ironveil.config import Settings
from ironveil.privacy import (
    DefaultPrivacyEngine,
    NerOnnxBackend,
    TokenClassificationNerOnnxDetector,
)
from ironveil.privacy.ner_token_onnx import TokenPredictionBatch
from ironveil.upstream import FakeUpstream, UpstreamResponse
from tests.integration.harness import (
    SHARED_DETERMINISTIC_DETECTOR,
    build_test_app,
    sample_completion,
)


def _logits_for(label_idx: int) -> tuple[float, ...]:
    row = [-2.0] * 5
    row[label_idx] = 8.0
    return tuple(row)


def test_lifespan_wires_token_classification_backend_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = "Nasabah Dewi Lestari tinggal di Jl. Diponegoro No. 12, Surabaya."
    dewi_start = prompt.index("Dewi Lestari")
    addr_start = prompt.index("Jl. Diponegoro No. 12, Surabaya")

    class _StubRunner:
        def predict_token_logits(self, text: str) -> TokenPredictionBatch:
            return TokenPredictionBatch(
                offsets=(
                    (0, 0),
                    (dewi_start, dewi_start + len("Dewi Lestari")),
                    (addr_start, addr_start + len("Jl. Diponegoro No. 12, Surabaya")),
                    (0, 0),
                ),
                logits=(
                    _logits_for(0),
                    _logits_for(1),  # B-PERSON
                    _logits_for(3),  # B-ADDRESS
                    _logits_for(0),
                ),
                id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
            )

    init_calls: list[tuple[NerOnnxBackend, str | None, str | None, float]] = []

    def _fake_factory(
        *,
        backend: NerOnnxBackend = "gliner",
        model_id: str | None = None,
        model_path: str | None = None,
        threshold: float = 0.5,
    ) -> TokenClassificationNerOnnxDetector:
        init_calls.append((backend, model_id, model_path, threshold))
        return TokenClassificationNerOnnxDetector(
            model_id=model_id or "Metiutan/ironveil-mdeberta-v3-ner-v2",
            model_path=model_path,
            threshold=threshold,
            model_loader=lambda *_args: _StubRunner(),
        )

    monkeypatch.setattr(app_module, "build_neural_ner_detector", _fake_factory)

    harness = build_test_app(
        tenant_name="Token NER Tenant",
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            ner_onnx_backend="token_classification",
            ner_onnx_model_id="Metiutan/ironveil-mdeberta-v3-ner-v2",
            ner_onnx_threshold=0.55,
            readiness_timeout_seconds=1.0,
        ),
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("Konfirmasi <IV_PERSON_1> di <IV_ADDRESS_1>."),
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
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    assert init_calls == [
        ("token_classification", "Metiutan/ironveil-mdeberta-v3-ner-v2", None, 0.55)
    ]
    assert ready_resp.status_code == 200
    assert ready_resp.json()["checks"]["privacy_engine"] == "ok"

    assert chat_resp.status_code == 200
    assert chat_resp.headers["X-IronVeil-Entities-Masked"] == "2"
    sent_content = harness.upstream.received_payloads[0]["messages"][0]["content"]
    assert "Dewi Lestari" not in sent_content
    assert "Jl. Diponegoro No. 12, Surabaya" not in sent_content
    assert "<IV_PERSON_1>" in sent_content
    assert "<IV_ADDRESS_1>" in sent_content
    assert (
        chat_resp.json()["choices"][0]["message"]["content"]
        == "Konfirmasi Dewi Lestari di Jl. Diponegoro No. 12, Surabaya."
    )


def test_lifespan_token_classification_fails_closed_when_model_missing(tmp_path: Path) -> None:
    missing_dir = tmp_path / "missing-token-ner-weights"
    harness = build_test_app(
        tenant_name="Token NER Tenant",
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            ner_onnx_backend="token_classification",
            ner_onnx_model_path=str(missing_dir),
            readiness_timeout_seconds=1.0,
        ),
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("must not reach"),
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
                "messages": [{"role": "user", "content": "Nama saya Dewi Lestari."}],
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


def test_token_classification_runtime_error_fails_closed_and_latches_not_ready() -> None:
    class _CrashingRunner:
        def predict_token_logits(self, text: str) -> TokenPredictionBatch:
            raise RuntimeError("ort cpu crash")

    detector = TokenClassificationNerOnnxDetector(model_loader=lambda *_args: _CrashingRunner())
    harness = build_test_app(
        tenant_name="Token NER Tenant",
        readiness_timeout_seconds=1.0,
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("must not reach"),
            )
        ),
        privacy_engine=DefaultPrivacyEngine(
            detector=SHARED_DETERMINISTIC_DETECTOR,
            neural_detector=detector,
        ),
    )

    with TestClient(harness.app) as client:
        before_ready = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Nama saya Dewi Lestari."}],
            },
        )
        after_ready = client.get("/ready")

    assert before_ready.status_code == 200
    assert chat_resp.status_code == 503
    assert chat_resp.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert after_ready.status_code == 503
    assert after_ready.json()["checks"]["privacy_engine"] == "unavailable"
