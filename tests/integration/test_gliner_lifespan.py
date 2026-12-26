"""Integration tests for NER_ONNX_ENABLED lifespan wiring and fail-closed startup."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import ironveil.app as app_module
from ironveil.app import create_app
from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, VirtualKey, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import DefaultPrivacyEngine, FakeNeuralNerDetector, GlinerOnnxDetector
from ironveil.upstream import FakeUpstream, UpstreamResponse
from ironveil.vault import InMemoryVault


def _sample_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-lifespan-test",
        "object": "chat.completion",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _make_tenant() -> tuple[Tenant, VirtualKey]:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="Lifespan NER Tenant",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=True,
    )
    return tenant, vkey


def test_lifespan_starts_cleanly_with_layer1_only_when_ner_onnx_disabled() -> None:
    tenant, vkey = _make_tenant()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion("OK <IV_NIK_1>"))
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    app = create_app(
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=False,
            readiness_timeout_seconds=1.0,
        ),
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        audit_logger=audit,
    )

    with TestClient(app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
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
    tenant, vkey = _make_tenant()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion("should not reach"))
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    missing_dir = tmp_path / "missing-gliner-weights"
    app = create_app(
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            ner_onnx_model_path=str(missing_dir),
            readiness_timeout_seconds=1.0,
        ),
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        audit_logger=audit,
    )

    with TestClient(app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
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
    assert upstream.received_payloads == []
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "fail_closed"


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

    tenant, vkey = _make_tenant()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion("should not reach"))
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    detector = GlinerOnnxDetector(model_loader=lambda *_args: _CrashingGlinerModel())
    app = create_app(
        settings=Settings(_env_file=None, readiness_timeout_seconds=1.0),  # type: ignore[call-arg]
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        privacy_engine=DefaultPrivacyEngine(neural_detector=detector),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200

        chat_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Nama saya Budi Santoso."}],
            },
        )
        ready_after = client.get("/ready")

    assert chat_resp.status_code == 503
    assert chat_resp.json()["error"]["code"] == "privacy_engine_unavailable"
    assert upstream.received_payloads == []
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "fail_closed"

    assert ready_after.status_code == 503
    assert ready_after.json() == {
        "status": "not_ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "unavailable"},
    }


def test_lifespan_teardown_closes_owned_privacy_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant, vkey = _make_tenant()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion("Halo <IV_PERSON_1>"))
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    monkeypatch.setattr(
        app_module,
        "GlinerOnnxDetector",
        lambda **_kwargs: FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"}),
    )

    app = create_app(
        settings=Settings(
            _env_file=None,  # type: ignore[call-arg]
            ner_onnx_enabled=True,
            readiness_timeout_seconds=1.0,
        ),
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        audit_logger=audit,
    )

    close_calls = 0
    with TestClient(app) as client:
        engine = app.state.privacy_engine
        assert isinstance(engine, DefaultPrivacyEngine)
        original_close = engine.close

        def _spy_close() -> None:
            nonlocal close_calls
            close_calls += 1
            original_close()

        monkeypatch.setattr(engine, "close", _spy_close)

        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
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
    tenant, _ = _make_tenant()
    injected_engine = DefaultPrivacyEngine(
        neural_detector=FakeNeuralNerDetector(entities={"Budi Santoso": "PERSON"})
    )
    close_calls = 0
    original_close = injected_engine.close

    def _spy_close() -> None:
        nonlocal close_calls
        close_calls += 1
        original_close()

    monkeypatch.setattr(injected_engine, "close", _spy_close)

    async def ok() -> bool:
        return True

    app = create_app(
        settings=Settings(_env_file=None, readiness_timeout_seconds=1.0),  # type: ignore[call-arg]
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=_sample_completion("OK"))
        ),
        ephemeral_vault=InMemoryVault(),
        privacy_engine=injected_engine,
        audit_logger=InMemoryAuditLogger(),
    )

    try:
        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200
        assert close_calls == 0
    finally:
        original_close()
