"""HTTP integration tests for Layer 2 Neural NER proxy masking, rehydration, and /ready."""

from __future__ import annotations

import json
import uuid
from dataclasses import fields
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.audit import AuditRecord, InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, VirtualKey, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import (
    DefaultPrivacyEngine,
    DeterministicIndonesianDetector,
    FakeNeuralNerDetector,
    NeuralNerDetector,
)
from ironveil.upstream import FakeUpstream, UpstreamResponse
from ironveil.vault import InMemoryVault

_SHARED_DETECTOR = DeterministicIndonesianDetector()

# 100% synthetic Indonesian fixtures (never real Personal Data)
_SYNTHETIC_PERSON = "Budi Santoso"
_SYNTHETIC_ADDRESS = "Jl. Sudirman No. 45, Jakarta Selatan"
_SYNTHETIC_NIK = "3273011508950001"


def _sample_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-ner-test",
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


def _sse_data_line(content: str) -> str:
    chunk = {
        "id": "chatcmpl-ner-stream",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}"


def _serialize_record(record: AuditRecord) -> str:
    data: dict[str, Any] = {}
    for field_info in fields(record):
        value = getattr(record, field_info.name)
        data[field_info.name] = dict(value) if field_info.name == "entity_counts" else value
    return json.dumps(data, default=str)


def _build_app(
    *,
    neural_detector: NeuralNerDetector,
    upstream: FakeUpstream | None = None,
    privacy_timeout_seconds: float = 5.0,
) -> tuple[FastAPI, Tenant, VirtualKey, FakeUpstream, InMemoryVault, InMemoryAuditLogger]:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="CS Bank M2 Test",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=True,
    )
    fake_upstream = upstream or FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion("Halo."))
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    app = create_app(
        settings=Settings(
            readiness_timeout_seconds=0.1,
            privacy_timeout_seconds=privacy_timeout_seconds,
        ),
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=fake_upstream,
        ephemeral_vault=vault,
        privacy_engine=DefaultPrivacyEngine(
            detector=_SHARED_DETECTOR,
            neural_detector=neural_detector,
        ),
        audit_logger=audit,
    )
    return app, tenant, vkey, fake_upstream, vault, audit


def test_ready_includes_privacy_engine_check_and_returns_503_when_not_ready() -> None:
    app_ready, *_ = _build_app(neural_detector=FakeNeuralNerDetector(ready=True))
    with TestClient(app_ready) as client:
        resp_ok = client.get("/ready")

    assert resp_ok.status_code == 200
    assert resp_ok.json() == {
        "status": "ready",
        "checks": {
            "postgres": "ok",
            "redis": "ok",
            "privacy_engine": "ok",
        },
    }

    app_unready, *_ = _build_app(neural_detector=FakeNeuralNerDetector(ready=False))
    with TestClient(app_unready) as client:
        resp_unready = client.get("/ready")

    assert resp_unready.status_code == 503
    assert resp_unready.json() == {
        "status": "not_ready",
        "checks": {
            "postgres": "ok",
            "redis": "ok",
            "privacy_engine": "unavailable",
        },
    }


def test_non_streaming_proxy_masks_rehydrates_person_and_address_and_cleans_vault() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            _SYNTHETIC_PERSON: "PERSON",
            _SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=_sample_completion(
                "Halo <IV_PERSON_1>, alamat <iv_address_1> untuk NIK <iv_nik_1> sudah dicatat."
            ),
        )
    )
    app, tenant, vkey, fake_upstream, vault, audit = _build_app(
        neural_detector=ner,
        upstream=upstream,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": f"Bantu nasabah {_SYNTHETIC_PERSON}.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Nama {_SYNTHETIC_PERSON}, alamat {_SYNTHETIC_ADDRESS}, "
                            f"NIK {_SYNTHETIC_NIK}."
                        ),
                    },
                ],
            },
        )

    assert response.status_code == 200
    assert response.headers["X-IronVeil-Entities-Masked"] == "4"
    assert response.headers["X-IronVeil-Secrets-Redacted"] == "0"

    # Zero raw Personal Data sent to Upstream Provider
    assert len(fake_upstream.received_payloads) == 1
    egress = json.dumps(fake_upstream.received_payloads[0])
    assert _SYNTHETIC_PERSON not in egress
    assert _SYNTHETIC_ADDRESS not in egress
    assert _SYNTHETIC_NIK not in egress
    assert "<IV_PERSON_1>" in egress
    assert "<IV_ADDRESS_1>" in egress
    assert "<IV_NIK_1>" in egress

    # Transparent case-insensitive Rehydration in response
    reply = response.json()["choices"][0]["message"]["content"]
    assert reply == (
        f"Halo {_SYNTHETIC_PERSON}, alamat {_SYNTHETIC_ADDRESS} "
        f"untuk NIK {_SYNTHETIC_NIK} sudah dicatat."
    )

    # Ephemeral Vault entry deleted post-response
    assert vault.active_keys == []

    # Audit Record captures PERSON/ADDRESS/NIK counts with zero raw Personal Data
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.outcome == "masked"
    assert record.is_streaming is False
    assert record.entity_counts == {"PERSON": 2, "ADDRESS": 1, "NIK": 1}
    serialized = _serialize_record(record)
    assert _SYNTHETIC_PERSON not in serialized
    assert _SYNTHETIC_ADDRESS not in serialized
    assert _SYNTHETIC_NIK not in serialized


def test_streaming_proxy_rehydrates_split_chunk_and_case_altered_neural_placeholders() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            _SYNTHETIC_PERSON: "PERSON",
            _SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Halo <IV_PER"),
            _sse_data_line("SON_1>, kirim ke <iv_add"),
            _sse_data_line("ress_1> sekarang."),
            "data: [DONE]",
        ]
    )
    app, tenant, vkey, fake_upstream, vault, audit = _build_app(
        neural_detector=ner,
        upstream=upstream,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Saya {_SYNTHETIC_PERSON} tinggal di {_SYNTHETIC_ADDRESS}.",
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert response.headers["X-IronVeil-Entities-Masked"] == "2"

    # Zero raw Personal Data sent to Upstream Provider
    egress = json.dumps(fake_upstream.received_payloads[0])
    assert _SYNTHETIC_PERSON not in egress
    assert _SYNTHETIC_ADDRESS not in egress

    # Reassemble streamed SSE delta content
    deltas: list[str] = []
    for line in response.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        payload = json.loads(line[len("data: ") :])
        content = payload["choices"][0]["delta"].get("content", "")
        deltas.append(content)
    assert "".join(deltas) == f"Halo {_SYNTHETIC_PERSON}, kirim ke {_SYNTHETIC_ADDRESS} sekarang."

    # Ephemeral Vault entry deleted post-stream
    assert vault.active_keys == []

    # Audit Record captures PERSON/ADDRESS counts with zero raw Personal Data
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.is_streaming is True
    assert record.outcome == "masked"
    assert record.entity_counts == {"PERSON": 1, "ADDRESS": 1}
    serialized = _serialize_record(record)
    assert _SYNTHETIC_PERSON not in serialized
    assert _SYNTHETIC_ADDRESS not in serialized


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_503_when_neural_ner_raises_error(is_streaming: bool) -> None:
    app, tenant, vkey, fake_upstream, vault, audit = _build_app(
        neural_detector=FakeNeuralNerDetector(error=RuntimeError("onnx inference error")),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"Nama saya {_SYNTHETIC_PERSON}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert _SYNTHETIC_PERSON not in _serialize_record(record)


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_503_when_neural_ner_exceeds_timeout(is_streaming: bool) -> None:
    app, tenant, vkey, fake_upstream, vault, audit = _build_app(
        neural_detector=FakeNeuralNerDetector(delay_seconds=0.25),
        privacy_timeout_seconds=0.05,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"Alamat {_SYNTHETIC_ADDRESS}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert _SYNTHETIC_ADDRESS not in _serialize_record(record)


def test_fail_closed_503_when_neural_ner_is_not_ready() -> None:
    app, tenant, vkey, fake_upstream, vault, audit = _build_app(
        neural_detector=FakeNeuralNerDetector(ready=False),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"Nama saya {_SYNTHETIC_PERSON}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].tenant_id == tenant.id
    assert audit.records[0].outcome == "fail_closed"
    assert _SYNTHETIC_PERSON not in _serialize_record(audit.records[0])
