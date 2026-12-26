"""HTTP integration tests for Layer 2 Neural NER proxy masking, rehydration, and /ready."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from ironveil.privacy import FakeNeuralNerDetector
from ironveil.upstream import FakeUpstream, UpstreamResponse
from tests.integration.harness import (
    SYNTHETIC_ADDRESS,
    SYNTHETIC_NIK,
    SYNTHETIC_PERSON,
    build_test_app,
    sample_completion,
    serialize_audit_record,
    sse_data_line,
)


def test_ready_includes_privacy_engine_check_and_returns_503_when_not_ready() -> None:
    ready_harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=FakeNeuralNerDetector(ready=True),
    )
    with TestClient(ready_harness.app) as client:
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

    unready_harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=FakeNeuralNerDetector(ready=False),
    )
    with TestClient(unready_harness.app) as client:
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
            SYNTHETIC_PERSON: "PERSON",
            SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=sample_completion(
                "Halo <IV_PERSON_1>, alamat <iv_address_1> untuk NIK <iv_nik_1> sudah dicatat."
            ),
        )
    )
    harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=ner,
        upstream=upstream,
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": f"Bantu nasabah {SYNTHETIC_PERSON}.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Nama {SYNTHETIC_PERSON}, alamat {SYNTHETIC_ADDRESS}, "
                            f"NIK {SYNTHETIC_NIK}."
                        ),
                    },
                ],
            },
        )

    assert response.status_code == 200
    assert response.headers["X-IronVeil-Entities-Masked"] == "4"
    assert response.headers["X-IronVeil-Secrets-Redacted"] == "0"

    # Zero raw Personal Data sent to Upstream Provider
    assert len(upstream.received_payloads) == 1
    egress = json.dumps(upstream.received_payloads[0])
    assert SYNTHETIC_PERSON not in egress
    assert SYNTHETIC_ADDRESS not in egress
    assert SYNTHETIC_NIK not in egress
    assert "<IV_PERSON_1>" in egress
    assert "<IV_ADDRESS_1>" in egress
    assert "<IV_NIK_1>" in egress

    # Transparent case-insensitive Rehydration in response
    reply = response.json()["choices"][0]["message"]["content"]
    assert reply == (
        f"Halo {SYNTHETIC_PERSON}, alamat {SYNTHETIC_ADDRESS} "
        f"untuk NIK {SYNTHETIC_NIK} sudah dicatat."
    )

    # Ephemeral Vault entry deleted post-response
    assert harness.vault.active_keys == []

    # Audit Record captures PERSON/ADDRESS/NIK counts with zero raw Personal Data
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.outcome == "masked"
    assert record.is_streaming is False
    assert record.entity_counts == {"PERSON": 2, "ADDRESS": 1, "NIK": 1}
    serialized = serialize_audit_record(record)
    assert SYNTHETIC_PERSON not in serialized
    assert SYNTHETIC_ADDRESS not in serialized
    assert SYNTHETIC_NIK not in serialized


def test_streaming_proxy_rehydrates_split_chunk_and_case_altered_neural_placeholders() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            SYNTHETIC_PERSON: "PERSON",
            SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    upstream = FakeUpstream(
        stream_lines=[
            sse_data_line("Halo <IV_PER"),
            sse_data_line("SON_1>, kirim ke <iv_add"),
            sse_data_line("ress_1> sekarang."),
            "data: [DONE]",
        ]
    )
    harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=ner,
        upstream=upstream,
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Saya {SYNTHETIC_PERSON} tinggal di {SYNTHETIC_ADDRESS}.",
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert response.headers["X-IronVeil-Entities-Masked"] == "2"

    # Zero raw Personal Data sent to Upstream Provider
    egress = json.dumps(upstream.received_payloads[0])
    assert SYNTHETIC_PERSON not in egress
    assert SYNTHETIC_ADDRESS not in egress

    # Reassemble streamed SSE delta content
    deltas: list[str] = []
    for line in response.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        payload = json.loads(line[len("data: ") :])
        content = payload["choices"][0]["delta"].get("content", "")
        deltas.append(content)
    assert "".join(deltas) == f"Halo {SYNTHETIC_PERSON}, kirim ke {SYNTHETIC_ADDRESS} sekarang."

    # Ephemeral Vault entry deleted post-stream
    assert harness.vault.active_keys == []

    # Audit Record captures PERSON/ADDRESS counts with zero raw Personal Data
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.is_streaming is True
    assert record.outcome == "masked"
    assert record.entity_counts == {"PERSON": 1, "ADDRESS": 1}
    serialized = serialize_audit_record(record)
    assert SYNTHETIC_PERSON not in serialized
    assert SYNTHETIC_ADDRESS not in serialized


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_503_when_neural_ner_raises_error(is_streaming: bool) -> None:
    harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=FakeNeuralNerDetector(error=RuntimeError("onnx inference error")),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"Nama saya {SYNTHETIC_PERSON}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert SYNTHETIC_PERSON not in serialize_audit_record(record)


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_503_when_neural_ner_exceeds_timeout(is_streaming: bool) -> None:
    harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=FakeNeuralNerDetector(delay_seconds=0.25),
        privacy_timeout_seconds=0.05,
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"Alamat {SYNTHETIC_ADDRESS}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert SYNTHETIC_ADDRESS not in serialize_audit_record(record)


def test_fail_closed_503_when_neural_ner_is_not_ready() -> None:
    harness = build_test_app(
        tenant_name="CS Bank M2 Test",
        neural_detector=FakeNeuralNerDetector(ready=False),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"Nama saya {SYNTHETIC_PERSON}."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].tenant_id == harness.tenant.id
    assert harness.audit.records[0].outcome == "fail_closed"
    assert SYNTHETIC_PERSON not in serialize_audit_record(harness.audit.records[0])
