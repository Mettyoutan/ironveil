"""Integration tests for Fail-Closed privacy gate and non-Personal Data Audit Records."""

from __future__ import annotations

import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import fields
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.audit import AuditLogger, AuditRecord, InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, VirtualKey, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import DefaultPrivacyEngine, MaskResult, PrivacyEngine
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse
from ironveil.vault import EphemeralVault, InMemoryVault, VaultError

_SHARED_PRIVACY_ENGINE = DefaultPrivacyEngine()

# Synthetic Indonesian Personal Data & Secret fixtures (never real data)
_SYNTHETIC_NIK = "3273011508950001"
_SYNTHETIC_PHONE = "0812-3456-7890"
_SYNTHETIC_SECRET = "sk-proj-syntheticTestSecretKeyValue1234567890"


def _sample_completion(content: str = "Halo dari upstream.") -> dict[str, Any]:
    return {
        "id": "chatcmpl-audit-test",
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
        "id": "chatcmpl-stream-audit",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}"


def _build_app(
    *,
    strict_block_secrets: bool = False,
    privacy_timeout_seconds: float = 5.0,
    upstream: FakeUpstream | None = None,
    vault: EphemeralVault | None = None,
    privacy_engine: PrivacyEngine | None = None,
    audit_logger: AuditLogger | None = None,
) -> tuple[FastAPI, Tenant, VirtualKey, FakeUpstream, InMemoryAuditLogger | AuditLogger]:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="CS Bank Audit Test",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=True,
        strict_block_secrets=strict_block_secrets,
    )
    fake_upstream = upstream or FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    active_vault: EphemeralVault = vault if vault is not None else InMemoryVault()
    active_audit: AuditLogger = audit_logger if audit_logger is not None else InMemoryAuditLogger()

    app = create_app(
        settings=Settings(
            readiness_timeout_seconds=0.1,
            privacy_timeout_seconds=privacy_timeout_seconds,
        ),
        readiness_checks={},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=fake_upstream,
        ephemeral_vault=active_vault,
        privacy_engine=privacy_engine or _SHARED_PRIVACY_ENGINE,
        audit_logger=active_audit,
    )
    return app, tenant, vkey, fake_upstream, active_audit


def _serialize_record(record: AuditRecord) -> str:
    data: dict[str, Any] = {}
    for field_info in fields(record):
        value = getattr(record, field_info.name)
        data[field_info.name] = dict(value) if field_info.name == "entity_counts" else value
    return json.dumps(data, default=str)


def _make_upstream(content: str, *, is_streaming: bool) -> FakeUpstream:
    if is_streaming:
        return FakeUpstream(stream_lines=[_sse_data_line(content), "data: [DONE]"])
    return FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion(content))
    )


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_on_privacy_engine_timeout_emits_audit_and_blocks_egress(
    is_streaming: bool,
) -> None:
    class SlowPrivacyEngine:
        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            time.sleep(0.25)
            return MaskResult(messages=messages)

    audit = InMemoryAuditLogger()
    app, tenant, vkey, upstream, _ = _build_app(
        privacy_timeout_seconds=0.05,
        privacy_engine=SlowPrivacyEngine(),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK saya {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert upstream.received_payloads == []

    assert len(audit.records) == 1
    record = audit.records[0]
    assert str(record.request_id) == response.headers["X-IronVeil-Request-Id"]
    assert record.tenant_id == tenant.id
    assert record.requested_model == "gpt-4o-mini"
    assert record.routed_model == "gpt-4o-mini"
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
    assert _SYNTHETIC_NIK not in _serialize_record(record)


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_on_privacy_engine_crash_emits_audit_and_blocks_egress(
    is_streaming: bool,
) -> None:
    class CrashingPrivacyEngine:
        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            raise RuntimeError("detector crashed unexpectedly")

    audit = InMemoryAuditLogger()
    app, tenant, vkey, upstream, _ = _build_app(
        privacy_engine=CrashingPrivacyEngine(),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK saya {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert upstream.received_payloads == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "fail_closed"
    assert audit.records[0].is_streaming is is_streaming
    assert audit.records[0].tenant_id == tenant.id


@pytest.mark.parametrize("error_to_raise", [VaultError("redis down"), RuntimeError("boom")])
def test_fail_closed_on_vault_write_failure_emits_audit_and_blocks_egress(
    error_to_raise: Exception,
) -> None:
    class FailingPutVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            raise error_to_raise

        async def get(self, request_id: str) -> dict[str, str]:
            return {}

        async def delete(self, request_id: str) -> None:
            return None

    audit = InMemoryAuditLogger()
    app, tenant, vkey, upstream, _ = _build_app(
        vault=FailingPutVault(),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK saya {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert upstream.received_payloads == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "fail_closed"
    assert audit.records[0].tenant_id == tenant.id
    assert audit.records[0].entity_counts == {"NIK": 1}
    assert _SYNTHETIC_NIK not in _serialize_record(audit.records[0])


def test_audit_emits_allowed_outcome_for_clean_non_streaming_request() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, _, _ = _build_app(audit_logger=audit)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [{"role": "user", "content": "Halo, apa kabar?"}],
            },
        )

    assert response.status_code == 200
    assert len(audit.records) == 1
    record = audit.records[0]
    assert str(record.request_id) == response.headers["X-IronVeil-Request-Id"]
    assert record.tenant_id == tenant.id
    assert record.requested_model == "gpt-4o-mini"
    assert record.routed_model == "gpt-4o-mini"
    assert record.is_streaming is False
    assert record.outcome == "allowed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
    assert record.proxy_overhead_ms >= 0
    assert record.total_latency_ms >= 0


def test_audit_emits_masked_outcome_with_zero_raw_personal_data_or_secrets() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, _, _ = _build_app(
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=_sample_completion("Baik, NIK <IV_NIK_1> dan HP <IV_PHONE_1> tercatat."),
            )
        ),
        audit_logger=audit,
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
                        "role": "user",
                        "content": (
                            f"NIK {_SYNTHETIC_NIK}, HP {_SYNTHETIC_PHONE}, key {_SYNTHETIC_SECRET}."
                        ),
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.outcome == "masked"
    assert record.entity_counts == {"NIK": 1, "PHONE": 1}
    assert record.secrets_redacted == 1
    serialized = _serialize_record(record)
    assert _SYNTHETIC_NIK not in serialized
    assert _SYNTHETIC_PHONE not in serialized
    assert _SYNTHETIC_SECRET not in serialized


def test_audit_emits_blocked_secret_outcome_when_strict_block_enabled() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, upstream, _ = _build_app(
        strict_block_secrets=True,
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": f"NIK {_SYNTHETIC_NIK} pakai {_SYNTHETIC_SECRET}"}
                ],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "secret_blocked"
    assert upstream.received_payloads == []
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.outcome == "blocked_secret"
    assert record.entity_counts == {"NIK": 1}
    assert record.secrets_redacted == 1
    serialized = _serialize_record(record)
    assert _SYNTHETIC_NIK not in serialized
    assert _SYNTHETIC_SECRET not in serialized


def test_audit_emits_upstream_error_outcome_for_non_streaming_failure() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, _, _ = _build_app(
        upstream=FakeUpstream(error=UpstreamError("upstream 502")),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 502
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.outcome == "upstream_error"
    assert record.entity_counts == {"NIK": 1}
    assert _SYNTHETIC_NIK not in _serialize_record(record)


def test_audit_emits_masked_and_upstream_error_outcomes_for_streaming_requests() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, _, _ = _build_app(
        upstream=FakeUpstream(
            stream_lines=[
                _sse_data_line("Halo <IV_NIK_1>"),
                "data: [DONE]",
            ]
        ),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 200
    assert _SYNTHETIC_NIK in response.text
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.is_streaming is True
    assert record.outcome == "masked"
    assert record.entity_counts == {"NIK": 1}
    assert _SYNTHETIC_NIK not in _serialize_record(record)

    # Also verify mid-stream upstream error records upstream_error once
    error_audit = InMemoryAuditLogger()

    async def _broken_stream(_payload: dict[str, Any]) -> AsyncIterator[str]:
        yield _sse_data_line("Halo ")
        raise UpstreamError("mid-stream disconnect")

    error_app, error_tenant, error_vkey, _, _ = _build_app(
        upstream=FakeUpstream(stream_factory=_broken_stream),
        audit_logger=error_audit,
    )

    with (
        TestClient(error_app, raise_server_exceptions=False) as client,
        contextlib.suppress(Exception),
    ):
        client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {error_vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

    assert len(error_audit.records) == 1
    assert error_audit.records[0].tenant_id == error_tenant.id
    assert error_audit.records[0].is_streaming is True
    assert error_audit.records[0].outcome == "upstream_error"


@pytest.mark.parametrize("is_streaming", [False, True])
def test_transient_audit_failure_does_not_fail_protected_response(
    is_streaming: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingAuditLogger:
        async def record(self, event: AuditRecord) -> None:
            raise RuntimeError("transient postgres write failure")

    upstream = _make_upstream("Tercatat <IV_NIK_1>", is_streaming=is_streaming)
    app, tenant, vkey, _, _ = _build_app(
        upstream=upstream,
        audit_logger=FailingAuditLogger(),
    )

    with (
        caplog.at_level(logging.ERROR, logger="ironveil.audit"),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 200
    assert _SYNTHETIC_NIK in response.text
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    log_message = caplog.records[0].getMessage()
    assert log_message
    assert "audit_record_persist_failed" in log_message
    assert str(tenant.id) in log_message
    assert "outcome=masked" in log_message
    assert _SYNTHETIC_NIK not in log_message


@pytest.mark.parametrize("is_streaming", [False, True])
def test_fail_closed_on_vault_read_failure_emits_fail_closed_audit(
    is_streaming: bool,
) -> None:
    class FailingGetVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            return None

        async def get(self, request_id: str) -> dict[str, str]:
            raise RuntimeError("redis read failure")

        async def delete(self, request_id: str) -> None:
            return None

    audit = InMemoryAuditLogger()
    upstream = _make_upstream("Halo <IV_NIK_1>", is_streaming=is_streaming)
    app, tenant, vkey, _, _ = _build_app(
        upstream=upstream,
        vault=FailingGetVault(),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert len(audit.records) == 1
    assert audit.records[0].tenant_id == tenant.id
    assert audit.records[0].is_streaming is is_streaming
    assert audit.records[0].outcome == "fail_closed"
    if is_streaming:
        assert upstream.stream_closed_count == 1


def test_audit_emits_allowed_outcome_for_clean_streaming_request() -> None:
    audit = InMemoryAuditLogger()
    app, tenant, vkey, _, _ = _build_app(
        upstream=FakeUpstream(
            stream_lines=[
                _sse_data_line("Halo pelanggan!"),
                "data: [DONE]",
            ]
        ),
        audit_logger=audit,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Halo, apa kabar?"}],
            },
        )

    assert response.status_code == 200
    assert len(audit.records) == 1
    record = audit.records[0]
    assert record.tenant_id == tenant.id
    assert record.is_streaming is True
    assert record.outcome == "allowed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
