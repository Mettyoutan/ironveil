"""Integration tests for Fail-Closed privacy gate and non-Personal Data Audit Records."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ironveil.audit import AuditRecord
from ironveil.privacy import MaskResult
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse
from ironveil.vault import VaultError
from tests.integration.harness import (
    SYNTHETIC_NIK,
    SYNTHETIC_PHONE,
    SYNTHETIC_SECRET,
    build_test_app,
    make_upstream,
    sample_completion,
    serialize_audit_record,
    sse_data_line,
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

    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        privacy_timeout_seconds=0.05,
        privacy_engine=SlowPrivacyEngine(),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK saya {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []

    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert str(record.request_id) == response.headers["X-IronVeil-Request-Id"]
    assert record.tenant_id == harness.tenant.id
    assert record.requested_model == "gpt-4o-mini"
    assert record.routed_model == "gpt-4o-mini"
    assert record.is_streaming is is_streaming
    assert record.outcome == "fail_closed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
    assert SYNTHETIC_NIK not in serialize_audit_record(record)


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

    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        privacy_engine=CrashingPrivacyEngine(),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK saya {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].outcome == "fail_closed"
    assert harness.audit.records[0].is_streaming is is_streaming
    assert harness.audit.records[0].tenant_id == harness.tenant.id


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

    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        vault=FailingPutVault(),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK saya {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].outcome == "fail_closed"
    assert harness.audit.records[0].tenant_id == harness.tenant.id
    assert harness.audit.records[0].entity_counts == {"NIK": 1}
    assert SYNTHETIC_NIK not in serialize_audit_record(harness.audit.records[0])


def test_audit_emits_allowed_outcome_for_clean_non_streaming_request() -> None:
    harness = build_test_app(tenant_name="CS Bank Audit Test")

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": False,
                "messages": [{"role": "user", "content": "Halo, apa kabar?"}],
            },
        )

    assert response.status_code == 200
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert str(record.request_id) == response.headers["X-IronVeil-Request-Id"]
    assert record.tenant_id == harness.tenant.id
    assert record.requested_model == "gpt-4o-mini"
    assert record.routed_model == "gpt-4o-mini"
    assert record.is_streaming is False
    assert record.outcome == "allowed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
    assert record.proxy_overhead_ms >= 0
    assert record.total_latency_ms >= 0


def test_audit_emits_masked_outcome_with_zero_raw_personal_data_or_secrets() -> None:
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=sample_completion("Baik, NIK <IV_NIK_1> dan HP <IV_PHONE_1> tercatat."),
            )
        ),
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
                        "role": "user",
                        "content": (
                            f"NIK {SYNTHETIC_NIK}, HP {SYNTHETIC_PHONE}, key {SYNTHETIC_SECRET}."
                        ),
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.outcome == "masked"
    assert record.entity_counts == {"NIK": 1, "PHONE": 1}
    assert record.secrets_redacted == 1
    serialized = serialize_audit_record(record)
    assert SYNTHETIC_NIK not in serialized
    assert SYNTHETIC_PHONE not in serialized
    assert SYNTHETIC_SECRET not in serialized


def test_audit_emits_blocked_secret_outcome_when_strict_block_enabled() -> None:
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        strict_block_secrets=True,
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "user", "content": f"NIK {SYNTHETIC_NIK} pakai {SYNTHETIC_SECRET}"}
                ],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "secret_blocked"
    assert harness.upstream.received_payloads == []
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.outcome == "blocked_secret"
    assert record.entity_counts == {"NIK": 1}
    assert record.secrets_redacted == 1
    serialized = serialize_audit_record(record)
    assert SYNTHETIC_NIK not in serialized
    assert SYNTHETIC_SECRET not in serialized


def test_audit_emits_upstream_error_outcome_for_non_streaming_failure() -> None:
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=FakeUpstream(error=UpstreamError("upstream 502")),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 502
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.outcome == "upstream_error"
    assert record.entity_counts == {"NIK": 1}
    assert SYNTHETIC_NIK not in serialize_audit_record(record)


def test_audit_emits_masked_and_upstream_error_outcomes_for_streaming_requests() -> None:
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=make_upstream("Halo <IV_NIK_1>", is_streaming=True),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 200
    assert SYNTHETIC_NIK in response.text
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.is_streaming is True
    assert record.outcome == "masked"
    assert record.entity_counts == {"NIK": 1}
    assert SYNTHETIC_NIK not in serialize_audit_record(record)

    # Also verify mid-stream upstream error records upstream_error once
    async def _broken_stream(_payload: dict[str, Any]) -> AsyncIterator[str]:
        yield sse_data_line("Halo ")
        raise UpstreamError("mid-stream disconnect")

    error_harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=FakeUpstream(stream_factory=_broken_stream),
    )

    with (
        TestClient(error_harness.app, raise_server_exceptions=False) as client,
        contextlib.suppress(Exception),
    ):
        client.post(
            "/v1/chat/completions",
            headers=error_harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert len(error_harness.audit.records) == 1
    assert error_harness.audit.records[0].tenant_id == error_harness.tenant.id
    assert error_harness.audit.records[0].is_streaming is True
    assert error_harness.audit.records[0].outcome == "upstream_error"


@pytest.mark.parametrize("is_streaming", [False, True])
def test_transient_audit_failure_does_not_fail_protected_response(
    is_streaming: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingAuditLogger:
        async def record(self, event: AuditRecord) -> None:
            raise RuntimeError("transient postgres write failure")

    upstream = make_upstream("Tercatat <IV_NIK_1>", is_streaming=is_streaming)
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=upstream,
        audit_logger=FailingAuditLogger(),
    )

    with (
        caplog.at_level(logging.ERROR, logger="ironveil.audit"),
        TestClient(harness.app) as client,
    ):
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 200
    assert SYNTHETIC_NIK in response.text
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    log_message = caplog.records[0].getMessage()
    assert log_message
    assert "audit_record_persist_failed" in log_message
    assert str(harness.tenant.id) in log_message
    assert "outcome=masked" in log_message
    assert SYNTHETIC_NIK not in log_message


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

    upstream = make_upstream("Halo <IV_NIK_1>", is_streaming=is_streaming)
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=upstream,
        vault=FailingGetVault(),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].tenant_id == harness.tenant.id
    assert harness.audit.records[0].is_streaming is is_streaming
    assert harness.audit.records[0].outcome == "fail_closed"
    if is_streaming:
        assert upstream.stream_closed_count == 1


def test_audit_emits_allowed_outcome_for_clean_streaming_request() -> None:
    harness = build_test_app(
        tenant_name="CS Bank Audit Test",
        upstream=make_upstream("Halo pelanggan!", is_streaming=True),
    )

    with TestClient(harness.app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Halo, apa kabar?"}],
            },
        )

    assert response.status_code == 200
    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.tenant_id == harness.tenant.id
    assert record.is_streaming is True
    assert record.outcome == "allowed"
    assert record.entity_counts == {}
    assert record.secrets_redacted == 0
