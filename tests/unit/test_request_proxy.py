"""Direct seam tests for the deep RequestProxy module (no ASGI required)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest

from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import Tenant
from ironveil.privacy import MaskResult, SecretBlockedError
from ironveil.proxy import (
    ProxyErrorOutcome,
    ProxyJsonOutcome,
    ProxyStreamOutcome,
    RequestProxy,
)
from ironveil.ratelimit import InMemoryTokenBudgetStore, TokenBudgetError
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse
from ironveil.vault import InMemoryVault, VaultError

_SYNTHETIC_NIK = "3273011508950001"
_SYNTHETIC_SECRET = "sk-proj-syntheticTestSecretKeyValue1234567890"


class _StubPrivacyEngine:
    """Fast deterministic PrivacyEngine stub for RequestProxy seam tests."""

    def is_ready(self) -> bool:
        return True

    def mask_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        strict_block_secrets: bool = False,
    ) -> MaskResult:
        masked_messages: list[dict[str, Any]] = []
        mapping: dict[str, str] = {}
        entity_counts: dict[str, int] = {}
        secrets_redacted = 0

        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, str):
                masked_messages.append(dict(msg))
                continue

            if _SYNTHETIC_SECRET in content:
                if strict_block_secrets:
                    raise SecretBlockedError(
                        entity_counts={"NIK": 1} if _SYNTHETIC_NIK in content else {},
                        secrets_detected=1,
                    )
                content = content.replace(_SYNTHETIC_SECRET, "<REDACTED_SECRET_1>")
                secrets_redacted += 1

            if _SYNTHETIC_NIK in content:
                content = content.replace(_SYNTHETIC_NIK, "<IV_NIK_1>")
                mapping["<IV_NIK_1>"] = _SYNTHETIC_NIK
                entity_counts["NIK"] = entity_counts.get("NIK", 0) + 1

            masked_messages.append({**msg, "content": content})

        return MaskResult(
            messages=masked_messages,
            mapping=mapping,
            entity_counts=entity_counts,
            total_entities_masked=sum(entity_counts.values()),
            secrets_redacted=secrets_redacted,
        )


def _make_tenant(
    *,
    strict_block_secrets: bool = False,
    monthly_token_budget: int | None = None,
) -> Tenant:
    return Tenant(
        id=uuid.uuid4(),
        name="Proxy Seam Tenant",
        api_key_hash="0" * 64,
        api_key_prefix="iv_live_test",
        is_active=True,
        strict_block_secrets=strict_block_secrets,
        monthly_token_budget=monthly_token_budget,
    )


def _sample_completion(content: str = "Halo dari upstream.") -> dict[str, Any]:
    return {
        "id": "chatcmpl-proxy-test",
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
        "id": "chatcmpl-proxy-stream",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}"


async def test_proxy_validates_payload_shape_and_parameters() -> None:
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )
    tenant = _make_tenant()

    bad_payloads: list[tuple[Any, str]] = [
        (["not-an-object"], "JSON object"),
        ({"model": "gpt-4o-mini", "stream": "yes", "messages": []}, "boolean"),
        ({"model": "gpt-4o-mini", "messages": "not-a-list"}, "JSON array"),
    ]
    for bad_payload, expected_fragment in bad_payloads:
        outcome = await proxy.execute(tenant=tenant, payload=bad_payload)
        assert isinstance(outcome, ProxyErrorOutcome)
        assert outcome.status_code == 400
        assert outcome.code == "invalid_request_error"
        assert expected_fragment in outcome.message

    assert upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


async def test_proxy_non_streaming_masks_uses_default_vault_ttl_rehydrates_and_audits() -> None:
    received_ttl_args: list[int | None] = []

    class SpyTtlVault(InMemoryVault):
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            received_ttl_args.append(ttl_seconds)
            await super().put(request_id, mapping, ttl_seconds=ttl_seconds)

    vault = SpyTtlVault()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=_sample_completion("Baik, NIK <IV_NIK_1> sudah terverifikasi."),
        )
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )
    tenant = _make_tenant()
    request_id = str(uuid.uuid4())

    outcome = await proxy.execute(
        tenant=tenant,
        request_id=request_id,
        payload={
            "model": "gpt-4o-mini",
            "stream": False,
            "messages": [{"role": "user", "content": f"NIK saya {_SYNTHETIC_NIK}."}],
        },
    )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 200
    assert outcome.entities_masked == 1
    assert outcome.secrets_redacted == 0
    assert outcome.overhead_ms >= 0
    assert _SYNTHETIC_NIK in outcome.payload["choices"][0]["message"]["content"]
    assert "<IV_NIK_1>" not in outcome.payload["choices"][0]["message"]["content"]

    assert len(upstream.received_payloads) == 1
    assert _SYNTHETIC_NIK not in upstream.received_payloads[0]["messages"][0]["content"]
    assert "<IV_NIK_1>" in upstream.received_payloads[0]["messages"][0]["content"]

    assert received_ttl_args == [None]
    assert vault.active_keys == []

    assert len(audit.records) == 1
    record = audit.records[0]
    assert str(record.request_id) == request_id
    assert record.tenant_id == tenant.id
    assert record.outcome == "masked"
    assert record.is_streaming is False
    assert record.entity_counts == {"NIK": 1}
    assert record.proxy_overhead_ms == outcome.overhead_ms


async def test_proxy_fails_closed_on_privacy_timeout_and_crash() -> None:
    class SlowPrivacyEngine:
        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            time.sleep(0.2)
            return MaskResult(messages=messages)

    class CrashingPrivacyEngine:
        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            raise RuntimeError("detector crashed")

    tenant = _make_tenant()
    for engine in (SlowPrivacyEngine(), CrashingPrivacyEngine()):
        upstream = FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=_sample_completion())
        )
        audit = InMemoryAuditLogger()
        proxy = RequestProxy(
            privacy_engine=engine,
            ephemeral_vault=InMemoryVault(),
            upstream_client=upstream,
            audit_logger=audit,
            privacy_timeout_seconds=0.05,
        )

        outcome = await proxy.execute(
            tenant=tenant,
            payload={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
            },
        )

        assert isinstance(outcome, ProxyErrorOutcome)
        assert outcome.status_code == 503
        assert outcome.code == "privacy_engine_unavailable"
        assert upstream.received_payloads == []
        assert len(audit.records) == 1
        assert audit.records[0].outcome == "fail_closed"


async def test_proxy_blocks_secret_when_strict_block_enabled() -> None:
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(strict_block_secrets=True),
        payload={
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "user", "content": f"NIK {_SYNTHETIC_NIK} token {_SYNTHETIC_SECRET}"}
            ],
        },
    )

    assert isinstance(outcome, ProxyErrorOutcome)
    assert outcome.status_code == 400
    assert outcome.code == "secret_blocked"
    assert upstream.received_payloads == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "blocked_secret"
    assert audit.records[0].entity_counts == {"NIK": 1}
    assert audit.records[0].secrets_redacted == 1


@pytest.mark.parametrize("error_to_raise", [VaultError("redis down"), RuntimeError("unexpected")])
@pytest.mark.parametrize("fail_on", ["put", "get"])
@pytest.mark.parametrize("is_streaming", [False, True])
async def test_proxy_fails_closed_uniformly_on_vault_errors(
    error_to_raise: Exception,
    fail_on: str,
    is_streaming: bool,
) -> None:
    deleted_ids: list[str] = []

    class FailingVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            if fail_on == "put":
                raise error_to_raise

        async def get(self, request_id: str) -> dict[str, str]:
            if fail_on == "get":
                raise error_to_raise
            return {"<IV_NIK_1>": _SYNTHETIC_NIK}

        async def delete(self, request_id: str) -> None:
            deleted_ids.append(request_id)

    upstream = (
        FakeUpstream(stream_lines=[_sse_data_line("Halo <IV_NIK_1>"), "data: [DONE]"])
        if is_streaming
        else FakeUpstream(
            response=UpstreamResponse(
                status_code=200, payload=_sample_completion("Halo <IV_NIK_1>")
            )
        )
    )
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=FailingVault(),
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": is_streaming,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyErrorOutcome)
    assert outcome.status_code == 503
    assert outcome.code == "privacy_engine_unavailable"
    assert len(deleted_ids) == 1
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "fail_closed"
    if fail_on == "put":
        assert upstream.received_payloads == []
    if fail_on == "get" and is_streaming:
        assert upstream.stream_closed_count == 1


@pytest.mark.parametrize("is_streaming", [False, True])
async def test_proxy_overhead_ms_consistently_includes_vault_read_duration(
    is_streaming: bool,
) -> None:
    class SlowGetVault(InMemoryVault):
        async def get(self, request_id: str) -> dict[str, str]:
            await asyncio.sleep(0.04)
            return await super().get(request_id)

    vault = SlowGetVault()
    audit = InMemoryAuditLogger()
    upstream = (
        FakeUpstream(stream_lines=[_sse_data_line("Halo <IV_NIK_1>"), "data: [DONE]"])
        if is_streaming
        else FakeUpstream(
            response=UpstreamResponse(
                status_code=200, payload=_sample_completion("Halo <IV_NIK_1>")
            )
        )
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": is_streaming,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    if is_streaming:
        assert isinstance(outcome, ProxyStreamOutcome)
        events = [event async for event in outcome.events]
        assert any(_SYNTHETIC_NIK in event for event in events)
    else:
        assert isinstance(outcome, ProxyJsonOutcome)

    assert outcome.overhead_ms >= 30
    assert len(audit.records) == 1
    assert audit.records[0].proxy_overhead_ms == outcome.overhead_ms


async def test_proxy_streaming_rehydrates_split_chunks_and_cleanup_is_idempotent() -> None:
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("NIK Anda <IV_N"),
            _sse_data_line("IK_1> terverifikasi."),
            "data: [DONE]",
        ]
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyStreamOutcome)
    assert outcome.status_code == 200
    events = [event async for event in outcome.events]
    # Calling cleanup again (as HTTP BackgroundTask does) must be a no-op.
    await outcome.cleanup()

    combined = "".join(events)
    assert _SYNTHETIC_NIK in combined
    assert "<IV_NIK_1>" not in combined
    assert upstream.stream_closed_count == 1
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "masked"
    assert audit.records[0].is_streaming is True


async def test_proxy_streaming_abort_cleanup_without_consuming_events() -> None:
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(stream_lines=[_sse_data_line("Halo <IV_NIK_1>"), "data: [DONE]"])
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyStreamOutcome)
    await outcome.cleanup()
    await outcome.cleanup()

    assert upstream.stream_closed_count == 1
    assert vault.active_keys == []
    assert len(audit.records) == 1


async def test_proxy_streaming_mid_stream_error_records_upstream_error_once() -> None:
    async def _broken_stream(_payload: dict[str, Any]) -> AsyncIterator[str]:
        yield _sse_data_line("Halo ")
        raise UpstreamError("mid-stream disconnect")

    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(stream_factory=_broken_stream)
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )
    assert isinstance(outcome, ProxyStreamOutcome)

    with pytest.raises(UpstreamError):
        async for _event in outcome.events:
            pass
    await outcome.cleanup()

    assert upstream.stream_closed_count == 1
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "upstream_error"


async def test_proxy_streaming_defers_vault_read_on_upstream_4xx() -> None:
    get_calls = 0

    class SpyGetVault(InMemoryVault):
        async def get(self, request_id: str) -> dict[str, str]:
            nonlocal get_calls
            get_calls += 1
            return await super().get(request_id)

    vault = SpyGetVault()
    audit = InMemoryAuditLogger()
    error_payload = {"error": {"message": "Bad model", "type": "invalid_request_error"}}
    upstream = FakeUpstream(response=UpstreamResponse(status_code=400, payload=error_payload))
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "bad-model",
            "stream": True,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 400
    assert outcome.payload == error_payload
    assert get_calls == 0
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "upstream_error"


@pytest.mark.parametrize("is_streaming", [False, True])
async def test_proxy_handles_upstream_5xx_error_and_cleans_vault(is_streaming: bool) -> None:
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(error=UpstreamError("upstream 502"))
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": is_streaming,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyErrorOutcome)
    assert outcome.status_code == 502
    assert outcome.code == "upstream_error"
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "upstream_error"


async def test_proxy_non_streaming_passes_through_upstream_4xx_and_audits() -> None:
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()
    error_payload = {"error": {"message": "Unknown model", "type": "invalid_request_error"}}
    upstream = FakeUpstream(response=UpstreamResponse(status_code=400, payload=error_payload))
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=audit,
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "bad-model",
            "stream": False,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 400
    assert outcome.payload == error_payload
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "upstream_error"


@pytest.mark.parametrize("is_streaming", [False, True])
async def test_proxy_best_effort_audit_failure_does_not_fail_response(
    is_streaming: bool,
) -> None:
    class FailingAuditLogger:
        async def record(self, event: Any) -> None:
            raise RuntimeError("transient postgres outage")

    vault = InMemoryVault()
    upstream = (
        FakeUpstream(stream_lines=[_sse_data_line("Halo <IV_NIK_1>"), "data: [DONE]"])
        if is_streaming
        else FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload=_sample_completion("Halo <IV_NIK_1>"),
            )
        )
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=vault,
        upstream_client=upstream,
        audit_logger=FailingAuditLogger(),
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": is_streaming,
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    if is_streaming:
        assert isinstance(outcome, ProxyStreamOutcome)
        events = [event async for event in outcome.events]
        assert any(_SYNTHETIC_NIK in event for event in events)
    else:
        assert isinstance(outcome, ProxyJsonOutcome)
        assert _SYNTHETIC_NIK in outcome.payload["choices"][0]["message"]["content"]
    assert vault.active_keys == []


def _sse_usage_line(prompt_tokens: int, completion_tokens: int) -> str:
    chunk = {
        "id": "chatcmpl-proxy-stream",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return f"data: {json.dumps(chunk)}"


async def test_proxy_non_streaming_records_token_usage_and_increments_budget() -> None:
    now = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)
    budget_store = InMemoryTokenBudgetStore()
    audit = InMemoryAuditLogger()
    payload_with_usage = {
        **_sample_completion("Halo."),
        "usage": {"prompt_tokens": 40, "completion_tokens": 25, "total_tokens": 65},
    }
    upstream = FakeUpstream(response=UpstreamResponse(status_code=200, payload=payload_with_usage))
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=audit,
        token_budget_store=budget_store,
        clock=lambda: now,
    )
    tenant = _make_tenant(monthly_token_budget=1000)

    outcome = await proxy.execute(
        tenant=tenant,
        payload={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Halo"}],
        },
    )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 200
    assert len(audit.records) == 1
    assert audit.records[0].prompt_tokens == 40
    assert audit.records[0].completion_tokens == 25
    assert await budget_store.get_usage(tenant.id, now=now) == 65


async def test_proxy_streaming_injects_stream_options_and_records_sse_usage() -> None:
    now = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)
    budget_store = InMemoryTokenBudgetStore()
    audit = InMemoryAuditLogger()
    upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Halo "),
            _sse_data_line("dunia."),
            _sse_usage_line(30, 12),
            "data: [DONE]",
        ]
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=audit,
        token_budget_store=budget_store,
        clock=lambda: now,
    )
    tenant = _make_tenant(monthly_token_budget=1000)

    outcome = await proxy.execute(
        tenant=tenant,
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": "Halo"}],
        },
    )

    assert isinstance(outcome, ProxyStreamOutcome)
    _ = [event async for event in outcome.events]
    await outcome.cleanup()

    assert upstream.received_payloads[0]["stream_options"] == {"include_usage": True}
    assert len(audit.records) == 1
    assert audit.records[0].prompt_tokens == 30
    assert audit.records[0].completion_tokens == 12
    assert await budget_store.get_usage(tenant.id, now=now) == 42


async def test_proxy_streaming_preserves_explicit_tenant_stream_options() -> None:
    upstream = FakeUpstream(stream_lines=[_sse_data_line("Halo"), "data: [DONE]"])
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=InMemoryAuditLogger(),
        token_budget_store=InMemoryTokenBudgetStore(),
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "stream_options": {"include_usage": False},
            "messages": [{"role": "user", "content": "Halo"}],
        },
    )

    assert isinstance(outcome, ProxyStreamOutcome)
    _ = [event async for event in outcome.events]
    assert upstream.received_payloads[0]["stream_options"] == {"include_usage": False}


async def test_proxy_streaming_injects_stream_options_when_null() -> None:
    upstream = FakeUpstream(stream_lines=[_sse_data_line("Halo"), "data: [DONE]"])
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=InMemoryAuditLogger(),
        token_budget_store=InMemoryTokenBudgetStore(),
    )

    outcome = await proxy.execute(
        tenant=_make_tenant(),
        payload={
            "model": "gpt-4o-mini",
            "stream": True,
            "stream_options": None,
            "messages": [{"role": "user", "content": "Halo"}],
        },
    )

    assert isinstance(outcome, ProxyStreamOutcome)
    _ = [event async for event in outcome.events]
    assert upstream.received_payloads[0]["stream_options"] == {"include_usage": True}


async def test_proxy_rejects_with_429_and_retry_after_when_budget_exhausted() -> None:
    now = datetime(2026, 12, 31, 23, 59, 0, tzinfo=UTC)
    budget_store = InMemoryTokenBudgetStore()
    tenant = _make_tenant(monthly_token_budget=500)
    budget_store.set_usage(tenant.id, 500, now=now)

    privacy_called = False

    class SpyPrivacyEngine(_StubPrivacyEngine):
        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            nonlocal privacy_called
            privacy_called = True
            return super().mask_messages(messages, strict_block_secrets=strict_block_secrets)

    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=SpyPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=audit,
        token_budget_store=budget_store,
        clock=lambda: now,
    )

    outcome = await proxy.execute(
        tenant=tenant,
        payload={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": f"NIK {_SYNTHETIC_NIK}"}],
        },
    )

    assert isinstance(outcome, ProxyErrorOutcome)
    assert outcome.status_code == 429
    assert outcome.code == "token_budget_exceeded"
    assert outcome.extra_headers == {"Retry-After": "60"}
    assert privacy_called is False
    assert upstream.received_payloads == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "rate_limited"
    assert audit.records[0].prompt_tokens is None
    assert audit.records[0].completion_tokens is None


async def test_proxy_unlimited_tenant_is_never_rate_limited_but_records_usage() -> None:
    now = datetime(2026, 6, 15, 10, 0, tzinfo=UTC)
    budget_store = InMemoryTokenBudgetStore()
    tenant = _make_tenant(monthly_token_budget=None)
    budget_store.set_usage(tenant.id, 999_999, now=now)

    payload_with_usage = {
        **_sample_completion("Halo."),
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=payload_with_usage)
        ),
        audit_logger=audit,
        token_budget_store=budget_store,
        clock=lambda: now,
    )

    outcome = await proxy.execute(
        tenant=tenant,
        payload={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Halo"}],
        },
    )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 200
    assert audit.records[0].prompt_tokens == 10
    assert audit.records[0].completion_tokens == 5


@pytest.mark.parametrize("is_streaming", [False, True])
async def test_proxy_missing_usage_logs_warning_and_skips_incrby(
    is_streaming: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    increment_calls = 0

    class SpyBudgetStore(InMemoryTokenBudgetStore):
        async def increment_usage(
            self,
            tenant_id: uuid.UUID,
            tokens: int,
            *,
            now: datetime | None = None,
        ) -> int:
            nonlocal increment_calls
            increment_calls += 1
            return await super().increment_usage(tenant_id, tokens, now=now)

    budget_store = SpyBudgetStore()
    audit = InMemoryAuditLogger()
    upstream = (
        FakeUpstream(stream_lines=[_sse_data_line("Halo tanpa usage"), "data: [DONE]"])
        if is_streaming
        else FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=_sample_completion("Halo"))
        )
    )
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=upstream,
        audit_logger=audit,
        token_budget_store=budget_store,
    )

    with caplog.at_level(logging.WARNING, logger="ironveil"):
        outcome = await proxy.execute(
            tenant=_make_tenant(monthly_token_budget=1000),
            payload={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": "Halo"}],
            },
        )
        if is_streaming:
            assert isinstance(outcome, ProxyStreamOutcome)
            _ = [event async for event in outcome.events]
            await outcome.cleanup()

    assert increment_calls == 0
    assert len(audit.records) == 1
    assert audit.records[0].prompt_tokens is None
    assert audit.records[0].completion_tokens is None
    assert "token_usage_missing" in caplog.text


async def test_proxy_fails_open_on_budget_store_errors_and_timeouts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingBudgetStore:
        async def get_usage(
            self,
            tenant_id: uuid.UUID,
            *,
            now: datetime | None = None,
        ) -> int:
            raise TokenBudgetError("redis unreachable")

        async def increment_usage(
            self,
            tenant_id: uuid.UUID,
            tokens: int,
            *,
            now: datetime | None = None,
        ) -> int:
            await asyncio.sleep(0.2)
            return tokens

    payload_with_usage = {
        **_sample_completion("Halo."),
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
    }
    audit = InMemoryAuditLogger()
    proxy = RequestProxy(
        privacy_engine=_StubPrivacyEngine(),
        ephemeral_vault=InMemoryVault(),
        upstream_client=FakeUpstream(
            response=UpstreamResponse(status_code=200, payload=payload_with_usage)
        ),
        audit_logger=audit,
        token_budget_store=FailingBudgetStore(),
        budget_timeout_seconds=0.05,
    )

    with caplog.at_level(logging.WARNING, logger="ironveil"):
        outcome = await proxy.execute(
            tenant=_make_tenant(monthly_token_budget=100),
            payload={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Halo"}],
            },
        )

    assert isinstance(outcome, ProxyJsonOutcome)
    assert outcome.status_code == 200
    assert audit.records[0].prompt_tokens == 11
    assert audit.records[0].completion_tokens == 7
    assert "token_budget_check_failed" in caplog.text
    assert "token_budget_increment_failed" in caplog.text
