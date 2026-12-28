"""HTTP integration tests for Token Usage extraction and Monthly Token Budget (Issue #31)."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ironveil.privacy import MaskResult
from ironveil.ratelimit import InMemoryTokenBudgetStore, TokenBudgetError
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse
from ironveil.vault import VaultError
from tests.integration.harness import (
    SYNTHETIC_NIK,
    build_test_app,
    sample_completion,
    sse_data_line,
)


def _sse_usage_line(prompt_tokens: int, completion_tokens: int) -> str:
    chunk = {
        "id": "chatcmpl-sse-001",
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


def test_http_non_streaming_records_usage_and_keeps_observability_headers_unchanged() -> None:
    payload = sample_completion("Halo dari upstream.")
    payload["usage"] = {"prompt_tokens": 21, "completion_tokens": 13, "total_tokens": 34}
    bundle = build_test_app(
        monthly_token_budget=100,
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=payload)),
    )

    with TestClient(bundle.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Halo"}],
            },
        )

    assert resp.status_code == 200
    ironveil_headers = {k.lower() for k in resp.headers if k.lower().startswith("x-ironveil-")}
    assert ironveil_headers == {
        "x-ironveil-request-id",
        "x-ironveil-entities-masked",
        "x-ironveil-secrets-redacted",
        "x-ironveil-overhead-ms",
    }
    assert "retry-after" not in {k.lower() for k in resp.headers}
    assert len(bundle.audit.records) == 1
    assert bundle.audit.records[0].prompt_tokens == 21
    assert bundle.audit.records[0].completion_tokens == 13


def test_http_streaming_injects_stream_options_preserves_explicit_and_records_usage() -> None:
    upstream = FakeUpstream(
        stream_lines=[
            sse_data_line("Halo "),
            sse_data_line("dunia."),
            _sse_usage_line(15, 9),
            "data: [DONE]",
        ]
    )
    bundle = build_test_app(monthly_token_budget=500, upstream=upstream)

    with TestClient(bundle.app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Halo"}],
            },
        ) as resp:
            assert resp.status_code == 200
            _ = "".join(resp.iter_text())

        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "stream_options": {"include_usage": False},
                "messages": [{"role": "user", "content": "Halo lagi"}],
            },
        ) as resp2:
            assert resp2.status_code == 200
            _ = "".join(resp2.iter_text())

    assert upstream.received_payloads[0]["stream_options"] == {"include_usage": True}
    assert upstream.received_payloads[1]["stream_options"] == {"include_usage": False}
    assert len(bundle.audit.records) == 2
    assert bundle.audit.records[0].prompt_tokens == 15
    assert bundle.audit.records[0].completion_tokens == 9


def test_http_429_when_monthly_budget_reached_skips_privacy_and_upstream() -> None:
    privacy_called = False

    class SpyPrivacyEngine:
        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            nonlocal privacy_called
            privacy_called = True
            return MaskResult(messages=messages)

    budget_store = InMemoryTokenBudgetStore()
    bundle = build_test_app(
        monthly_token_budget=50,
        privacy_engine=SpyPrivacyEngine(),
        token_budget_store=budget_store,
    )
    budget_store.set_usage(bundle.tenant.id, 50)

    with TestClient(bundle.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert resp.status_code == 429
    body = resp.json()
    assert body["error"]["code"] == "token_budget_exceeded"
    assert body["error"]["type"] == "ironveil_error"
    retry_after = int(resp.headers["Retry-After"])
    assert 1 <= retry_after <= 31 * 86400
    assert privacy_called is False
    assert bundle.upstream.received_payloads == []
    assert len(bundle.audit.records) == 1
    assert bundle.audit.records[0].outcome == "rate_limited"
    assert bundle.audit.records[0].prompt_tokens is None
    assert bundle.audit.records[0].completion_tokens is None


def test_http_second_request_blocked_after_first_request_exhausts_budget() -> None:
    payload = sample_completion("Halo.")
    payload["usage"] = {"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100}
    bundle = build_test_app(
        monthly_token_budget=100,
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=payload)),
    )

    with TestClient(bundle.app) as client:
        first = client.post(
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "1"}]},
        )
        second = client.post(
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "2"}]},
        )

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "token_budget_exceeded"
    assert len(bundle.upstream.received_payloads) == 1
    assert [r.outcome for r in bundle.audit.records] == ["allowed", "rate_limited"]


def test_http_tenant_without_budget_is_never_rate_limited_but_audits_usage() -> None:
    budget_store = InMemoryTokenBudgetStore()
    payload = sample_completion("Halo.")
    payload["usage"] = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
    bundle = build_test_app(
        monthly_token_budget=None,
        token_budget_store=budget_store,
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=payload)),
    )
    budget_store.set_usage(bundle.tenant.id, 10_000_000)

    with TestClient(bundle.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Halo"}]},
        )

    assert resp.status_code == 200
    assert bundle.audit.records[0].prompt_tokens == 8
    assert bundle.audit.records[0].completion_tokens == 4


def test_http_aborted_stream_leaves_tokens_none_and_warns(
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

    async def _aborted_stream(_payload: dict[str, Any]) -> AsyncIterator[str]:
        yield sse_data_line("Halo ")
        raise UpstreamError("connection reset")

    bundle = build_test_app(
        monthly_token_budget=500,
        token_budget_store=SpyBudgetStore(),
        upstream=FakeUpstream(stream_factory=_aborted_stream),
    )

    with (
        caplog.at_level(logging.WARNING, logger="ironveil"),
        TestClient(bundle.app, raise_server_exceptions=False) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            headers=bundle.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Halo"}],
            },
        ) as resp,
    ):
        _ = "".join(resp.iter_text())

    assert increment_calls == 0
    assert len(bundle.audit.records) == 1
    assert bundle.audit.records[0].outcome == "upstream_error"
    assert bundle.audit.records[0].prompt_tokens is None
    assert bundle.audit.records[0].completion_tokens is None
    assert "token_usage_missing" in caplog.text


@pytest.mark.parametrize("is_streaming", [False, True])
@pytest.mark.parametrize(
    "bad_usage",
    [None, {"prompt_tokens": -5, "completion_tokens": 2}, "invalid"],
)
def test_http_missing_or_invalid_usage_skips_incrby_and_warns(
    is_streaming: bool,
    bad_usage: Any,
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

    if is_streaming:
        bad_chunk = {
            "id": "chatcmpl-sse-bad-usage",
            "object": "chat.completion.chunk",
            "created": 1735128000,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": bad_usage,
        }
        upstream = FakeUpstream(
            stream_lines=[
                sse_data_line("Halo."),
                f"data: {json.dumps(bad_chunk)}",
                "data: [DONE]",
            ]
        )
    else:
        payload = sample_completion("Halo.")
        if bad_usage is None:
            payload.pop("usage", None)
        else:
            payload["usage"] = bad_usage
        upstream = FakeUpstream(response=UpstreamResponse(status_code=200, payload=payload))

    bundle = build_test_app(
        monthly_token_budget=500,
        token_budget_store=SpyBudgetStore(),
        upstream=upstream,
    )

    with caplog.at_level(logging.WARNING, logger="ironveil"), TestClient(bundle.app) as client:
        if is_streaming:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers=bundle.auth_headers,
                json={
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Halo"}],
                },
            ) as resp:
                assert resp.status_code == 200
                _ = "".join(resp.iter_text())
        else:
            resp = client.post(
                "/v1/chat/completions",
                headers=bundle.auth_headers,
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "Halo"}],
                },
            )
            assert resp.status_code == 200

    assert increment_calls == 0
    assert len(bundle.audit.records) == 1
    assert bundle.audit.records[0].prompt_tokens is None
    assert bundle.audit.records[0].completion_tokens is None
    assert "token_usage_missing" in caplog.text


def test_http_budget_store_failure_fails_open_while_vault_failure_fails_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingBudgetStore:
        async def get_usage(
            self,
            tenant_id: uuid.UUID,
            *,
            now: datetime | None = None,
        ) -> int:
            raise TokenBudgetError("redis down")

        async def increment_usage(
            self,
            tenant_id: uuid.UUID,
            tokens: int,
            *,
            now: datetime | None = None,
        ) -> int:
            raise TokenBudgetError("redis down")

    class FailingVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            raise VaultError("redis down")

        async def get(self, request_id: str) -> dict[str, str]:
            raise VaultError("redis down")

        async def delete(self, request_id: str) -> None:
            return None

    # 1. Non-PII request succeeds (Fail-Open) despite failing TokenBudgetStore
    bundle_open = build_test_app(
        monthly_token_budget=10,
        token_budget_store=FailingBudgetStore(),
    )
    with caplog.at_level(logging.WARNING, logger="ironveil"), TestClient(bundle_open.app) as client:
        resp_open = client.post(
            "/v1/chat/completions",
            headers=bundle_open.auth_headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Halo"}]},
        )

    assert resp_open.status_code == 200
    assert "token_budget_check_failed" in caplog.text
    assert "token_budget_increment_failed" in caplog.text

    # 2. Request with Personal Data still Fails-Closed (503) when EphemeralVault fails
    bundle_closed = build_test_app(
        monthly_token_budget=10,
        token_budget_store=FailingBudgetStore(),
        vault=FailingVault(),
    )
    with TestClient(bundle_closed.app) as client:
        resp_closed = client.post(
            "/v1/chat/completions",
            headers=bundle_closed.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": f"NIK {SYNTHETIC_NIK}"}],
            },
        )

    assert resp_closed.status_code == 503
    assert resp_closed.json()["error"]["code"] == "privacy_engine_unavailable"
    assert bundle_closed.upstream.received_payloads == []
