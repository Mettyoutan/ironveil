"""Integration tests for POST /v1/chat/completions at the HTTP boundary."""

from __future__ import annotations

import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.auth import InMemoryTenantRepository, Tenant, VirtualKey, generate_virtual_key
from ironveil.config import Settings
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse


def _make_settings() -> Settings:
    return Settings(readiness_timeout_seconds=0.1)


def _sample_completion() -> dict[str, object]:
    return {
        "id": "chatcmpl-test-001",
        "object": "chat.completion",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Halo dari upstream."},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


def _build_proxy_app(
    *,
    is_active: bool = True,
    upstream: FakeUpstream | None = None,
) -> tuple[FastAPI, VirtualKey, FakeUpstream]:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="CS Bank Demo",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=is_active,
    )
    fake_upstream = upstream or FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    app = create_app(
        settings=_make_settings(),
        readiness_checks={},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=fake_upstream,
    )
    return app, vkey, fake_upstream


def _assert_base_observability_headers(headers: object) -> None:
    request_id = headers.get("X-IronVeil-Request-Id")  # type: ignore[union-attr]
    assert request_id is not None
    parsed_uuid = uuid.UUID(request_id)
    assert parsed_uuid.version == 4

    overhead_ms = headers.get("X-IronVeil-Overhead-Ms")  # type: ignore[union-attr]
    assert overhead_ms is not None
    assert int(overhead_ms) >= 0


def _assert_observability_headers(headers: object) -> None:
    _assert_base_observability_headers(headers)
    assert headers.get("X-IronVeil-Entities-Masked") == "0"  # type: ignore[union-attr]
    assert headers.get("X-IronVeil-Secrets-Redacted") == "0"  # type: ignore[union-attr]


def test_chat_completions_succeeds_with_valid_virtual_key() -> None:
    upstream_payload = _sample_completion()
    app, vkey, upstream = _build_proxy_app(
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=upstream_payload))
    )

    request_body = {
        "model": "gpt-4o-mini",
        "stream": False,
        "messages": [{"role": "user", "content": "Halo, cek status layanan."}],
    }

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json=request_body,
        )

    assert response.status_code == 200
    assert response.json() == upstream_payload
    assert upstream.received_payloads == [request_body]
    _assert_observability_headers(response.headers)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer iv_live_unknown_key_12345"},
    ],
)
def test_chat_completions_rejects_missing_malformed_or_unknown_virtual_key(
    headers: dict[str, str],
) -> None:
    app, _, upstream = _build_proxy_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "halo"}]},
        )

    assert response.status_code == 401
    body = response.json()
    assert body["error"]["code"] == "invalid_api_key"
    assert body["error"]["type"] == "ironveil_error"
    assert body["error"]["param"] is None
    assert upstream.received_payloads == []
    _assert_observability_headers(response.headers)


def test_chat_completions_rejects_inactive_tenant_virtual_key() -> None:
    app, vkey, upstream = _build_proxy_app(is_active=False)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "halo"}]},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert upstream.received_payloads == []
    _assert_observability_headers(response.headers)


def test_chat_completions_returns_502_on_upstream_error() -> None:
    app, vkey, _ = _build_proxy_app(
        upstream=FakeUpstream(error=UpstreamError("upstream returned HTTP 503"))
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "halo"}]},
        )

    assert response.status_code == 502
    body = response.json()
    assert body["error"]["code"] == "upstream_error"
    assert body["error"]["type"] == "ironveil_error"
    _assert_observability_headers(response.headers)


def test_chat_completions_returns_400_on_malformed_json_body() -> None:
    app, vkey, upstream = _build_proxy_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {vkey.raw}",
                "Content-Type": "application/json",
            },
            content="{not-valid-json",
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request_error"
    assert upstream.received_payloads == []
    _assert_observability_headers(response.headers)


def test_chat_completions_rejects_streaming_until_stream_ticket() -> None:
    app, vkey, upstream = _build_proxy_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "halo"}],
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request_error"
    assert upstream.received_payloads == []
    _assert_observability_headers(response.headers)


def test_chat_completions_returns_503_when_auth_store_unavailable() -> None:
    class FailingTenantRepo:
        async def get_by_key_hash(self, key_hash: str) -> Tenant | None:
            raise RuntimeError("PostgreSQL pool is unavailable")

    vkey = generate_virtual_key()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    app = create_app(
        settings=_make_settings(),
        readiness_checks={},
        tenant_repository=FailingTenantRepo(),
        upstream_client=upstream,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "halo"}]},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"
    assert upstream.received_payloads == []
    _assert_observability_headers(response.headers)


def test_non_iv_bearer_token_rejected_before_hitting_repository() -> None:
    class CountingTenantRepo:
        def __init__(self) -> None:
            self.calls = 0

        async def get_by_key_hash(self, key_hash: str) -> Tenant | None:
            self.calls += 1
            return None

    repo = CountingTenantRepo()
    upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    app = create_app(
        settings=_make_settings(),
        readiness_checks={},
        tenant_repository=repo,
        upstream_client=upstream,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-not-ironveil-key"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "halo"}]},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert repo.calls == 0
    _assert_observability_headers(response.headers)


def test_observability_headers_attached_to_health_and_404_responses() -> None:
    app, _, _ = _build_proxy_app()

    with TestClient(app) as client:
        health_response = client.get("/health")
        not_found_response = client.get("/v1/does-not-exist")

    assert health_response.status_code == 200
    _assert_base_observability_headers(health_response.headers)
    assert not_found_response.status_code == 404
    _assert_base_observability_headers(not_found_response.headers)
