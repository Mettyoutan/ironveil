"""Integration tests for POST /v1/chat/completions at the HTTP boundary."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Mapping, MutableMapping
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, VirtualKey, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import DefaultPrivacyEngine, PrivacyEngine
from ironveil.upstream import FakeUpstream, UpstreamError, UpstreamResponse
from ironveil.vault import EphemeralVault, InMemoryVault, VaultError

_SHARED_PRIVACY_ENGINE = DefaultPrivacyEngine()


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
    strict_block_secrets: bool = False,
    upstream: FakeUpstream | None = None,
    vault: EphemeralVault | None = None,
    privacy_engine: PrivacyEngine | None = None,
) -> tuple[FastAPI, VirtualKey, FakeUpstream, InMemoryVault | EphemeralVault]:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="CS Bank Demo",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=is_active,
        strict_block_secrets=strict_block_secrets,
    )
    fake_upstream = upstream or FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=_sample_completion())
    )
    active_vault: EphemeralVault = vault if vault is not None else InMemoryVault()
    app = create_app(
        settings=_make_settings(),
        readiness_checks={},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=fake_upstream,
        ephemeral_vault=active_vault,
        privacy_engine=privacy_engine or _SHARED_PRIVACY_ENGINE,
        audit_logger=InMemoryAuditLogger(),
    )
    return app, vkey, fake_upstream, active_vault


def _assert_base_observability_headers(headers: Mapping[str, str]) -> None:
    request_id = headers.get("X-IronVeil-Request-Id")
    assert request_id is not None
    parsed_uuid = uuid.UUID(request_id)
    assert parsed_uuid.version == 4

    overhead_ms = headers.get("X-IronVeil-Overhead-Ms")
    assert overhead_ms is not None
    assert int(overhead_ms) >= 0


def _assert_observability_headers(headers: Mapping[str, str]) -> None:
    _assert_base_observability_headers(headers)
    assert headers.get("X-IronVeil-Entities-Masked") == "0"
    assert headers.get("X-IronVeil-Secrets-Redacted") == "0"


def test_chat_completions_succeeds_with_valid_virtual_key() -> None:
    upstream_payload = _sample_completion()
    app, vkey, upstream, _ = _build_proxy_app(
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
    app, _, upstream, _ = _build_proxy_app()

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
    app, vkey, upstream, _ = _build_proxy_app(is_active=False)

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
    app, vkey, _, _ = _build_proxy_app(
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
    app, vkey, upstream, _ = _build_proxy_app()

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


def test_chat_completions_rejects_non_boolean_stream_field() -> None:
    app, vkey, upstream, _ = _build_proxy_app()

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": "yes",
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
    app, _, _, _ = _build_proxy_app()

    with TestClient(app) as client:
        health_response = client.get("/health")
        not_found_response = client.get("/v1/does-not-exist")

    assert health_response.status_code == 200
    _assert_base_observability_headers(health_response.headers)
    assert not_found_response.status_code == 404
    _assert_base_observability_headers(not_found_response.headers)


def test_chat_completions_masks_all_roles_rehydrates_and_cleans_vault() -> None:
    upstream_reply = {
        "id": "chatcmpl-masked-001",
        "object": "chat.completion",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Verifikasi NIK <IV_NIK_1> dan HP <iv_phone_1> berhasil.",
                },
                "finish_reason": "stop",
            }
        ],
    }
    vault = InMemoryVault()
    app, vkey, upstream, _ = _build_proxy_app(
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=upstream_reply)),
        vault=vault,
    )

    raw_nik = "3273011508950001"
    raw_phone = "081234567890"
    request_body = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": f"Bantu nasabah NIK {raw_nik}."},
            {"role": "user", "content": f"NIK saya {raw_nik}, hubungi {raw_phone}."},
            {"role": "assistant", "content": f"Baik, NIK {raw_nik} sedang diperiksa."},
        ],
    }

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json=request_body,
        )

    assert response.status_code == 200
    assert len(upstream.received_payloads) == 1
    sent_payload_text = str(upstream.received_payloads[0])
    assert raw_nik not in sent_payload_text
    assert raw_phone not in sent_payload_text
    assert upstream.received_payloads[0]["messages"] == [
        {"role": "system", "content": "Bantu nasabah NIK <IV_NIK_1>."},
        {"role": "user", "content": "NIK saya <IV_NIK_1>, hubungi <IV_PHONE_1>."},
        {"role": "assistant", "content": "Baik, NIK <IV_NIK_1> sedang diperiksa."},
    ]

    body = response.json()
    assert (
        body["choices"][0]["message"]["content"]
        == f"Verifikasi NIK {raw_nik} dan HP {raw_phone} berhasil."
    )
    _assert_base_observability_headers(response.headers)
    assert response.headers["X-IronVeil-Entities-Masked"] == "4"
    assert response.headers["X-IronVeil-Secrets-Redacted"] == "0"
    assert vault.active_keys == []


def test_chat_completions_cleans_vault_in_finally_when_upstream_fails() -> None:
    vault = InMemoryVault()
    app, vkey, _, _ = _build_proxy_app(
        upstream=FakeUpstream(error=UpstreamError("upstream timeout")),
        vault=vault,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"
    assert response.headers["X-IronVeil-Entities-Masked"] == "1"
    assert vault.active_keys == []


def test_chat_completions_preserves_hard_negatives_without_masking() -> None:
    app, vkey, upstream, vault = _build_proxy_app()
    content = "Order ID: 8801234567890123 dan Virtual Account: 3273011508950001."

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": content}],
            },
        )

    assert response.status_code == 200
    assert upstream.received_payloads[0]["messages"][0]["content"] == content
    assert response.headers["X-IronVeil-Entities-Masked"] == "0"
    assert isinstance(vault, InMemoryVault)
    assert vault.active_keys == []


def test_chat_completions_fails_closed_when_ephemeral_vault_write_fails() -> None:
    class FailingVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            raise VaultError("redis unavailable")

        async def get(self, request_id: str) -> dict[str, str]:
            return {}

        async def delete(self, request_id: str) -> None:
            return None

    app, vkey, upstream, _ = _build_proxy_app(vault=FailingVault())

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert upstream.received_payloads == []


def test_chat_completions_cleans_vault_in_finally_when_vault_get_fails() -> None:
    deleted_request_ids: list[str] = []

    class FailingGetVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            return None

        async def get(self, request_id: str) -> dict[str, str]:
            raise VaultError("redis read timeout")

        async def delete(self, request_id: str) -> None:
            deleted_request_ids.append(request_id)

    app, vkey, _, _ = _build_proxy_app(vault=FailingGetVault())

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert len(deleted_request_ids) == 1


def test_chat_completions_redacts_secrets_one_way_without_vault_or_rehydration() -> None:
    recorded_mappings: list[dict[str, str]] = []

    class SpyVault(InMemoryVault):
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            recorded_mappings.append(dict(mapping))
            await super().put(request_id, mapping, ttl_seconds=ttl_seconds)

    upstream_reply = {
        "id": "chatcmpl-secret-redact-001",
        "object": "chat.completion",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "NIK <IV_NIK_1> terverifikasi; "
                        "kredensial <REDACTED_SECRET_1> tidak dipulihkan."
                    ),
                },
                "finish_reason": "stop",
            }
        ],
    }
    vault = SpyVault()
    app, vkey, upstream, _ = _build_proxy_app(
        upstream=FakeUpstream(response=UpstreamResponse(status_code=200, payload=upstream_reply)),
        vault=vault,
    )

    raw_nik = "3273011508950001"
    raw_secret = "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"
    aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    request_body = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": f"Jangan pakai {raw_secret}."},
            {"role": "user", "content": f"NIK {raw_nik} error dengan {raw_secret}."},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Fallback secret={aws_secret}."}],
            },
        ],
    }

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json=request_body,
        )

    assert response.status_code == 200
    sent_text = str(upstream.received_payloads[0])
    assert raw_secret not in sent_text
    assert aws_secret not in sent_text
    assert raw_nik not in sent_text
    assert upstream.received_payloads[0]["messages"] == [
        {"role": "system", "content": "Jangan pakai <REDACTED_SECRET_1>."},
        {"role": "user", "content": "NIK <IV_NIK_1> error dengan <REDACTED_SECRET_1>."},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Fallback secret=<REDACTED_SECRET_2>."}],
        },
    ]

    assert (
        response.json()["choices"][0]["message"]["content"]
        == f"NIK {raw_nik} terverifikasi; kredensial <REDACTED_SECRET_1> tidak dipulihkan."
    )
    assert recorded_mappings == [{"<IV_NIK_1>": raw_nik}]
    assert vault.active_keys == []
    _assert_base_observability_headers(response.headers)
    assert response.headers["X-IronVeil-Entities-Masked"] == "1"
    assert response.headers["X-IronVeil-Secrets-Redacted"] == "3"


@pytest.mark.parametrize(
    "messages",
    [
        [
            {
                "role": "user",
                "content": "DB URL postgres://admin:S3cr3tPass99@db.internal:5432/app",
            }
        ],
        [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Gunakan wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                    }
                ],
            }
        ],
    ],
)
def test_chat_completions_blocks_secret_with_400_when_strict_block_secrets_enabled(
    messages: list[dict[str, Any]],
) -> None:
    vault = InMemoryVault()
    app, vkey, upstream, _ = _build_proxy_app(
        strict_block_secrets=True,
        vault=vault,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": messages,
            },
        )

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "secret_blocked"
    assert body["error"]["type"] == "ironveil_error"
    assert body["error"]["param"] is None
    assert upstream.received_payloads == []
    assert vault.active_keys == []
    _assert_observability_headers(response.headers)


def _sse_data_line(content: str | None, *, finish_reason: str | None = None) -> str:
    delta: dict[str, object] = {}
    if content is not None:
        delta["content"] = content
    chunk = {
        "id": "chatcmpl-sse-001",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}"


def test_chat_completions_streams_sse_with_split_chunk_rehydration_and_vault_cleanup() -> None:
    vault = InMemoryVault()
    fake_upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Verifikasi NIK <IV_N"),
            "",
            _sse_data_line("IK_1>, HP <iv_ph"),
            "",
            _sse_data_line("one_1>, Secret <REDACTED_SECRET_1>."),
            "",
            _sse_data_line(None, finish_reason="stop"),
            "",
            "data: [DONE]",
            "",
        ]
    )
    app, vkey, upstream, _ = _build_proxy_app(upstream=fake_upstream, vault=vault)

    raw_nik = "3273011508950001"
    raw_phone = "081234567890"
    raw_secret = "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"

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
                        "content": f"NIK {raw_nik}, HP {raw_phone}, key {raw_secret}",
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    _assert_base_observability_headers(response.headers)
    assert response.headers["X-IronVeil-Entities-Masked"] == "2"
    assert response.headers["X-IronVeil-Secrets-Redacted"] == "1"

    assert len(upstream.received_payloads) == 1
    sent_text = str(upstream.received_payloads[0])
    assert raw_nik not in sent_text
    assert raw_phone not in sent_text
    assert raw_secret not in sent_text

    data_lines = [
        line.removeprefix("data: ")
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert data_lines[-1] == "[DONE]"
    assembled = "".join(
        json.loads(item)["choices"][0]["delta"].get("content", "") for item in data_lines[:-1]
    )
    assert assembled == f"Verifikasi NIK {raw_nik}, HP {raw_phone}, Secret <REDACTED_SECRET_1>."
    assert vault.active_keys == []
    assert fake_upstream.stream_closed_count == 1


def test_chat_completions_stream_returns_502_and_cleans_vault_on_pre_stream_error() -> None:
    vault = InMemoryVault()
    app, vkey, _, _ = _build_proxy_app(
        upstream=FakeUpstream(error=UpstreamError("upstream unavailable")),
        vault=vault,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_error"
    _assert_base_observability_headers(response.headers)
    assert response.headers["X-IronVeil-Entities-Masked"] == "1"
    assert vault.active_keys == []


def test_chat_completions_stream_cleans_vault_when_stream_errors_mid_flight() -> None:
    vault = InMemoryVault()

    async def failing_stream(_payload: dict[str, object]) -> AsyncIterator[str]:
        yield _sse_data_line("Mulai <IV_N")
        raise RuntimeError("mid-stream upstream reset")

    fake_upstream = FakeUpstream(stream_factory=failing_stream)
    app, vkey, _, _ = _build_proxy_app(upstream=fake_upstream, vault=vault)

    with TestClient(app, raise_server_exceptions=False) as client:
        client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert vault.active_keys == []
    assert fake_upstream.stream_closed_count == 1


def test_chat_completions_stream_cleans_vault_when_client_aborts_early() -> None:
    vault = InMemoryVault()
    fake_upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Bagian 1 "),
            _sse_data_line("NIK <IV_NIK_1>"),
            _sse_data_line("Bagian 3"),
            "data: [DONE]",
        ]
    )
    app, vkey, _, _ = _build_proxy_app(upstream=fake_upstream, vault=vault)

    with (
        TestClient(app) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        ) as response,
    ):
        assert response.status_code == 200
        first_line = next(response.iter_lines())
        assert first_line.startswith("data: ")

    assert vault.active_keys == []
    assert fake_upstream.stream_closed_count == 1


def test_chat_completions_stream_passes_through_4xx_json_and_cleans_vault() -> None:
    vault = InMemoryVault()
    error_payload = {"error": {"message": "Unknown model", "type": "invalid_request_error"}}
    app, vkey, _, _ = _build_proxy_app(
        upstream=FakeUpstream(response=UpstreamResponse(status_code=400, payload=error_payload)),
        vault=vault,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "bad-model",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 400
    assert response.json() == error_payload
    _assert_base_observability_headers(response.headers)
    assert response.headers["X-IronVeil-Entities-Masked"] == "1"
    assert vault.active_keys == []


def test_chat_completions_stream_does_not_read_vault_when_upstream_returns_4xx() -> None:
    get_calls = 0

    class SpyGetVault(InMemoryVault):
        async def get(self, request_id: str) -> dict[str, str]:
            nonlocal get_calls
            get_calls += 1
            return await super().get(request_id)

    vault = SpyGetVault()
    error_payload = {"error": {"message": "Bad model", "type": "invalid_request_error"}}
    app, vkey, _, _ = _build_proxy_app(
        upstream=FakeUpstream(response=UpstreamResponse(status_code=400, payload=error_payload)),
        vault=vault,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "bad-model",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 400
    assert get_calls == 0
    assert vault.active_keys == []


def test_chat_completions_stream_closes_upstream_and_vault_when_vault_get_fails() -> None:
    deleted_request_ids: list[str] = []

    class FailingGetVault:
        async def put(
            self,
            request_id: str,
            mapping: dict[str, str],
            ttl_seconds: int | None = None,
        ) -> None:
            return None

        async def get(self, request_id: str) -> dict[str, str]:
            raise VaultError("redis read timeout")

        async def delete(self, request_id: str) -> None:
            deleted_request_ids.append(request_id)

    fake_upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Halo <IV_NIK_1>"),
            "data: [DONE]",
        ]
    )
    app, vkey, _, _ = _build_proxy_app(upstream=fake_upstream, vault=FailingGetVault())

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert fake_upstream.stream_closed_count == 1
    assert len(deleted_request_ids) == 1


async def test_chat_completions_stream_cleans_up_if_disconnected_before_first_chunk() -> None:
    vault = InMemoryVault()
    fake_upstream = FakeUpstream(
        stream_lines=[
            _sse_data_line("Halo <IV_NIK_1>"),
            "data: [DONE]",
        ]
    )
    app, vkey, _, _ = _build_proxy_app(upstream=fake_upstream, vault=vault)
    body = json.dumps(
        {
            "model": "gpt-4o-mini",
            "stream": True,
            "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
        }
    ).encode("utf-8")

    receive_messages: list[dict[str, Any]] = [
        {"type": "http.request", "body": body, "more_body": False},
        {"type": "http.disconnect"},
    ]

    async def receive() -> dict[str, Any]:
        if receive_messages:
            return receive_messages.pop(0)
        return {"type": "http.disconnect"}

    async def send(_message: MutableMapping[str, Any]) -> None:
        return None

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {vkey.raw}".encode()),
            (b"content-type", b"application/json"),
        ],
    }

    async with app.router.lifespan_context(app):
        await app(scope, receive, send)

    assert vault.active_keys == []
    assert fake_upstream.stream_closed_count == 1


@pytest.mark.parametrize("is_streaming", [False, True])
def test_chat_completions_overhead_header_includes_vault_read_for_both_modes(
    is_streaming: bool,
) -> None:
    class SlowGetVault(InMemoryVault):
        async def get(self, request_id: str) -> dict[str, str]:
            await asyncio.sleep(0.04)
            return await super().get(request_id)

    vault = SlowGetVault()
    upstream = (
        FakeUpstream(stream_lines=[_sse_data_line("Halo <IV_NIK_1>"), "data: [DONE]"])
        if is_streaming
        else FakeUpstream(
            response=UpstreamResponse(
                status_code=200,
                payload={
                    **_sample_completion(),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Halo <IV_NIK_1>"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        )
    )
    app, vkey, _, _ = _build_proxy_app(upstream=upstream, vault=vault)

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "stream": is_streaming,
                "messages": [{"role": "user", "content": "NIK saya 3273011508950001."}],
            },
        )

    assert response.status_code == 200
    assert "3273011508950001" in response.text
    assert int(response.headers["X-IronVeil-Overhead-Ms"]) >= 30
    assert vault.active_keys == []
