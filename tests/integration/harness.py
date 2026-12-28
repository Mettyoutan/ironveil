"""Shared integration test harness for IronVeil HTTP and lifespan tests.

Centralizes synthetic Tenant/Virtual Key creation, FastAPI application wiring with
overridable adapters, OpenAI completion and SSE chunk builders, Audit Record
serialization helpers, and a reusable echoing SSE fake Upstream Provider adapter.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from fastapi import FastAPI

from ironveil.app import create_app
from ironveil.audit import AuditLogger, AuditRecord, InMemoryAuditLogger
from ironveil.auth import (
    InMemoryTenantRepository,
    Tenant,
    TenantRepository,
    VirtualKey,
    generate_virtual_key,
)
from ironveil.config import Settings
from ironveil.guardrails import PromptInjectionDetector
from ironveil.privacy import (
    DefaultPrivacyEngine,
    DeterministicIndonesianDetector,
    NeuralNerDetector,
    PrivacyEngine,
)
from ironveil.ratelimit import InMemoryTokenBudgetStore, TokenBudgetStore
from ironveil.upstream import FakeUpstream, UpstreamClient, UpstreamResponse, UpstreamStream
from ironveil.vault import EphemeralVault, InMemoryVault

# 100% synthetic Indonesian test fixtures (never real Personal Data or Secrets)
SYNTHETIC_NIK = "3273011508950001"
SYNTHETIC_PHONE = "0812-3456-7890"
SYNTHETIC_PERSON = "Budi Santoso"
SYNTHETIC_ADDRESS = "Jl. Sudirman No. 45, Jakarta Selatan"
SYNTHETIC_SECRET = "sk-proj-syntheticTestSecretKeyValue1234567890"

# Shared Layer 1 instances avoid re-loading Presidio spaCy models per test module.
SHARED_DETERMINISTIC_DETECTOR = DeterministicIndonesianDetector()
SHARED_PRIVACY_ENGINE = DefaultPrivacyEngine(detector=SHARED_DETERMINISTIC_DETECTOR)

_USE_SHARED_ENGINE = object()


async def _ok_readiness_check() -> bool:
    return True


def make_tenant(
    *,
    name: str = "CS Bank Demo",
    is_active: bool = True,
    strict_block_secrets: bool = False,
    monthly_token_budget: int | None = None,
) -> tuple[Tenant, VirtualKey]:
    """Create a synthetic Tenant and matching Virtual Key."""
    virtual_key = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name=name,
        api_key_hash=virtual_key.key_hash,
        api_key_prefix=virtual_key.key_prefix,
        is_active=is_active,
        strict_block_secrets=strict_block_secrets,
        monthly_token_budget=monthly_token_budget,
    )
    return tenant, virtual_key


def sample_completion(
    content: str = "Halo dari upstream.",
    *,
    model: str = "gpt-4o-mini",
    completion_id: str = "chatcmpl-test-001",
) -> dict[str, Any]:
    """Build a minimal OpenAI-compatible non-streaming chat completion payload."""
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": 1735128000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


def sse_data_line(
    content: str | None,
    *,
    finish_reason: str | None = None,
    model: str = "gpt-4o-mini",
    chunk_id: str = "chatcmpl-sse-001",
    include_role: bool = False,
) -> str:
    """Build a single OpenAI-compatible SSE `data: ...` line."""
    delta: dict[str, object] = {}
    if include_role:
        delta["role"] = "assistant"
    if content is not None:
        delta["content"] = content
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}"


def make_upstream(
    content: str = "Halo dari upstream.",
    *,
    is_streaming: bool = False,
) -> FakeUpstream:
    """Create a FakeUpstream returning either a non-streaming or SSE response."""
    if is_streaming:
        return FakeUpstream(stream_lines=[sse_data_line(content), "data: [DONE]"])
    return FakeUpstream(
        response=UpstreamResponse(status_code=200, payload=sample_completion(content))
    )


def serialize_audit_record(record: AuditRecord) -> str:
    """Serialize all fields of an AuditRecord to JSON for non-Personal Data assertions."""
    data: dict[str, Any] = {}
    for field_info in fields(record):
        value = getattr(record, field_info.name)
        data[field_info.name] = dict(value) if field_info.name == "entity_counts" else value
    return json.dumps(data, default=str)


class EchoUpstream:
    """Deterministic OpenAI-compatible fake Upstream Provider that echoes masked text.

    Supports both non-streaming and split-chunk SSE streaming responses, plus an
    optional async `on_request` hook for inspecting live state (e.g., Redis Ephemeral
    Vault keys) while a Request is in flight.
    """

    def __init__(
        self,
        *,
        non_stream_prefix: str = "Echo: ",
        stream_prefix: str = "Stream Echo: ",
        stream_chunk_size: int = 5,
        on_request: Callable[[Mapping[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self._non_stream_prefix = non_stream_prefix
        self._stream_prefix = stream_prefix
        self._stream_chunk_size = max(1, stream_chunk_size)
        self._on_request = on_request
        self.received_payloads: list[dict[str, Any]] = []

    async def _record_and_extract(self, payload: Mapping[str, Any]) -> tuple[str, str]:
        captured = dict(payload)
        self.received_payloads.append(captured)
        if self._on_request is not None:
            await self._on_request(captured)
        last_user = str(captured["messages"][-1]["content"])
        model = str(captured.get("model", "gpt-4o-mini"))
        return model, last_user

    async def chat_completions(self, payload: Mapping[str, Any]) -> UpstreamResponse:
        model, last_user = await self._record_and_extract(payload)
        return UpstreamResponse(
            status_code=200,
            payload=sample_completion(
                f"{self._non_stream_prefix}{last_user}",
                model=model,
                completion_id="chatcmpl-echo-nonstream",
            ),
        )

    async def stream_chat_completions(
        self,
        payload: Mapping[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        model, last_user = await self._record_and_extract(payload)
        echo_text = f"{self._stream_prefix}{last_user}"
        pieces = [
            echo_text[i : i + self._stream_chunk_size]
            for i in range(0, len(echo_text), self._stream_chunk_size)
        ]

        async def _lines() -> AsyncIterator[str]:
            for idx, piece in enumerate(pieces):
                yield sse_data_line(
                    piece,
                    model=model,
                    chunk_id="chatcmpl-echo-stream",
                    include_role=(idx == 0),
                )
                yield ""
            yield "data: [DONE]"
            yield ""

        return UpstreamStream(status_code=200, lines=_lines())

    async def aclose(self) -> None:
        return None


@dataclass(slots=True)
class IntegrationApp:
    """Wired FastAPI application and adapters returned by `build_test_app`."""

    app: FastAPI
    tenant: Tenant
    virtual_key: VirtualKey
    upstream: Any
    vault: Any
    audit: Any
    budget_store: Any

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.virtual_key.raw}"}


def build_test_app(
    *,
    settings: Settings | None = None,
    tenant_name: str = "CS Bank Demo",
    is_active: bool = True,
    strict_block_secrets: bool = False,
    monthly_token_budget: int | None = None,
    inspector_enabled: bool = False,
    privacy_timeout_seconds: float = 5.0,
    prompt_injection_timeout_seconds: float = 2.0,
    readiness_timeout_seconds: float = 0.1,
    tenant_repository: TenantRepository | None = None,
    upstream: UpstreamClient | None = None,
    vault: EphemeralVault | None = None,
    neural_detector: NeuralNerDetector | None = None,
    privacy_engine: PrivacyEngine | None | object = _USE_SHARED_ENGINE,
    audit_logger: AuditLogger | None = None,
    token_budget_store: TokenBudgetStore | None = None,
    prompt_injection_detector: PromptInjectionDetector | None = None,
) -> IntegrationApp:
    """Create a FastAPI integration test app with synthetic Tenant and overridable adapters."""
    tenant, virtual_key = make_tenant(
        name=tenant_name,
        is_active=is_active,
        strict_block_secrets=strict_block_secrets,
        monthly_token_budget=monthly_token_budget,
    )
    active_settings = settings or Settings(
        _env_file=None,  # type: ignore[call-arg]
        inspector_enabled=inspector_enabled,
        readiness_timeout_seconds=readiness_timeout_seconds,
        privacy_timeout_seconds=privacy_timeout_seconds,
        prompt_injection_timeout_seconds=prompt_injection_timeout_seconds,
    )
    active_repo: TenantRepository = (
        tenant_repository if tenant_repository is not None else InMemoryTenantRepository([tenant])
    )
    active_upstream: UpstreamClient = (
        upstream
        if upstream is not None
        else FakeUpstream(response=UpstreamResponse(status_code=200, payload=sample_completion()))
    )
    active_vault: EphemeralVault = vault if vault is not None else InMemoryVault()
    active_audit: AuditLogger = audit_logger if audit_logger is not None else InMemoryAuditLogger()
    active_budget_store: TokenBudgetStore = (
        token_budget_store if token_budget_store is not None else InMemoryTokenBudgetStore()
    )

    resolved_privacy_engine: PrivacyEngine | None
    if privacy_engine is _USE_SHARED_ENGINE:
        resolved_privacy_engine = (
            DefaultPrivacyEngine(
                detector=SHARED_DETERMINISTIC_DETECTOR,
                neural_detector=neural_detector,
            )
            if neural_detector is not None
            else SHARED_PRIVACY_ENGINE
        )
    else:
        resolved_privacy_engine = privacy_engine  # type: ignore[assignment]

    app = create_app(
        settings=active_settings,
        readiness_checks={"postgres": _ok_readiness_check, "redis": _ok_readiness_check},
        tenant_repository=active_repo,
        upstream_client=active_upstream,
        ephemeral_vault=active_vault,
        privacy_engine=resolved_privacy_engine,
        audit_logger=active_audit,
        token_budget_store=active_budget_store,
        prompt_injection_detector=prompt_injection_detector,
    )
    return IntegrationApp(
        app=app,
        tenant=tenant,
        virtual_key=virtual_key,
        upstream=active_upstream,
        vault=active_vault,
        audit=active_audit,
        budget_store=active_budget_store,
    )
