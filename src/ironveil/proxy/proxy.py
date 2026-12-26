"""Deep Request Proxy module orchestrating chat-completion Requests."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ironveil.audit import (
    AuditLogger,
    AuditOutcome,
    AuditRecord,
    emit_audit_record,
    normalize_model_name,
    resolve_success_outcome,
)
from ironveil.auth import Tenant
from ironveil.privacy import (
    MaskResult,
    PrivacyEngine,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    rehydrate_chat_completion,
)
from ironveil.streaming import rehydrate_sse_stream
from ironveil.upstream import (
    UpstreamClient,
    UpstreamError,
    UpstreamResponse,
)
from ironveil.vault import EphemeralVault

logger = logging.getLogger("ironveil")


@dataclass(frozen=True)
class ProxyJsonOutcome:
    """Non-streaming or upstream-4xx JSON response produced by RequestProxy."""

    status_code: int
    payload: dict[str, Any]
    entities_masked: int
    secrets_redacted: int
    overhead_ms: int


@dataclass(frozen=True)
class ProxyStreamOutcome:
    """Streaming SSE response handle with an idempotent cleanup callback."""

    status_code: int
    events: AsyncIterator[str]
    cleanup: Callable[[], Awaitable[None]]
    entities_masked: int
    secrets_redacted: int
    overhead_ms: int


@dataclass(frozen=True)
class ProxyErrorOutcome:
    """Domain error translated by the HTTP adapter into an OpenAI-compatible error."""

    status_code: int
    code: str
    message: str
    entities_masked: int = 0
    secrets_redacted: int = 0
    overhead_ms: int = 0


ProxyOutcome = ProxyJsonOutcome | ProxyStreamOutcome | ProxyErrorOutcome


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.perf_counter() - started_at) * 1000))


class RequestProxy:
    """Deep orchestrator for chat-completion Requests across privacy, vault, upstream, and audit."""

    def __init__(
        self,
        *,
        privacy_engine: PrivacyEngine,
        ephemeral_vault: EphemeralVault,
        upstream_client: UpstreamClient,
        audit_logger: AuditLogger,
        privacy_timeout_seconds: float = 5.0,
    ) -> None:
        self._privacy_engine = privacy_engine
        self._vault = ephemeral_vault
        self._upstream = upstream_client
        self._audit_logger = audit_logger
        self._privacy_timeout_seconds = privacy_timeout_seconds

    async def execute(
        self,
        *,
        tenant: Tenant,
        payload: Any,
        request_id: str | None = None,
        started_at: float | None = None,
    ) -> ProxyOutcome:
        """Validate, inspect, forward, rehydrate, and audit a chat-completion Request."""
        active_request_id = request_id or str(uuid.uuid4())
        request_uuid = uuid.UUID(active_request_id)
        started = started_at if started_at is not None else time.perf_counter()

        if not isinstance(payload, dict):
            return ProxyErrorOutcome(
                status_code=400,
                code="invalid_request_error",
                message="Request body must be a JSON object.",
                overhead_ms=_elapsed_ms(started),
            )

        raw_stream = payload.get("stream", False)
        if not isinstance(raw_stream, bool):
            return ProxyErrorOutcome(
                status_code=400,
                code="invalid_request_error",
                message="Field 'stream' must be a boolean.",
                overhead_ms=_elapsed_ms(started),
            )
        is_streaming = raw_stream

        raw_messages = payload.get("messages")
        if raw_messages is not None and not isinstance(raw_messages, list):
            return ProxyErrorOutcome(
                status_code=400,
                code="invalid_request_error",
                message="Field 'messages' must be a JSON array.",
                overhead_ms=_elapsed_ms(started),
            )

        requested_model = normalize_model_name(payload.get("model"))
        routed_model = requested_model

        async def _record_audit(
            outcome: AuditOutcome,
            *,
            mask: MaskResult | None = None,
            overhead_ms: int | None = None,
        ) -> None:
            total_latency_ms = _elapsed_ms(started)
            recorded_overhead_ms = (
                max(0, overhead_ms) if overhead_ms is not None else total_latency_ms
            )
            await emit_audit_record(
                self._audit_logger,
                AuditRecord(
                    request_id=request_uuid,
                    tenant_id=tenant.id,
                    requested_model=requested_model,
                    routed_model=routed_model,
                    is_streaming=is_streaming,
                    outcome=outcome,
                    entity_counts=mask.entity_counts if mask is not None else {},
                    secrets_redacted=mask.secrets_redacted if mask is not None else 0,
                    proxy_overhead_ms=recorded_overhead_ms,
                    total_latency_ms=total_latency_ms,
                ),
            )

        if isinstance(raw_messages, list):
            try:
                mask_result = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._privacy_engine.mask_messages,
                        raw_messages,
                        strict_block_secrets=tenant.strict_block_secrets,
                    ),
                    timeout=self._privacy_timeout_seconds,
                )
            except SecretBlockedError as exc:
                logger.info(
                    "secret_blocked request_id=%s tenant_id=%s",
                    active_request_id,
                    tenant.id,
                )
                overhead_ms = _elapsed_ms(started)
                await _record_audit(
                    "blocked_secret",
                    mask=MaskResult(
                        messages=[],
                        entity_counts=exc.entity_counts,
                        secrets_redacted=exc.secrets_detected,
                    ),
                    overhead_ms=overhead_ms,
                )
                return ProxyErrorOutcome(
                    status_code=400,
                    code="secret_blocked",
                    message=str(exc),
                    overhead_ms=overhead_ms,
                )
            except (TimeoutError, PrivacyEngineUnavailableError, Exception) as exc:
                logger.warning(
                    "privacy_engine_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )
                overhead_ms = _elapsed_ms(started)
                await _record_audit("fail_closed", overhead_ms=overhead_ms)
                return ProxyErrorOutcome(
                    status_code=503,
                    code="privacy_engine_unavailable",
                    message="Privacy inspection unavailable; request rejected (fail-closed).",
                    overhead_ms=overhead_ms,
                )
            sanitized_payload: dict[str, Any] = {**payload, "messages": mask_result.messages}
        else:
            mask_result = MaskResult(messages=[])
            sanitized_payload = payload

        entities_masked = mask_result.total_entities_masked
        secrets_redacted = mask_result.secrets_redacted
        default_success_outcome = resolve_success_outcome(
            total_entities_masked=entities_masked,
            secrets_redacted=secrets_redacted,
        )

        vault_used = bool(mask_result.mapping)
        cleanup_delegated = False

        async def _cleanup_vault() -> None:
            if not vault_used:
                return
            try:
                await self._vault.delete(active_request_id)
            except Exception as exc:
                logger.warning(
                    "ephemeral_vault_cleanup_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )

        async def _fail_closed_vault(exc: Exception, *, overhead_ms: int) -> ProxyErrorOutcome:
            logger.warning(
                "ephemeral_vault_failed request_id=%s tenant_id=%s error=%s",
                active_request_id,
                tenant.id,
                type(exc).__name__,
            )
            await _record_audit("fail_closed", mask=mask_result, overhead_ms=overhead_ms)
            return ProxyErrorOutcome(
                status_code=503,
                code="privacy_engine_unavailable",
                message="Privacy inspection unavailable; request rejected (fail-closed).",
                entities_masked=entities_masked,
                secrets_redacted=secrets_redacted,
                overhead_ms=overhead_ms,
            )

        try:
            if vault_used:
                try:
                    await self._vault.put(active_request_id, mask_result.mapping)
                except Exception as exc:
                    return await _fail_closed_vault(exc, overhead_ms=_elapsed_ms(started))

            ingress_overhead_seconds = max(0.0, time.perf_counter() - started)
            ingress_overhead_ms = int(ingress_overhead_seconds * 1000)

            if is_streaming:
                try:
                    upstream_result = await self._upstream.stream_chat_completions(
                        sanitized_payload
                    )
                except UpstreamError as exc:
                    logger.warning(
                        "upstream_request_failed request_id=%s tenant_id=%s error=%s",
                        active_request_id,
                        tenant.id,
                        type(exc).__name__,
                    )
                    await _record_audit(
                        "upstream_error",
                        mask=mask_result,
                        overhead_ms=ingress_overhead_ms,
                    )
                    return ProxyErrorOutcome(
                        status_code=502,
                        code="upstream_error",
                        message="Upstream Provider is unavailable or returned an error.",
                        entities_masked=entities_masked,
                        secrets_redacted=secrets_redacted,
                        overhead_ms=ingress_overhead_ms,
                    )

                if isinstance(upstream_result, UpstreamResponse):
                    await _record_audit(
                        "upstream_error",
                        mask=mask_result,
                        overhead_ms=ingress_overhead_ms,
                    )
                    return ProxyJsonOutcome(
                        status_code=upstream_result.status_code,
                        payload=upstream_result.payload,
                        entities_masked=entities_masked,
                        secrets_redacted=secrets_redacted,
                        overhead_ms=ingress_overhead_ms,
                    )

                vault_get_seconds = 0.0
                if vault_used:
                    vault_get_started = time.perf_counter()
                    try:
                        stored_mapping = await self._vault.get(active_request_id)
                    except Exception as exc:
                        await upstream_result.aclose()
                        vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                        return await _fail_closed_vault(
                            exc,
                            overhead_ms=int((ingress_overhead_seconds + vault_get_seconds) * 1000),
                        )
                    except BaseException:
                        await upstream_result.aclose()
                        raise
                    vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                else:
                    stored_mapping = {}

                stream_overhead_ms = int((ingress_overhead_seconds + vault_get_seconds) * 1000)
                stream_cleaned = False
                stream_outcome: AuditOutcome = default_success_outcome

                async def _cleanup_stream_resources() -> None:
                    nonlocal stream_cleaned
                    if stream_cleaned:
                        return
                    stream_cleaned = True
                    try:
                        await upstream_result.aclose()
                    finally:
                        try:
                            await _cleanup_vault()
                        finally:
                            await _record_audit(
                                stream_outcome,
                                mask=mask_result,
                                overhead_ms=stream_overhead_ms,
                            )

                async def _event_stream() -> AsyncIterator[str]:
                    nonlocal stream_outcome
                    try:
                        async for event in rehydrate_sse_stream(
                            upstream_result.lines, stored_mapping
                        ):
                            yield event
                    except Exception:
                        stream_outcome = "upstream_error"
                        raise
                    finally:
                        await _cleanup_stream_resources()

                cleanup_delegated = True
                return ProxyStreamOutcome(
                    status_code=upstream_result.status_code,
                    events=_event_stream(),
                    cleanup=_cleanup_stream_resources,
                    entities_masked=entities_masked,
                    secrets_redacted=secrets_redacted,
                    overhead_ms=stream_overhead_ms,
                )

            try:
                upstream_response = await self._upstream.chat_completions(sanitized_payload)
            except UpstreamError as exc:
                logger.warning(
                    "upstream_request_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )
                await _record_audit(
                    "upstream_error",
                    mask=mask_result,
                    overhead_ms=ingress_overhead_ms,
                )
                return ProxyErrorOutcome(
                    status_code=502,
                    code="upstream_error",
                    message="Upstream Provider is unavailable or returned an error.",
                    entities_masked=entities_masked,
                    secrets_redacted=secrets_redacted,
                    overhead_ms=ingress_overhead_ms,
                )

            vault_get_seconds = 0.0
            if vault_used:
                vault_get_started = time.perf_counter()
                try:
                    stored_mapping = await self._vault.get(active_request_id)
                except Exception as exc:
                    vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                    return await _fail_closed_vault(
                        exc,
                        overhead_ms=int((ingress_overhead_seconds + vault_get_seconds) * 1000),
                    )
                vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                response_payload = rehydrate_chat_completion(
                    upstream_response.payload,
                    stored_mapping,
                )
            else:
                response_payload = upstream_response.payload

            total_overhead_ms = int((ingress_overhead_seconds + vault_get_seconds) * 1000)
            non_stream_outcome: AuditOutcome = (
                "upstream_error"
                if upstream_response.status_code >= 400
                else default_success_outcome
            )
            await _record_audit(
                non_stream_outcome,
                mask=mask_result,
                overhead_ms=total_overhead_ms,
            )
            return ProxyJsonOutcome(
                status_code=upstream_response.status_code,
                payload=response_payload,
                entities_masked=entities_masked,
                secrets_redacted=secrets_redacted,
                overhead_ms=total_overhead_ms,
            )
        finally:
            if not cleanup_delegated:
                await _cleanup_vault()
