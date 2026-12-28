"""Deep Request Proxy module orchestrating chat-completion Requests."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
from ironveil.guardrails import (
    PromptInjectionDetector,
    PromptInjectionUnavailableError,
    extract_non_system_message_texts,
    redact_chat_completion_secrets,
)
from ironveil.privacy import (
    MaskResult,
    PrivacyEngine,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    SecretDetector,
    rehydrate_chat_completion,
)
from ironveil.ratelimit import (
    TokenBudgetStore,
    TokenUsage,
    extract_token_usage,
    seconds_until_next_utc_month,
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
    extra_headers: Mapping[str, str] = field(default_factory=dict)


ProxyOutcome = ProxyJsonOutcome | ProxyStreamOutcome | ProxyErrorOutcome


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.perf_counter() - started_at) * 1000))


def _inspect_prompt_injection(
    detector: PromptInjectionDetector,
    messages: list[Any],
) -> bool:
    """Evaluate every non-system message independently; return True if any triggers."""
    if not detector.is_ready():
        raise PromptInjectionUnavailableError("Prompt Injection detector is not ready.")
    for text in extract_non_system_message_texts(messages):
        result = detector.detect(text)
        if result.is_injection:
            return True
    return False


class RequestProxy:
    """Deep orchestrator for chat-completion Requests across privacy, vault, upstream, and audit."""

    def __init__(
        self,
        *,
        privacy_engine: PrivacyEngine,
        ephemeral_vault: EphemeralVault,
        upstream_client: UpstreamClient,
        audit_logger: AuditLogger,
        token_budget_store: TokenBudgetStore | None = None,
        prompt_injection_detector: PromptInjectionDetector | None = None,
        output_secret_detector: SecretDetector | None = None,
        privacy_timeout_seconds: float = 5.0,
        budget_timeout_seconds: float = 2.0,
        prompt_injection_timeout_seconds: float = 2.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._privacy_engine = privacy_engine
        self._vault = ephemeral_vault
        self._upstream = upstream_client
        self._audit_logger = audit_logger
        self._token_budget_store = token_budget_store
        self._prompt_injection_detector = prompt_injection_detector
        self._output_secret_detector = output_secret_detector or SecretDetector()
        self._privacy_timeout_seconds = privacy_timeout_seconds
        self._budget_timeout_seconds = budget_timeout_seconds
        self._prompt_injection_timeout_seconds = prompt_injection_timeout_seconds
        self._clock = clock or (lambda: datetime.now(UTC))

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

        async def _record_audit(
            outcome: AuditOutcome,
            *,
            mask: MaskResult | None = None,
            egress_secrets_redacted: int = 0,
            overhead_ms: int | None = None,
            usage: TokenUsage | None = None,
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
                    is_streaming=is_streaming,
                    outcome=outcome,
                    entity_counts=mask.entity_counts if mask is not None else {},
                    secrets_redacted=(
                        (mask.secrets_redacted if mask is not None else 0) + egress_secrets_redacted
                    ),
                    proxy_overhead_ms=recorded_overhead_ms,
                    total_latency_ms=total_latency_ms,
                    prompt_tokens=usage.prompt_tokens if usage is not None else None,
                    completion_tokens=usage.completion_tokens if usage is not None else None,
                ),
            )

        async def _handle_token_usage(
            usage: TokenUsage | None,
            *,
            log_missing: bool,
        ) -> None:
            if usage is None:
                if log_missing:
                    logger.warning(
                        "token_usage_missing request_id=%s tenant_id=%s is_streaming=%s",
                        active_request_id,
                        tenant.id,
                        is_streaming,
                    )
                return
            if self._token_budget_store is None or usage.total_tokens <= 0:
                return
            try:
                await asyncio.wait_for(
                    self._token_budget_store.increment_usage(
                        tenant.id,
                        usage.total_tokens,
                        now=self._clock(),
                    ),
                    timeout=self._budget_timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "token_budget_increment_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )

        if tenant.monthly_token_budget is not None and self._token_budget_store is not None:
            budget_now = self._clock()
            try:
                current_usage = await asyncio.wait_for(
                    self._token_budget_store.get_usage(tenant.id, now=budget_now),
                    timeout=self._budget_timeout_seconds,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "token_budget_check_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )
            else:
                if current_usage >= tenant.monthly_token_budget:
                    retry_after = seconds_until_next_utc_month(budget_now)
                    overhead_ms = _elapsed_ms(started)
                    await _record_audit("rate_limited", overhead_ms=overhead_ms)
                    return ProxyErrorOutcome(
                        status_code=429,
                        code="token_budget_exceeded",
                        message="Monthly token budget exceeded.",
                        overhead_ms=overhead_ms,
                        extra_headers={"Retry-After": str(retry_after)},
                    )

        if self._prompt_injection_detector is not None and isinstance(raw_messages, list):
            try:
                injection_detected = await asyncio.wait_for(
                    asyncio.to_thread(
                        _inspect_prompt_injection,
                        self._prompt_injection_detector,
                        raw_messages,
                    ),
                    timeout=self._prompt_injection_timeout_seconds,
                )
            except (TimeoutError, PromptInjectionUnavailableError, Exception) as exc:  # noqa: BLE001
                logger.warning(
                    "prompt_injection_failed request_id=%s tenant_id=%s error=%s",
                    active_request_id,
                    tenant.id,
                    type(exc).__name__,
                )
                overhead_ms = _elapsed_ms(started)
                await _record_audit("fail_closed", overhead_ms=overhead_ms)
                return ProxyErrorOutcome(
                    status_code=503,
                    code="privacy_engine_unavailable",
                    message=(
                        "Prompt injection inspection unavailable; request rejected (fail-closed)."
                    ),
                    overhead_ms=overhead_ms,
                )
            if injection_detected:
                logger.info(
                    "prompt_injection_blocked request_id=%s tenant_id=%s",
                    active_request_id,
                    tenant.id,
                )
                overhead_ms = _elapsed_ms(started)
                await _record_audit("blocked_injection", overhead_ms=overhead_ms)
                return ProxyErrorOutcome(
                    status_code=400,
                    code="prompt_injection_blocked",
                    message="Request rejected due to detected prompt injection.",
                    overhead_ms=overhead_ms,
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
            except (TimeoutError, PrivacyEngineUnavailableError, Exception) as exc:  # noqa: BLE001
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
            except Exception as exc:  # noqa: BLE001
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

        async def _handle_upstream_error(
            exc: UpstreamError,
            *,
            overhead_ms: int,
        ) -> ProxyErrorOutcome:
            logger.warning(
                "upstream_request_failed request_id=%s tenant_id=%s error=%s",
                active_request_id,
                tenant.id,
                type(exc).__name__,
            )
            await _record_audit(
                "upstream_error",
                mask=mask_result,
                overhead_ms=overhead_ms,
            )
            return ProxyErrorOutcome(
                status_code=502,
                code="upstream_error",
                message="Upstream Provider is unavailable or returned an error.",
                entities_masked=entities_masked,
                secrets_redacted=secrets_redacted,
                overhead_ms=overhead_ms,
            )

        try:
            if vault_used:
                try:
                    await self._vault.put(active_request_id, mask_result.mapping)
                except Exception as exc:  # noqa: BLE001
                    return await _fail_closed_vault(exc, overhead_ms=_elapsed_ms(started))

            ingress_overhead_seconds = max(0.0, time.perf_counter() - started)
            ingress_overhead_ms = int(ingress_overhead_seconds * 1000)

            if is_streaming:
                if sanitized_payload.get("stream_options") is None:
                    stream_payload: dict[str, Any] = {
                        **sanitized_payload,
                        "stream_options": {"include_usage": True},
                    }
                else:
                    stream_payload = sanitized_payload

                try:
                    upstream_result = await self._upstream.stream_chat_completions(stream_payload)
                except UpstreamError as exc:
                    return await _handle_upstream_error(exc, overhead_ms=ingress_overhead_ms)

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
                    except Exception as exc:  # noqa: BLE001
                        vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                        try:
                            await upstream_result.aclose()
                        except Exception as close_exc:  # noqa: BLE001
                            logger.warning(
                                "upstream_stream_close_failed request_id=%s tenant_id=%s error=%s",
                                active_request_id,
                                tenant.id,
                                type(close_exc).__name__,
                            )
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
                stream_completed = False
                stream_outcome: AuditOutcome = default_success_outcome
                captured_usage: TokenUsage | None = None
                egress_secrets_redacted = 0

                def _on_stream_usage(usage: TokenUsage) -> None:
                    nonlocal captured_usage
                    captured_usage = usage

                def _on_egress_secrets(count: int) -> None:
                    nonlocal egress_secrets_redacted
                    egress_secrets_redacted = count

                async def _cleanup_stream_resources() -> None:
                    nonlocal stream_cleaned, captured_usage
                    if stream_cleaned:
                        return
                    stream_cleaned = True
                    if not stream_completed:
                        captured_usage = None
                    try:
                        await upstream_result.aclose()
                    finally:
                        try:
                            await _cleanup_vault()
                        finally:
                            try:
                                await _handle_token_usage(captured_usage, log_missing=True)
                            finally:
                                final_outcome: AuditOutcome = (
                                    stream_outcome
                                    if stream_outcome == "upstream_error"
                                    else resolve_success_outcome(
                                        total_entities_masked=entities_masked,
                                        secrets_redacted=secrets_redacted + egress_secrets_redacted,
                                    )
                                )
                                await _record_audit(
                                    final_outcome,
                                    mask=mask_result,
                                    egress_secrets_redacted=egress_secrets_redacted,
                                    overhead_ms=stream_overhead_ms,
                                    usage=captured_usage,
                                )

                async def _event_stream() -> AsyncIterator[str]:
                    nonlocal stream_outcome, captured_usage, stream_completed
                    try:
                        async for event in rehydrate_sse_stream(
                            upstream_result.lines,
                            stored_mapping,
                            secret_detector=self._output_secret_detector,
                            on_usage=_on_stream_usage,
                            on_secrets_redacted=_on_egress_secrets,
                        ):
                            yield event
                        stream_completed = True
                    except Exception:
                        stream_outcome = "upstream_error"
                        captured_usage = None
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
                return await _handle_upstream_error(exc, overhead_ms=ingress_overhead_ms)

            is_upstream_error = upstream_response.status_code >= 400
            vault_get_seconds = 0.0
            stored_mapping = {}
            if vault_used:
                vault_get_started = time.perf_counter()
                try:
                    stored_mapping = await self._vault.get(active_request_id)
                except Exception as exc:  # noqa: BLE001
                    vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)
                    return await _fail_closed_vault(
                        exc,
                        overhead_ms=int((ingress_overhead_seconds + vault_get_seconds) * 1000),
                    )
                vault_get_seconds = max(0.0, time.perf_counter() - vault_get_started)

            if is_upstream_error:
                base_payload = upstream_response.payload
                non_stream_egress_secrets = 0
            else:
                redaction = redact_chat_completion_secrets(
                    upstream_response.payload,
                    secret_detector=self._output_secret_detector,
                )
                base_payload = redaction.payload
                non_stream_egress_secrets = redaction.secrets_redacted

            if vault_used:
                response_payload = rehydrate_chat_completion(
                    base_payload,
                    stored_mapping,
                )
            else:
                response_payload = base_payload

            total_overhead_ms = int((ingress_overhead_seconds + vault_get_seconds) * 1000)
            non_stream_outcome: AuditOutcome = (
                "upstream_error"
                if is_upstream_error
                else resolve_success_outcome(
                    total_entities_masked=entities_masked,
                    secrets_redacted=secrets_redacted + non_stream_egress_secrets,
                )
            )
            response_usage = (
                None if is_upstream_error else extract_token_usage(upstream_response.payload)
            )
            await _handle_token_usage(response_usage, log_missing=not is_upstream_error)
            await _record_audit(
                non_stream_outcome,
                mask=mask_result,
                egress_secrets_redacted=non_stream_egress_secrets,
                overhead_ms=total_overhead_ms,
                usage=response_usage,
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
