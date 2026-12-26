"""FastAPI composition root for IronVeil."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
import redis.asyncio as redis
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ironveil import __version__
from ironveil.audit import (
    AuditLogger,
    AuditOutcome,
    AuditRecord,
    PostgresAuditLogger,
    emit_audit_record,
    normalize_model_name,
    resolve_success_outcome,
)
from ironveil.auth import PostgresTenantRepository, TenantAuthenticator, TenantRepository
from ironveil.config import Settings, get_settings
from ironveil.inspector import (
    InspectorValidationError,
    build_inspect_response,
    parse_inspect_request,
    render_inspector_html,
)
from ironveil.privacy import (
    DefaultPrivacyEngine,
    GlinerOnnxDetector,
    MaskResult,
    PrivacyEngine,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    rehydrate_chat_completion,
)
from ironveil.streaming import rehydrate_sse_stream
from ironveil.upstream import (
    OpenAICompatibleUpstream,
    UpstreamClient,
    UpstreamError,
    UpstreamResponse,
)
from ironveil.vault import EphemeralVault, RedisVault, VaultError

logger = logging.getLogger("ironveil")

ReadinessCheck = Callable[[], Awaitable[bool]]


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _privacy_headers(
    entities_masked: int = 0,
    secrets_redacted: int = 0,
) -> dict[str, str]:
    return {
        "X-IronVeil-Entities-Masked": str(max(0, entities_masked)),
        "X-IronVeil-Secrets-Redacted": str(max(0, secrets_redacted)),
    }


def _error_response(
    status_code: int,
    code: str,
    message: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": "ironveil_error",
                "param": None,
                "code": code,
            }
        },
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    readiness_checks: dict[str, ReadinessCheck] | None = None,
    tenant_repository: TenantRepository | None = None,
    upstream_client: UpstreamClient | None = None,
    ephemeral_vault: EphemeralVault | None = None,
    privacy_engine: PrivacyEngine | None = None,
    audit_logger: AuditLogger | None = None,
) -> FastAPI:
    """Create and configure the IronVeil FastAPI application.

    Parameters
    ----------
    settings:
        Optional explicit settings (useful for tests).
    readiness_checks:
        Optional mapping of component name -> async health probe returning bool.
        When omitted, real PostgreSQL and Redis probes are initialized in lifespan.
    tenant_repository:
        Optional TenantRepository adapter (defaults to PostgreSQL in lifespan).
    upstream_client:
        Optional UpstreamClient adapter (defaults to OpenAICompatibleUpstream in lifespan).
    ephemeral_vault:
        Optional EphemeralVault adapter (defaults to RedisVault in lifespan).
    privacy_engine:
        Optional PrivacyEngine adapter (defaults to DefaultPrivacyEngine in lifespan).
    audit_logger:
        Optional AuditLogger adapter (defaults to PostgresAuditLogger in lifespan).
    """
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(instance: FastAPI) -> AsyncIterator[None]:
        pg_pool: asyncpg.Pool | None = None
        redis_client: redis.Redis | None = None
        created_upstream: UpstreamClient | None = None

        if privacy_engine is not None:
            active_privacy_engine = privacy_engine
        elif cfg.ner_onnx_enabled:
            neural_detector = await asyncio.to_thread(
                GlinerOnnxDetector,
                model_id=cfg.ner_onnx_model_id,
                model_path=cfg.ner_onnx_model_path,
                threshold=cfg.ner_onnx_threshold,
            )
            active_privacy_engine = DefaultPrivacyEngine(neural_detector=neural_detector)
        else:
            active_privacy_engine = DefaultPrivacyEngine()
        instance.state.privacy_engine = active_privacy_engine

        async def check_privacy_engine() -> bool:
            return await asyncio.to_thread(active_privacy_engine.is_ready)

        if readiness_checks is not None:
            checks = dict(readiness_checks)
            checks.setdefault("privacy_engine", check_privacy_engine)
            instance.state.readiness_checks = checks
        else:
            redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
            try:
                pg_pool = await asyncpg.create_pool(
                    dsn=cfg.database_url.get_secret_value(),
                    min_size=1,
                    max_size=10,
                    command_timeout=cfg.readiness_timeout_seconds,
                    timeout=cfg.readiness_timeout_seconds,
                )
            except Exception as exc:
                logger.warning("postgres pool unavailable at startup: %s", type(exc).__name__)

            instance.state.pg_pool = pg_pool
            instance.state.redis_client = redis_client

            async def check_postgres() -> bool:
                if pg_pool is None:
                    return False
                async with pg_pool.acquire() as conn:
                    result = await conn.fetchval("SELECT 1")
                    return result == 1

            async def check_redis() -> bool:
                return bool(await redis_client.ping())

            instance.state.readiness_checks = {
                "postgres": check_postgres,
                "redis": check_redis,
                "privacy_engine": check_privacy_engine,
            }

        repo = (
            tenant_repository
            if tenant_repository is not None
            else PostgresTenantRepository(pg_pool)
        )
        instance.state.tenant_repository = repo
        instance.state.authenticator = TenantAuthenticator(repo)
        instance.state.ephemeral_vault = (
            ephemeral_vault
            if ephemeral_vault is not None
            else RedisVault(redis_client, default_ttl_seconds=cfg.vault_ttl_seconds)
        )
        instance.state.audit_logger = (
            audit_logger if audit_logger is not None else PostgresAuditLogger(pg_pool)
        )

        if upstream_client is not None:
            instance.state.upstream_client = upstream_client
        else:
            created_upstream = OpenAICompatibleUpstream(
                base_url=cfg.upstream_base_url,
                api_key=cfg.upstream_api_key.get_secret_value(),
                timeout_seconds=cfg.upstream_timeout_seconds,
            )
            instance.state.upstream_client = created_upstream

        try:
            yield
        finally:
            if created_upstream is not None:
                await created_upstream.aclose()
            if redis_client is not None:
                await redis_client.aclose()
            if pg_pool is not None:
                await asyncio.wait_for(pg_pool.close(), timeout=5.0)

    app = FastAPI(
        title="IronVeil",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg

    @app.middleware("http")
    async def attach_observability_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = str(uuid.uuid4())
        started_at = time.perf_counter()
        request.state.request_id = request_id
        request.state.started_at = started_at
        request.state.overhead_ms = None

        response = await call_next(request)
        overhead_ms = (
            request.state.overhead_ms
            if request.state.overhead_ms is not None
            else int((time.perf_counter() - started_at) * 1000)
        )
        response.headers["X-IronVeil-Request-Id"] = request_id
        response.headers["X-IronVeil-Overhead-Ms"] = str(max(0, overhead_ms))
        return response

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe: confirms the API process is running."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        """Readiness probe: confirms dependencies (Postgres & Redis) respond."""
        checks: dict[str, ReadinessCheck] = app.state.readiness_checks
        details: dict[str, str] = {}
        all_ok = True

        for name, probe in checks.items():
            try:
                ok = await asyncio.wait_for(probe(), timeout=cfg.readiness_timeout_seconds)
            except Exception as exc:
                logger.warning(
                    "readiness probe failed component=%s error=%s",
                    name,
                    type(exc).__name__,
                )
                ok = False
            details[name] = "ok" if ok else "unavailable"
            if not ok:
                all_ok = False

        status_code = 200 if all_ok else 503
        body: dict[str, Any] = {
            "status": "ready" if all_ok else "not_ready",
            "checks": details,
        }
        return JSONResponse(status_code=status_code, content=body)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response:
        """OpenAI-compatible chat completions proxy (non-streaming and SSE streaming)."""
        request_id: str = request.state.request_id
        privacy_headers = _privacy_headers()

        authenticator: TenantAuthenticator = app.state.authenticator
        try:
            tenant = await authenticator.authenticate(authorization)
        except Exception as exc:
            logger.warning(
                "tenant_auth_store_error request_id=%s error=%s",
                request_id,
                type(exc).__name__,
            )
            return _error_response(
                status_code=503,
                code="service_unavailable",
                message="Authentication store is temporarily unavailable.",
                headers=privacy_headers,
            )

        if tenant is None:
            return _error_response(
                status_code=401,
                code="invalid_api_key",
                message="Invalid or inactive Virtual Key.",
                headers=privacy_headers,
            )

        try:
            payload = await request.json()
        except ValueError:
            return _error_response(
                status_code=400,
                code="invalid_request_error",
                message="Request body must be valid JSON.",
                headers=privacy_headers,
            )

        if not isinstance(payload, dict):
            return _error_response(
                status_code=400,
                code="invalid_request_error",
                message="Request body must be a JSON object.",
                headers=privacy_headers,
            )

        raw_stream = payload.get("stream", False)
        if not isinstance(raw_stream, bool):
            return _error_response(
                status_code=400,
                code="invalid_request_error",
                message="Field 'stream' must be a boolean.",
                headers=privacy_headers,
            )
        is_streaming = raw_stream

        raw_messages = payload.get("messages")
        if raw_messages is not None and not isinstance(raw_messages, list):
            return _error_response(
                status_code=400,
                code="invalid_request_error",
                message="Field 'messages' must be a JSON array.",
                headers=privacy_headers,
            )

        requested_model = normalize_model_name(payload.get("model"))
        routed_model = requested_model
        request_uuid = uuid.UUID(request_id)
        started_at: float = request.state.started_at
        audit_logger_instance: AuditLogger = app.state.audit_logger

        async def _record_audit(
            outcome: AuditOutcome,
            *,
            mask: MaskResult | None = None,
        ) -> None:
            total_latency_ms = max(0, int((time.perf_counter() - started_at) * 1000))
            overhead_ms = (
                max(0, request.state.overhead_ms)
                if request.state.overhead_ms is not None
                else total_latency_ms
            )
            await emit_audit_record(
                audit_logger_instance,
                AuditRecord(
                    request_id=request_uuid,
                    tenant_id=tenant.id,
                    requested_model=requested_model,
                    routed_model=routed_model,
                    is_streaming=is_streaming,
                    outcome=outcome,
                    entity_counts=mask.entity_counts if mask is not None else {},
                    secrets_redacted=mask.secrets_redacted if mask is not None else 0,
                    proxy_overhead_ms=overhead_ms,
                    total_latency_ms=total_latency_ms,
                ),
            )

        engine: PrivacyEngine = app.state.privacy_engine
        if isinstance(raw_messages, list):
            try:
                mask_result = await asyncio.wait_for(
                    asyncio.to_thread(
                        engine.mask_messages,
                        raw_messages,
                        strict_block_secrets=tenant.strict_block_secrets,
                    ),
                    timeout=cfg.privacy_timeout_seconds,
                )
            except SecretBlockedError as exc:
                logger.info(
                    "secret_blocked request_id=%s tenant_id=%s",
                    request_id,
                    tenant.id,
                )
                await _record_audit(
                    "blocked_secret",
                    mask=MaskResult(
                        messages=[],
                        entity_counts=exc.entity_counts,
                        secrets_redacted=exc.secrets_detected,
                    ),
                )
                return _error_response(
                    status_code=400,
                    code="secret_blocked",
                    message=str(exc),
                    headers=privacy_headers,
                )
            except (TimeoutError, PrivacyEngineUnavailableError, Exception) as exc:
                logger.warning(
                    "privacy_engine_failed request_id=%s tenant_id=%s error=%s",
                    request_id,
                    tenant.id,
                    type(exc).__name__,
                )
                await _record_audit("fail_closed")
                return _error_response(
                    status_code=503,
                    code="privacy_engine_unavailable",
                    message="Privacy inspection unavailable; request rejected (fail-closed).",
                    headers=privacy_headers,
                )
            sanitized_payload: dict[str, Any] = {**payload, "messages": mask_result.messages}
        else:
            mask_result = MaskResult(messages=[])
            sanitized_payload = payload

        privacy_headers = _privacy_headers(
            entities_masked=mask_result.total_entities_masked,
            secrets_redacted=mask_result.secrets_redacted,
        )
        default_success_outcome = resolve_success_outcome(
            total_entities_masked=mask_result.total_entities_masked,
            secrets_redacted=mask_result.secrets_redacted,
        )

        vault: EphemeralVault = app.state.ephemeral_vault
        upstream: UpstreamClient = app.state.upstream_client
        vault_used = bool(mask_result.mapping)
        cleanup_delegated = False

        async def _cleanup_vault() -> None:
            if not vault_used:
                return
            try:
                await vault.delete(request_id)
            except Exception as exc:
                logger.warning(
                    "ephemeral_vault_cleanup_failed request_id=%s tenant_id=%s error=%s",
                    request_id,
                    tenant.id,
                    type(exc).__name__,
                )

        async def _vault_op[T](op: Awaitable[T], action: str) -> T:
            try:
                return await op
            except VaultError:
                raise
            except Exception as exc:
                raise VaultError(f"Unexpected vault {action} error: {type(exc).__name__}") from exc

        try:
            if vault_used:
                await _vault_op(
                    vault.put(
                        request_id,
                        mask_result.mapping,
                        ttl_seconds=cfg.vault_ttl_seconds,
                    ),
                    "write",
                )

            request.state.overhead_ms = max(0, int((time.perf_counter() - started_at) * 1000))

            if is_streaming:
                upstream_result = await upstream.stream_chat_completions(sanitized_payload)
                if isinstance(upstream_result, UpstreamResponse):
                    await _record_audit("upstream_error", mask=mask_result)
                    return JSONResponse(
                        status_code=upstream_result.status_code,
                        content=upstream_result.payload,
                        headers=privacy_headers,
                    )

                try:
                    vault_get_started = time.perf_counter()
                    stored_mapping = (
                        await _vault_op(vault.get(request_id), "read") if vault_used else {}
                    )
                    if vault_used:
                        request.state.overhead_ms += int(
                            (time.perf_counter() - vault_get_started) * 1000
                        )
                except BaseException:
                    await upstream_result.aclose()
                    raise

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
                            await _record_audit(stream_outcome, mask=mask_result)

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
                return StreamingResponse(
                    _event_stream(),
                    status_code=upstream_result.status_code,
                    media_type="text/event-stream",
                    headers={**privacy_headers, "Cache-Control": "no-cache"},
                    background=BackgroundTask(_cleanup_stream_resources),
                )

            upstream_response = await upstream.chat_completions(sanitized_payload)

            if vault_used:
                stored_mapping = await _vault_op(vault.get(request_id), "read")
                response_payload = rehydrate_chat_completion(
                    upstream_response.payload,
                    stored_mapping,
                )
            else:
                response_payload = upstream_response.payload

            non_stream_outcome: AuditOutcome = (
                "upstream_error"
                if upstream_response.status_code >= 400
                else default_success_outcome
            )
            await _record_audit(non_stream_outcome, mask=mask_result)
            return JSONResponse(
                status_code=upstream_response.status_code,
                content=response_payload,
                headers=privacy_headers,
            )
        except UpstreamError as exc:
            logger.warning(
                "upstream_request_failed request_id=%s tenant_id=%s error=%s",
                request_id,
                tenant.id,
                type(exc).__name__,
            )
            await _record_audit("upstream_error", mask=mask_result)
            return _error_response(
                status_code=502,
                code="upstream_error",
                message="Upstream Provider is unavailable or returned an error.",
                headers=privacy_headers,
            )
        except VaultError as exc:
            logger.warning(
                "ephemeral_vault_failed request_id=%s tenant_id=%s error=%s",
                request_id,
                tenant.id,
                type(exc).__name__,
            )
            await _record_audit("fail_closed", mask=mask_result)
            return _error_response(
                status_code=503,
                code="privacy_engine_unavailable",
                message="Privacy inspection unavailable; request rejected (fail-closed).",
                headers=privacy_headers,
            )
        finally:
            if not cleanup_delegated:
                await _cleanup_vault()

    if cfg.inspector_enabled:
        inspector_html = render_inspector_html()

        @app.get("/inspector", response_class=HTMLResponse)
        async def inspector_ui() -> HTMLResponse:
            """Serve the dev/demo-only Live Redaction Inspector HTML UI."""
            return HTMLResponse(content=inspector_html, status_code=200)

        @app.post("/inspector/inspect")
        async def inspector_inspect(request: Request) -> Response:
            """Inspect text via PrivacyEngine with zero upstream/vault/audit side effects."""
            request_id: str = request.state.request_id
            try:
                payload = await request.json()
            except ValueError:
                return _error_response(
                    status_code=400,
                    code="invalid_request_error",
                    message="Request body must be valid JSON.",
                )

            try:
                inspect_req = parse_inspect_request(payload)
            except InspectorValidationError as exc:
                return _error_response(
                    status_code=400,
                    code="invalid_request_error",
                    message=str(exc),
                )

            engine: PrivacyEngine = app.state.privacy_engine
            inspect_started = time.perf_counter()
            try:
                mask_result = await asyncio.wait_for(
                    asyncio.to_thread(
                        engine.mask_messages,
                        [{"role": "user", "content": inspect_req.text}],
                        strict_block_secrets=inspect_req.strict_block_secrets,
                    ),
                    timeout=cfg.privacy_timeout_seconds,
                )
            except SecretBlockedError as exc:
                logger.info("inspector_secret_blocked request_id=%s", request_id)
                return _error_response(
                    status_code=400,
                    code="secret_blocked",
                    message=str(exc),
                )
            except (TimeoutError, PrivacyEngineUnavailableError, Exception) as exc:
                logger.warning(
                    "inspector_privacy_engine_failed request_id=%s error=%s",
                    request_id,
                    type(exc).__name__,
                )
                return _error_response(
                    status_code=503,
                    code="privacy_engine_unavailable",
                    message="Privacy inspection unavailable; request rejected (fail-closed).",
                )

            inspection_ms = (time.perf_counter() - inspect_started) * 1000
            return JSONResponse(
                status_code=200,
                content=build_inspect_response(mask_result, inspection_ms=inspection_ms),
            )

    return app


app = create_app()
