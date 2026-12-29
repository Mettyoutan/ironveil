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
from ironveil.audit import AuditLogger, PostgresAuditLogger
from ironveil.auth import PostgresTenantRepository, TenantAuthenticator, TenantRepository
from ironveil.config import Settings, get_settings
from ironveil.guardrails import OnnxPromptInjectionDetector, PromptInjectionDetector
from ironveil.inspector import (
    InspectorErrorOutcome,
    InspectorService,
    render_inspector_html,
)
from ironveil.privacy import (
    DefaultPrivacyEngine,
    PrivacyEngine,
    build_neural_ner_detector,
)
from ironveil.proxy import ProxyErrorOutcome, ProxyStreamOutcome, RequestProxy
from ironveil.ratelimit import RedisTokenBudgetStore, TokenBudgetStore
from ironveil.upstream import OpenAICompatibleUpstream, UpstreamClient
from ironveil.vault import EphemeralVault, RedisVault

logger = logging.getLogger("ironveil")

ReadinessCheck = Callable[[], Awaitable[bool]]


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _warn_disabled_production_protections(cfg: Settings) -> None:
    if cfg.app_env.strip().lower() != "production":
        return

    disabled: list[str] = []
    if not cfg.ner_onnx_enabled:
        disabled.append("ner_onnx")
    if not cfg.prompt_injection_enabled:
        disabled.append("prompt_injection")

    if disabled:
        logger.warning(
            "production_neural_protections_disabled app_env=%s disabled=%s "
            "ner_onnx_enabled=%s prompt_injection_enabled=%s",
            cfg.app_env,
            ",".join(disabled),
            cfg.ner_onnx_enabled,
            cfg.prompt_injection_enabled,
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
    token_budget_store: TokenBudgetStore | None = None,
    prompt_injection_detector: PromptInjectionDetector | None = None,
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
        _warn_disabled_production_protections(cfg)

        pg_pool: asyncpg.Pool | None = None
        redis_client: redis.Redis | None = None
        created_upstream: UpstreamClient | None = None
        created_privacy_engine: DefaultPrivacyEngine | None = None

        if privacy_engine is not None:
            active_privacy_engine = privacy_engine
        elif cfg.ner_onnx_enabled:
            neural_detector = await asyncio.to_thread(
                build_neural_ner_detector,
                backend=cfg.ner_onnx_backend,
                model_id=cfg.ner_onnx_model_id,
                model_path=cfg.ner_onnx_model_path,
                threshold=cfg.ner_onnx_threshold,
            )
            created_privacy_engine = DefaultPrivacyEngine(neural_detector=neural_detector)
            active_privacy_engine = created_privacy_engine
        else:
            created_privacy_engine = DefaultPrivacyEngine()
            active_privacy_engine = created_privacy_engine
        instance.state.privacy_engine = active_privacy_engine

        active_prompt_injection_detector: PromptInjectionDetector | None
        if prompt_injection_detector is not None:
            active_prompt_injection_detector = prompt_injection_detector
        elif cfg.prompt_injection_enabled:
            active_prompt_injection_detector = await asyncio.to_thread(
                OnnxPromptInjectionDetector,
                model_id=cfg.prompt_injection_model_id,
                model_path=cfg.prompt_injection_model_path,
                threshold=cfg.prompt_injection_threshold,
            )
        else:
            active_prompt_injection_detector = None
        instance.state.prompt_injection_detector = active_prompt_injection_detector

        async def check_privacy_engine() -> bool:
            return await asyncio.to_thread(active_privacy_engine.is_ready)

        check_prompt_injection: ReadinessCheck | None = None
        if active_prompt_injection_detector is not None:
            detector_for_ready = active_prompt_injection_detector

            async def _check_prompt_injection() -> bool:
                return await asyncio.to_thread(detector_for_ready.is_ready)

            check_prompt_injection = _check_prompt_injection

        if readiness_checks is not None:
            checks = dict(readiness_checks)
            checks.setdefault("privacy_engine", check_privacy_engine)
            if check_prompt_injection is not None:
                checks.setdefault("prompt_injection", check_prompt_injection)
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
            except Exception as exc:  # noqa: BLE001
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

            default_checks: dict[str, ReadinessCheck] = {
                "postgres": check_postgres,
                "redis": check_redis,
                "privacy_engine": check_privacy_engine,
            }
            if check_prompt_injection is not None:
                default_checks["prompt_injection"] = check_prompt_injection
            instance.state.readiness_checks = default_checks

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
        instance.state.token_budget_store = (
            token_budget_store
            if token_budget_store is not None
            else RedisTokenBudgetStore(redis_client)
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

        instance.state.request_proxy = RequestProxy(
            privacy_engine=active_privacy_engine,
            ephemeral_vault=instance.state.ephemeral_vault,
            upstream_client=instance.state.upstream_client,
            audit_logger=instance.state.audit_logger,
            token_budget_store=instance.state.token_budget_store,
            prompt_injection_detector=active_prompt_injection_detector,
            privacy_timeout_seconds=cfg.privacy_timeout_seconds,
            budget_timeout_seconds=cfg.budget_timeout_seconds,
            prompt_injection_timeout_seconds=cfg.prompt_injection_timeout_seconds,
        )
        instance.state.inspector_service = InspectorService(
            privacy_engine=active_privacy_engine,
            privacy_timeout_seconds=cfg.privacy_timeout_seconds,
        )

        try:
            yield
        finally:
            if created_privacy_engine is not None:
                await asyncio.to_thread(created_privacy_engine.close)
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
            except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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

        request_proxy: RequestProxy = app.state.request_proxy
        outcome = await request_proxy.execute(
            tenant=tenant,
            payload=payload,
            request_id=request_id,
            started_at=request.state.started_at,
        )
        request.state.overhead_ms = outcome.overhead_ms
        privacy_headers = _privacy_headers(
            entities_masked=outcome.entities_masked,
            secrets_redacted=outcome.secrets_redacted,
        )

        if isinstance(outcome, ProxyErrorOutcome):
            return _error_response(
                status_code=outcome.status_code,
                code=outcome.code,
                message=outcome.message,
                headers={**privacy_headers, **outcome.extra_headers},
            )

        if isinstance(outcome, ProxyStreamOutcome):
            return StreamingResponse(
                outcome.events,
                status_code=outcome.status_code,
                media_type="text/event-stream",
                headers={**privacy_headers, "Cache-Control": "no-cache"},
                background=BackgroundTask(outcome.cleanup),
            )

        return JSONResponse(
            status_code=outcome.status_code,
            content=outcome.payload,
            headers=privacy_headers,
        )

    if cfg.inspector_enabled:
        inspector_html = render_inspector_html()

        @app.get("/inspector", response_class=HTMLResponse)
        async def inspector_ui() -> HTMLResponse:
            """Serve the dev/demo-only Live Redaction Inspector HTML UI."""
            return HTMLResponse(content=inspector_html, status_code=200)

        @app.post("/inspector/inspect")
        async def inspector_inspect(request: Request) -> Response:
            """Inspect text via PrivacyEngine with zero upstream/vault/audit side effects."""
            try:
                payload = await request.json()
            except ValueError:
                return _error_response(
                    status_code=400,
                    code="invalid_request_error",
                    message="Request body must be valid JSON.",
                )

            inspector_service: InspectorService = app.state.inspector_service
            outcome = await inspector_service.inspect(
                payload,
                request_id=request.state.request_id,
            )
            if isinstance(outcome, InspectorErrorOutcome):
                return _error_response(
                    status_code=outcome.status_code,
                    code=outcome.code,
                    message=outcome.message,
                )
            return JSONResponse(status_code=outcome.status_code, content=outcome.payload)

    return app


app = create_app()
