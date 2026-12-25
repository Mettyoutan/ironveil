"""FastAPI composition root for IronVeil."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
import redis.asyncio as redis
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ironveil import __version__
from ironveil.config import Settings, get_settings

logger = logging.getLogger("ironveil")

ReadinessCheck = Callable[[], Awaitable[bool]]


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    readiness_checks: dict[str, ReadinessCheck] | None = None,
) -> FastAPI:
    """Create and configure the IronVeil FastAPI application.

    Parameters
    ----------
    settings:
        Optional explicit settings (useful for tests).
    readiness_checks:
        Optional mapping of component name -> async health probe returning bool.
        When omitted, real PostgreSQL and Redis probes are initialized in lifespan.
    """
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(instance: FastAPI) -> AsyncIterator[None]:
        if readiness_checks is not None:
            instance.state.readiness_checks = readiness_checks
            yield
            return

        pg_pool: asyncpg.Pool | None = None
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
        }

        try:
            yield
        finally:
            await redis_client.aclose()
            if pg_pool is not None:
                await asyncio.wait_for(pg_pool.close(), timeout=5.0)

    app = FastAPI(
        title="IronVeil",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg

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

    return app


app = create_app()
