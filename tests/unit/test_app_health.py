"""Unit tests for /health and /ready endpoints."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from ironveil import __version__
from ironveil.app import create_app
from ironveil.config import Settings


def _make_settings() -> Settings:
    return Settings(readiness_timeout_seconds=0.1)


def test_health_returns_ok() -> None:
    app = create_app(settings=_make_settings(), readiness_checks={})
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_ready_returns_200_when_all_dependencies_ok() -> None:
    async def ok() -> bool:
        return True

    app = create_app(
        settings=_make_settings(),
        readiness_checks={"postgres": ok, "redis": ok},
    )
    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "ok"},
    }


def test_ready_returns_503_when_dependency_fails_or_times_out() -> None:
    async def ok() -> bool:
        return True

    async def boom() -> bool:
        raise RuntimeError("connection refused")

    async def slow() -> bool:
        await asyncio.sleep(1.0)
        return True

    app = create_app(
        settings=_make_settings(),
        readiness_checks={"postgres": boom, "redis": slow, "extra": ok},
    )
    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "checks": {
            "postgres": "unavailable",
            "redis": "unavailable",
            "extra": "ok",
            "privacy_engine": "ok",
        },
    }
