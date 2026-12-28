"""Live local infrastructure verification tests against Docker Compose Postgres & Redis.

Opt-in so default CI runs without Docker remain fast and self-contained:
    IRONVEIL_RUN_LIVE_INFRA_TESTS=1 uv run pytest tests/integration/test_live_infrastructure.py
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Mapping
from typing import Any

import asyncpg
import pytest
import redis.asyncio as redis
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import SecretStr

from create_tenant import create_tenant
from demo_cs_bank import (
    SYNTHETIC_HARD_NEGATIVE_ORDER_ID,
    SYNTHETIC_NIK_FEMALE,
    SYNTHETIC_NIK_MALE,
    SYNTHETIC_NPWP,
    SYNTHETIC_PHONE_LOCAL,
    SYNTHETIC_PHONE_PLUS62,
    SYNTHETIC_SECRET,
    run_demo,
)
from ironveil.app import create_app
from ironveil.config import Settings
from ironveil.ratelimit import BUDGET_TTL_SECONDS, RedisTokenBudgetStore, budget_key
from ironveil.vault import vault_key
from tests.integration.harness import SHARED_PRIVACY_ENGINE, EchoUpstream

SYNTHETIC_NIK = SYNTHETIC_NIK_MALE
SYNTHETIC_PHONE = SYNTHETIC_PHONE_LOCAL

pytestmark = pytest.mark.skipif(
    os.environ.get("IRONVEIL_RUN_LIVE_INFRA_TESTS") != "1",
    reason="Set IRONVEIL_RUN_LIVE_INFRA_TESTS=1 with Docker Compose Postgres & Redis running.",
)


def _make_live_echo_upstream(redis_url: str) -> tuple[EchoUpstream, list[list[str]]]:
    """Build an EchoUpstream that snapshots active live Redis vault keys on each Request."""
    observed_vault_keys: list[list[str]] = []

    async def _snapshot_active_vault_keys(_payload: Mapping[str, Any]) -> None:
        client = redis.from_url(redis_url, decode_responses=True)
        try:
            raw_keys = await client.keys("iv:vault:*")
            keys = [k.decode("utf-8") if isinstance(k, bytes) else str(k) for k in raw_keys]
            observed_vault_keys.append(keys)
        finally:
            await client.aclose()

    return EchoUpstream(on_request=_snapshot_active_vault_keys), observed_vault_keys


def _live_settings() -> Settings:
    database_url = os.environ.get(
        "DATABASE_URL",
        "postgresql://ironveil:ironveil@localhost:5432/ironveil",
    )
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    return Settings(
        database_url=SecretStr(database_url),
        redis_url=redis_url,
        readiness_timeout_seconds=3.0,
    )


async def test_live_readiness_and_ram_only_redis_config() -> None:
    cfg = _live_settings()
    upstream, _ = _make_live_echo_upstream(cfg.redis_url)
    app = create_app(
        settings=cfg,
        upstream_client=upstream,
        privacy_engine=SHARED_PRIVACY_ENGINE,
    )

    with TestClient(app) as client:
        resp = client.get("/ready")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ready",
        "checks": {"postgres": "ok", "redis": "ok", "privacy_engine": "ok"},
    }

    redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
    try:
        save_cfg = await redis_client.config_get("save")
        appendonly_cfg = await redis_client.config_get("appendonly")
    finally:
        await redis_client.aclose()

    assert save_cfg.get("save") == ""
    assert appendonly_cfg.get("appendonly") == "no"


async def _provision_live_tenant(
    cfg: Settings,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    prefix: str,
) -> str:
    monkeypatch.setenv("DATABASE_URL", cfg.database_url.get_secret_value())

    from ironveil.config import get_settings

    get_settings.cache_clear()
    try:
        await create_tenant(
            name=f"{prefix} {uuid.uuid4().hex[:8]}",
            strict_block_secrets=False,
            monthly_token_budget=None,
        )
    finally:
        get_settings.cache_clear()

    printed = capsys.readouterr().out
    match = re.search(r"SAVE THIS VIRTUAL KEY NOW[^\n]*\n\s+(iv_live_[A-Za-z0-9_-]+)", printed)
    assert match is not None, f"Expected Virtual Key in create_tenant output: {printed}"
    return match.group(1)


async def test_live_tenant_provisioning_audit_immutability_and_redis_vault_cleanup(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _live_settings()
    virtual_key = await _provision_live_tenant(
        cfg,
        capsys,
        monkeypatch,
        prefix="Live Infra Smoke",
    )

    upstream, observed_vault_keys = _make_live_echo_upstream(cfg.redis_url)
    app = create_app(
        settings=cfg,
        upstream_client=upstream,
        privacy_engine=SHARED_PRIVACY_ENGINE,
    )

    with TestClient(app) as client:
        # 1. Non-streaming Request with Personal Data + Secret
        non_stream_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {virtual_key}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"NIK {SYNTHETIC_NIK}, NPWP {SYNTHETIC_NPWP}, "
                            f"HP {SYNTHETIC_PHONE}, key {SYNTHETIC_SECRET}."
                        ),
                    }
                ],
            },
        )
        assert non_stream_resp.status_code == 200
        non_stream_req_id = non_stream_resp.headers["X-IronVeil-Request-Id"]
        non_stream_content = non_stream_resp.json()["choices"][0]["message"]["content"]
        assert SYNTHETIC_NIK in non_stream_content
        assert SYNTHETIC_NPWP in non_stream_content
        assert SYNTHETIC_PHONE in non_stream_content
        assert SYNTHETIC_SECRET not in non_stream_content
        assert "<REDACTED_SECRET_1>" in non_stream_content

        # 2. Streaming SSE Request with Personal Data
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {virtual_key}"},
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Verifikasi NIK {SYNTHETIC_NIK} dan HP {SYNTHETIC_PHONE}.",
                    }
                ],
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            stream_req_id = stream_resp.headers["X-IronVeil-Request-Id"]
            stream_body = "".join(stream_resp.iter_text())

        assert SYNTHETIC_NIK in stream_body
        assert SYNTHETIC_PHONE in stream_body
        assert "<IV_" not in stream_body

    # 3. Verify live Redis Ephemeral Vault keys existed in-flight and were deleted immediately
    assert len(observed_vault_keys) == 2
    assert vault_key(non_stream_req_id) in observed_vault_keys[0]
    assert vault_key(stream_req_id) in observed_vault_keys[1]

    redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
    try:
        assert await redis_client.exists(vault_key(non_stream_req_id)) == 0
        assert await redis_client.exists(vault_key(stream_req_id)) == 0
    finally:
        await redis_client.aclose()

    # 4. Verify live Postgres audit_logs records non-Personal Data rows & blocks UPDATE/DELETE
    conn = await asyncpg.connect(dsn=cfg.database_url.get_secret_value())
    try:
        non_stream_row = await conn.fetchrow(
            "SELECT * FROM audit_logs WHERE request_id = $1",
            uuid.UUID(non_stream_req_id),
        )
        stream_row = await conn.fetchrow(
            "SELECT * FROM audit_logs WHERE request_id = $1",
            uuid.UUID(stream_req_id),
        )
        assert non_stream_row is not None
        assert stream_row is not None

        assert non_stream_row["outcome"] == "masked"
        assert non_stream_row["is_streaming"] is False
        assert non_stream_row["secrets_redacted"] == 1
        entity_counts = json.loads(non_stream_row["entity_counts"])
        assert entity_counts.get("NIK") == 1
        assert entity_counts.get("NPWP") == 1
        assert entity_counts.get("PHONE") == 1

        assert stream_row["outcome"] == "masked"
        assert stream_row["is_streaming"] is True

        # Ensure zero raw Personal Data or Secret values exist in audit_logs rows
        serialized_rows = f"{dict(non_stream_row)} {dict(stream_row)}"
        for forbidden in (SYNTHETIC_NIK, SYNTHETIC_NPWP, SYNTHETIC_PHONE, SYNTHETIC_SECRET):
            assert forbidden not in serialized_rows

        # Confirm append-only trigger rejects UPDATE and DELETE
        with pytest.raises(asyncpg.RaiseError, match="append-only"):
            await conn.execute(
                "UPDATE audit_logs SET outcome = 'allowed' WHERE request_id = $1",
                uuid.UUID(non_stream_req_id),
            )

        with pytest.raises(asyncpg.RaiseError, match="append-only"):
            await conn.execute(
                "DELETE FROM audit_logs WHERE request_id = $1",
                uuid.UUID(non_stream_req_id),
            )
    finally:
        await conn.close()


async def test_live_openai_sdk_cs_bank_demo_end_to_end(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _live_settings()
    virtual_key = await _provision_live_tenant(
        cfg,
        capsys,
        monkeypatch,
        prefix="Live CS Bank Demo",
    )

    upstream, observed_vault_keys = _make_live_echo_upstream(cfg.redis_url)
    app = create_app(
        settings=cfg,
        upstream_client=upstream,
        privacy_engine=SHARED_PRIVACY_ENGINE,
    )

    with TestClient(app, base_url="http://ironveil.test") as http_client:
        sdk_client = OpenAI(
            base_url="http://ironveil.test/v1",
            api_key=virtual_key,
            http_client=http_client,
        )
        results = run_demo(sdk_client, model="gpt-4o-mini")

    assert len(results) == 3
    non_stream, streaming, secret_redaction = results

    assert non_stream.entities_masked >= 3
    assert SYNTHETIC_NIK_MALE in non_stream.content
    assert SYNTHETIC_NPWP in non_stream.content
    assert SYNTHETIC_PHONE_LOCAL in non_stream.content
    assert SYNTHETIC_HARD_NEGATIVE_ORDER_ID in non_stream.content
    assert "<IV_" not in non_stream.content

    assert streaming.is_streaming is True
    assert streaming.entities_masked >= 2
    assert SYNTHETIC_NIK_FEMALE in streaming.content
    assert SYNTHETIC_PHONE_PLUS62 in streaming.content
    assert "<IV_" not in streaming.content

    assert secret_redaction.entities_masked >= 1
    assert secret_redaction.secrets_redacted == 1
    assert SYNTHETIC_NIK_MALE in secret_redaction.content
    assert SYNTHETIC_SECRET not in secret_redaction.content
    assert "<REDACTED_SECRET_1>" in secret_redaction.content

    # All 3 demo requests must have used live Redis vault in-flight and cleaned up afterward
    assert len(observed_vault_keys) == 3
    redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
    try:
        for idx, res in enumerate(results):
            assert vault_key(res.request_id) in observed_vault_keys[idx]
            assert await redis_client.exists(vault_key(res.request_id)) == 0
    finally:
        await redis_client.aclose()

    # All 3 demo requests must have non-Personal Data audit_logs rows in live Postgres
    conn = await asyncpg.connect(dsn=cfg.database_url.get_secret_value())
    try:
        for res in results:
            row = await conn.fetchrow(
                "SELECT * FROM audit_logs WHERE request_id = $1",
                uuid.UUID(res.request_id),
            )
            assert row is not None
            assert row["outcome"] == "masked"
            assert row["is_streaming"] is res.is_streaming
            serialized = str(dict(row))
            for forbidden in (
                SYNTHETIC_NIK_MALE,
                SYNTHETIC_NIK_FEMALE,
                SYNTHETIC_NPWP,
                SYNTHETIC_PHONE_LOCAL,
                SYNTHETIC_PHONE_PLUS62,
                SYNTHETIC_SECRET,
            ):
                assert forbidden not in serialized
    finally:
        await conn.close()


async def test_live_redis_token_budget_incrby_and_35_day_ttl() -> None:
    cfg = _live_settings()
    redis_client = redis.from_url(cfg.redis_url, decode_responses=True)
    tenant_id = uuid.uuid4()
    key = budget_key(tenant_id)
    try:
        store = RedisTokenBudgetStore(redis_client)
        assert await store.get_usage(tenant_id) == 0
        assert await store.increment_usage(tenant_id, 125) == 125
        assert await store.increment_usage(tenant_id, 75) == 200
        assert await store.get_usage(tenant_id) == 200

        ttl = await redis_client.ttl(key)
        assert BUDGET_TTL_SECONDS - 60 <= ttl <= BUDGET_TTL_SECONDS
    finally:
        await redis_client.delete(key)
        await redis_client.aclose()
