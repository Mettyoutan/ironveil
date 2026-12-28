"""Unit tests for Token Usage extraction and TokenBudgetStore (ADR-0008)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest

from ironveil.ratelimit import (
    BUDGET_TTL_SECONDS,
    InMemoryTokenBudgetStore,
    RedisTokenBudgetStore,
    TokenBudgetError,
    TokenUsage,
    budget_key,
    extract_token_usage,
    seconds_until_next_utc_month,
)


def test_budget_key_formats_utc_year_month() -> None:
    tenant_id = uuid.UUID("11111111-2222-3333-4444-555555555555")
    # 2026-03-01 01:30+07:00 is 2026-02-28 18:30 UTC
    wib = timezone(timedelta(hours=7))
    now_wib = datetime(2026, 3, 1, 1, 30, 0, tzinfo=wib)

    assert budget_key(tenant_id, now=now_wib) == (
        "iv:budget:11111111-2222-3333-4444-555555555555:2026-02"
    )


@pytest.mark.parametrize(
    ("now", "expected_seconds"),
    [
        # Start of a 31-day month (Jan 2026 -> Feb 2026)
        (datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC), 31 * 86400),
        # Non-leap February (28 days)
        (datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC), 28 * 86400),
        # Leap February (29 days)
        (datetime(2024, 2, 1, 0, 0, 0, tzinfo=UTC), 29 * 86400),
        # Year rollover: Dec 31 23:59:59 UTC -> Jan 1 00:00:00 UTC (1 second)
        (datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC), 1),
        # Fractional second before boundary rounds up to at least 1 second
        (datetime(2026, 12, 31, 23, 59, 59, 500_000, tzinfo=UTC), 1),
        # Non-UTC timezone converted to UTC before computing boundary
        (
            datetime(2026, 5, 1, 6, 59, 0, tzinfo=timezone(timedelta(hours=7))),
            60,
        ),
    ],
)
def test_seconds_until_next_utc_month(now: datetime, expected_seconds: int) -> None:
    assert seconds_until_next_utc_month(now) == expected_seconds


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165}},
            TokenUsage(prompt_tokens=120, completion_tokens=45),
        ),
        (
            {"usage": {"prompt_tokens": 0, "completion_tokens": 0}},
            TokenUsage(prompt_tokens=0, completion_tokens=0),
        ),
        ({}, None),
        ({"usage": None}, None),
        ({"usage": "invalid"}, None),
        ({"usage": {"prompt_tokens": 10}}, None),
        ({"usage": {"prompt_tokens": -1, "completion_tokens": 5}}, None),
        ({"usage": {"prompt_tokens": True, "completion_tokens": 5}}, None),
        ({"usage": {"prompt_tokens": "10", "completion_tokens": 5}}, None),
    ],
)
def test_extract_token_usage(
    payload: dict[str, Any],
    expected: TokenUsage | None,
) -> None:
    result = extract_token_usage(payload)
    assert result == expected
    if expected is not None:
        assert result is not None
        assert result.total_tokens == expected.prompt_tokens + expected.completion_tokens


async def test_in_memory_token_budget_store_tracks_per_utc_month() -> None:
    store = InMemoryTokenBudgetStore()
    tenant_id = uuid.uuid4()
    jan = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    feb = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)

    assert await store.get_usage(tenant_id, now=jan) == 0
    assert await store.increment_usage(tenant_id, 150, now=jan) == 150
    assert await store.increment_usage(tenant_id, 50, now=jan) == 200
    assert await store.get_usage(tenant_id, now=jan) == 200
    # Month rollover resets counter for the new UTC month
    assert await store.get_usage(tenant_id, now=feb) == 0


async def test_redis_token_budget_store_uses_incrby_and_35_day_ttl() -> None:
    class FakePipeline:
        def __init__(self, store: dict[str, int], ttls: dict[str, int]) -> None:
            self._store = store
            self._ttls = ttls
            self._ops: list[tuple[str, Any]] = []

        def incrby(self, name: str, amount: int) -> FakePipeline:
            self._ops.append(("incrby", (name, amount)))
            return self

        def expire(self, name: str, time: int, *, nx: bool = False) -> FakePipeline:
            self._ops.append(("expire", (name, time, nx)))
            return self

        async def execute(self) -> list[Any]:
            results: list[Any] = []
            for op, args in self._ops:
                if op == "incrby":
                    key, amount = args
                    self._store[key] = self._store.get(key, 0) + amount
                    results.append(self._store[key])
                elif op == "expire":
                    key, ttl, nx = args
                    if not nx or key not in self._ttls:
                        self._ttls[key] = ttl
                        results.append(True)
                    else:
                        results.append(False)
            return results

    class FakeRedis:
        def __init__(self) -> None:
            self.data: dict[str, int] = {}
            self.ttls: dict[str, int] = {}

        async def get(self, name: str) -> str | None:
            val = self.data.get(name)
            return str(val) if val is not None else None

        def pipeline(self) -> FakePipeline:
            return FakePipeline(self.data, self.ttls)

    fake_redis = FakeRedis()
    store = RedisTokenBudgetStore(fake_redis)
    tenant_id = uuid.uuid4()
    now = datetime(2026, 4, 10, 8, 0, tzinfo=UTC)
    expected_key = budget_key(tenant_id, now=now)

    assert await store.get_usage(tenant_id, now=now) == 0
    assert await store.increment_usage(tenant_id, 250, now=now) == 250
    assert await store.get_usage(tenant_id, now=now) == 250
    assert fake_redis.ttls[expected_key] == BUDGET_TTL_SECONDS == 35 * 24 * 60 * 60


async def test_redis_token_budget_store_raises_on_unconfigured_or_failing_client() -> None:
    tenant_id = uuid.uuid4()

    unconfigured = RedisTokenBudgetStore(None)
    with pytest.raises(TokenBudgetError):
        await unconfigured.get_usage(tenant_id)
    with pytest.raises(TokenBudgetError):
        await unconfigured.increment_usage(tenant_id, 10)

    class BrokenRedis:
        async def get(self, name: str) -> Any:
            raise ConnectionError("redis down")

        def pipeline(self) -> Any:
            raise ConnectionError("redis down")

    broken = RedisTokenBudgetStore(BrokenRedis())
    with pytest.raises(TokenBudgetError):
        await broken.get_usage(tenant_id)
    with pytest.raises(TokenBudgetError):
        await broken.increment_usage(tenant_id, 10)
