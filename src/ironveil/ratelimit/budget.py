"""Per-Tenant monthly Token Budget store and usage extraction (ADR-0008)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, TypeGuard
from uuid import UUID

BUDGET_TTL_SECONDS = 35 * 24 * 60 * 60


class TokenBudgetError(Exception):
    """Raised when Token Budget store operations fail."""


@dataclass(frozen=True)
class TokenUsage:
    """Validated non-negative token usage extracted from an Upstream Provider response."""

    prompt_tokens: int
    completion_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.completion_tokens < 0:
            raise ValueError("Token counts must be non-negative")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _as_utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        return now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


def budget_key(tenant_id: UUID | str, *, now: datetime | None = None) -> str:
    """Return the canonical UTC monthly Redis key for a Tenant's Token Budget."""
    utc_now = _as_utc(now)
    return f"iv:budget:{tenant_id}:{utc_now.year:04d}-{utc_now.month:02d}"


def seconds_until_next_utc_month(now: datetime | None = None) -> int:
    """Return positive integer seconds until the next UTC month boundary."""
    utc_now = _as_utc(now)
    if utc_now.month == 12:
        next_month = datetime(utc_now.year + 1, 1, 1, 0, 0, 0, tzinfo=UTC)
    else:
        next_month = datetime(utc_now.year, utc_now.month + 1, 1, 0, 0, 0, tzinfo=UTC)
    remaining = (next_month - utc_now).total_seconds()
    return max(1, math.ceil(remaining))


def _is_non_negative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def extract_token_usage(payload: Mapping[str, Any]) -> TokenUsage | None:
    """Extract validated prompt/completion token counts from an OpenAI-compatible payload."""
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not (_is_non_negative_int(prompt_tokens) and _is_non_negative_int(completion_tokens)):
        return None
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


class _AsyncRedisClient(Protocol):
    def get(self, name: str) -> Any: ...

    def pipeline(self) -> Any: ...


class TokenBudgetStore(Protocol):
    """Per-Tenant UTC monthly Token Budget usage counter boundary."""

    async def get_usage(
        self,
        tenant_id: UUID,
        *,
        now: datetime | None = None,
    ) -> int:
        """Return the Tenant's recorded token usage for the UTC month."""
        ...

    async def increment_usage(
        self,
        tenant_id: UUID,
        tokens: int,
        *,
        now: datetime | None = None,
    ) -> int:
        """Atomically increment the Tenant's UTC monthly token counter and return the new total."""
        ...


class InMemoryTokenBudgetStore:
    """In-memory TokenBudgetStore adapter for fast deterministic tests."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    async def get_usage(
        self,
        tenant_id: UUID,
        *,
        now: datetime | None = None,
    ) -> int:
        return self._counters.get(budget_key(tenant_id, now=now), 0)

    async def increment_usage(
        self,
        tenant_id: UUID,
        tokens: int,
        *,
        now: datetime | None = None,
    ) -> int:
        key = budget_key(tenant_id, now=now)
        if tokens <= 0:
            return self._counters.get(key, 0)
        new_total = self._counters.get(key, 0) + tokens
        self._counters[key] = new_total
        return new_total

    def set_usage(
        self,
        tenant_id: UUID,
        tokens: int,
        *,
        now: datetime | None = None,
    ) -> None:
        """Seed a Tenant's UTC monthly usage counter for deterministic tests."""
        self._counters[budget_key(tenant_id, now=now)] = tokens


class RedisTokenBudgetStore:
    """Redis-backed TokenBudgetStore using INCRBY with a 35-day TTL (ADR-0008)."""

    def __init__(
        self,
        client: _AsyncRedisClient | None,
        ttl_seconds: int = BUDGET_TTL_SECONDS,
    ) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds

    def _require_client(self) -> _AsyncRedisClient:
        if self._client is None:
            raise TokenBudgetError("Redis client is not configured for Token Budget store")
        return self._client

    async def get_usage(
        self,
        tenant_id: UUID,
        *,
        now: datetime | None = None,
    ) -> int:
        client = self._require_client()
        key = budget_key(tenant_id, now=now)
        try:
            raw = await client.get(key)
        except Exception as exc:
            raise TokenBudgetError(
                f"Failed to read Token Budget usage: {type(exc).__name__}"
            ) from exc
        if raw is None:
            return 0
        try:
            return int(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except (TypeError, ValueError) as exc:
            raise TokenBudgetError(
                f"Invalid Token Budget counter value: {type(exc).__name__}"
            ) from exc

    async def increment_usage(
        self,
        tenant_id: UUID,
        tokens: int,
        *,
        now: datetime | None = None,
    ) -> int:
        client = self._require_client()
        if tokens <= 0:
            return await self.get_usage(tenant_id, now=now)
        key = budget_key(tenant_id, now=now)
        try:
            pipe = client.pipeline()
            pipe.incrby(key, tokens)
            pipe.expire(key, self._ttl_seconds, nx=True)
            results = await pipe.execute()
            return int(results[0])
        except Exception as exc:
            raise TokenBudgetError(
                f"Failed to increment Token Budget usage: {type(exc).__name__}"
            ) from exc
