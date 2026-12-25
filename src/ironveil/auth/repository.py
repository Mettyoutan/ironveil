"""Tenant domain model and repository adapters (PostgreSQL & in-memory)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

import asyncpg


@dataclass(frozen=True)
class Tenant:
    """Registered Tenant policy and Virtual Key metadata."""

    id: UUID
    name: str
    api_key_hash: str
    api_key_prefix: str
    is_active: bool = True
    strict_block_secrets: bool = False
    monthly_token_budget: int | None = None


class TenantRepository(Protocol):
    """Lookup boundary for authenticating Virtual Keys against Tenants."""

    async def get_by_key_hash(self, key_hash: str) -> Tenant | None:
        """Return the Tenant matching a SHA-256 Virtual Key hash, or None."""
        ...


class InMemoryTenantRepository:
    """In-memory TenantRepository adapter for fast deterministic tests."""

    def __init__(self, tenants: Iterable[Tenant] = ()) -> None:
        self._by_hash: dict[str, Tenant] = {
            tenant.api_key_hash: tenant for tenant in tenants
        }

    async def get_by_key_hash(self, key_hash: str) -> Tenant | None:
        return self._by_hash.get(key_hash)


class PostgresTenantRepository:
    """PostgreSQL TenantRepository backed by an asyncpg connection pool."""

    _SELECT_BY_KEY_HASH = """
        SELECT
            id,
            name,
            api_key_hash,
            api_key_prefix,
            is_active,
            strict_block_secrets,
            monthly_token_budget
        FROM tenants
        WHERE api_key_hash = $1
    """

    def __init__(self, pool: asyncpg.Pool | None) -> None:
        self._pool = pool

    async def get_by_key_hash(self, key_hash: str) -> Tenant | None:
        if self._pool is None:
            raise RuntimeError("PostgreSQL pool is unavailable")

        row = await self._pool.fetchrow(self._SELECT_BY_KEY_HASH, key_hash)
        if row is None:
            return None

        return Tenant(
            id=row["id"],
            name=row["name"],
            api_key_hash=row["api_key_hash"],
            api_key_prefix=row["api_key_prefix"],
            is_active=row["is_active"],
            strict_block_secrets=row["strict_block_secrets"],
            monthly_token_budget=row["monthly_token_budget"],
        )
