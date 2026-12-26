"""Non-Personal Data Audit Record model and append-only AuditLogger adapters."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal, Protocol
from uuid import UUID

import asyncpg

logger = logging.getLogger("ironveil.audit")

AuditOutcome = Literal[
    "allowed",
    "masked",
    "blocked_secret",
    "blocked_injection",
    "rate_limited",
    "fail_closed",
    "upstream_error",
]


@dataclass(frozen=True)
class AuditRecord:
    """Immutable, Personal Data-free Audit Record for a single Request outcome."""

    request_id: UUID
    tenant_id: UUID
    requested_model: str
    routed_model: str
    is_streaming: bool
    outcome: AuditOutcome
    entity_counts: Mapping[str, int] = field(default_factory=dict)
    secrets_redacted: int = 0
    proxy_overhead_ms: int = 0
    total_latency_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: Decimal | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_counts", dict(self.entity_counts))
        object.__setattr__(self, "secrets_redacted", max(0, self.secrets_redacted))
        object.__setattr__(self, "proxy_overhead_ms", max(0, self.proxy_overhead_ms))
        object.__setattr__(self, "total_latency_ms", max(0, self.total_latency_ms))


class AuditLogger(Protocol):
    """Append-only persistence boundary for non-Personal Data Audit Records."""

    async def record(self, event: AuditRecord) -> None:
        """Persist a single Audit Record."""
        ...


class InMemoryAuditLogger:
    """In-memory AuditLogger adapter for fast deterministic tests."""

    def __init__(self) -> None:
        self.records: list[AuditRecord] = []

    async def record(self, event: AuditRecord) -> None:
        self.records.append(event)


class PostgresAuditLogger:
    """Append-only PostgreSQL AuditLogger backed by an asyncpg connection pool."""

    _INSERT_AUDIT_LOG = """
        INSERT INTO audit_logs (
            request_id,
            tenant_id,
            requested_model,
            routed_model,
            is_streaming,
            outcome,
            entity_counts,
            secrets_redacted,
            prompt_tokens,
            completion_tokens,
            estimated_cost_usd,
            proxy_overhead_ms,
            total_latency_ms
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8, $9, $10, $11, $12, $13)
    """

    def __init__(self, pool: asyncpg.Pool | None) -> None:
        self._pool = pool

    async def record(self, event: AuditRecord) -> None:
        if self._pool is None:
            raise RuntimeError("PostgreSQL pool is unavailable")

        await self._pool.execute(
            self._INSERT_AUDIT_LOG,
            event.request_id,
            event.tenant_id,
            event.requested_model,
            event.routed_model,
            event.is_streaming,
            event.outcome,
            json.dumps(dict(event.entity_counts)),
            event.secrets_redacted,
            event.prompt_tokens,
            event.completion_tokens,
            event.estimated_cost_usd,
            event.proxy_overhead_ms,
            event.total_latency_ms,
        )


async def emit_audit_record(audit_logger: AuditLogger, event: AuditRecord) -> None:
    """Persist an Audit Record best-effort; never fail a protected Request on audit error."""
    try:
        await audit_logger.record(event)
    except Exception as exc:
        logger.warning(
            "audit_record_persist_failed request_id=%s tenant_id=%s outcome=%s error=%s",
            event.request_id,
            event.tenant_id,
            event.outcome,
            type(exc).__name__,
        )
