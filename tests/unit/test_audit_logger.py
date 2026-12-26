"""Unit tests for AuditRecord, AuditLogger adapters, and best-effort emission."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import pytest

from ironveil.audit import (
    AuditRecord,
    InMemoryAuditLogger,
    PostgresAuditLogger,
    emit_audit_record,
)


def _sample_record(**overrides: Any) -> AuditRecord:
    defaults: dict[str, Any] = {
        "request_id": uuid.uuid4(),
        "tenant_id": uuid.uuid4(),
        "requested_model": "gpt-4o-mini",
        "routed_model": "gpt-4o-mini",
        "is_streaming": False,
        "outcome": "masked",
        "entity_counts": {"NIK": 1, "PHONE": 2},
        "secrets_redacted": 1,
        "proxy_overhead_ms": 4,
        "total_latency_ms": 120,
    }
    defaults.update(overrides)
    return AuditRecord(**defaults)


class _FakePool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> str:
        self.calls.append((query, args))
        return "INSERT 0 1"


class _FailingAuditLogger:
    async def record(self, event: AuditRecord) -> None:
        raise RuntimeError("transient postgres connection drop")


async def test_in_memory_audit_logger_records_events_in_order() -> None:
    logger_adapter = InMemoryAuditLogger()
    first = _sample_record(outcome="allowed", entity_counts={}, secrets_redacted=0)
    second = _sample_record(outcome="masked", entity_counts={"NIK": 1})

    await logger_adapter.record(first)
    await logger_adapter.record(second)

    assert logger_adapter.records == [first, second]


async def test_postgres_audit_logger_inserts_non_personal_data_columns() -> None:
    pool = _FakePool()
    adapter = PostgresAuditLogger(pool)
    record = _sample_record()

    await adapter.record(record)

    assert len(pool.calls) == 1
    query, args = pool.calls[0]
    assert "INSERT INTO audit_logs" in query
    assert "$7::jsonb" in query
    assert args[0] == record.request_id
    assert args[1] == record.tenant_id
    assert args[2] == "gpt-4o-mini"
    assert args[3] == "gpt-4o-mini"
    assert args[4] is False
    assert args[5] == "masked"
    assert json.loads(args[6]) == {"NIK": 1, "PHONE": 2}
    assert args[7] == 1
    assert args[8] is None
    assert args[9] is None
    assert args[10] is None
    assert args[11] == 4
    assert args[12] == 120


async def test_postgres_audit_logger_raises_when_pool_is_unavailable() -> None:
    adapter = PostgresAuditLogger(None)

    with pytest.raises(RuntimeError, match="PostgreSQL pool is unavailable"):
        await adapter.record(_sample_record())


async def test_emit_audit_record_swallows_persistence_error_and_logs_structured_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    record = _sample_record(outcome="masked")

    with caplog.at_level(logging.ERROR, logger="ironveil.audit"):
        await emit_audit_record(_FailingAuditLogger(), record)

    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    message = caplog.records[0].getMessage()
    assert "audit_record_persist_failed" in message
    assert str(record.request_id) in message
    assert str(record.tenant_id) in message
    assert "outcome=masked" in message
    assert "RuntimeError" in message


def test_audit_record_enforces_immutable_entity_counts_and_non_negative_metrics() -> None:
    record = _sample_record()

    with pytest.raises(TypeError):
        record.entity_counts["NIK"] = 99  # type: ignore[index]

    with pytest.raises(ValueError, match="secrets_redacted"):
        _sample_record(secrets_redacted=-1)

    with pytest.raises(ValueError, match="proxy_overhead_ms"):
        _sample_record(proxy_overhead_ms=-1)

    with pytest.raises(ValueError, match="entity_counts"):
        _sample_record(entity_counts={"NIK": -2})
