"""Unit tests for EphemeralVault adapters (InMemoryVault and RedisVault)."""

from __future__ import annotations

from typing import Any

import pytest
import redis.asyncio as redis

from ironveil.vault import InMemoryVault, RedisVault, VaultError, vault_key


async def test_in_memory_vault_put_get_and_delete() -> None:
    vault = InMemoryVault()
    mapping = {"<IV_NIK_1>": "3174011508950001", "<IV_PHONE_1>": "081234567890"}

    await vault.put("req-1", mapping)
    assert await vault.get("req-1") == mapping
    assert vault.has_entry("req-1") is True
    assert vault.active_keys == ["req-1"]

    await vault.delete("req-1")
    assert await vault.get("req-1") == {}
    assert vault.has_entry("req-1") is False
    assert vault.active_keys == []


async def test_in_memory_vault_skips_empty_mapping() -> None:
    vault = InMemoryVault()
    await vault.put("req-empty", {})
    assert vault.has_entry("req-empty") is False
    assert await vault.get("req-empty") == {}


class _FakePipeline:
    def __init__(self, store: dict[str, dict[str, str]], ttls: dict[str, int]) -> None:
        self._store = store
        self._ttls = ttls
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def hset(self, key: str, mapping: dict[str, str]) -> _FakePipeline:
        self._ops.append(("hset", (key,), {"mapping": dict(mapping)}))
        return self

    def expire(self, key: str, ttl: int) -> _FakePipeline:
        self._ops.append(("expire", (key, ttl), {}))
        return self

    async def execute(self) -> list[Any]:
        results: list[Any] = []
        for op, args, kwargs in self._ops:
            if op == "hset":
                key = args[0]
                self._store.setdefault(key, {}).update(kwargs["mapping"])
                results.append(len(kwargs["mapping"]))
            elif op == "expire":
                key, ttl = args
                self._ttls[key] = ttl
                results.append(True)
        return results


class _FakeRedisClient:
    def __init__(self, *, fail_on: str | None = None) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.ttls: dict[str, int] = {}
        self._fail_on = fail_on

    def pipeline(self) -> _FakePipeline:
        if self._fail_on == "put":
            raise redis.RedisError("connection lost")
        return _FakePipeline(self.hashes, self.ttls)

    async def hgetall(self, key: str) -> dict[str, str]:
        if self._fail_on == "get":
            raise redis.RedisError("connection lost")
        return dict(self.hashes.get(key, {}))

    async def delete(self, *keys: str) -> int:
        if self._fail_on == "delete":
            raise redis.RedisError("connection lost")
        deleted = 0
        for key in keys:
            if key in self.hashes:
                deleted += 1
            self.hashes.pop(key, None)
            self.ttls.pop(key, None)
        return deleted


async def test_redis_vault_uses_key_pattern_sets_ttl_and_deletes() -> None:
    fake_redis = _FakeRedisClient()
    vault = RedisVault(client=fake_redis, default_ttl_seconds=120)
    mapping = {"<IV_NIK_1>": "3174011508950001"}

    await vault.put("req-42", mapping)
    expected_key = vault_key("req-42")
    assert expected_key == "iv:vault:req-42"
    assert fake_redis.hashes[expected_key] == mapping
    assert fake_redis.ttls[expected_key] == 120

    assert await vault.get("req-42") == mapping

    await vault.delete("req-42")
    assert expected_key not in fake_redis.hashes
    assert await vault.get("req-42") == {}


async def test_redis_vault_raises_vault_error_when_client_missing_or_fails() -> None:
    unavailable_vault = RedisVault(client=None, default_ttl_seconds=120)
    with pytest.raises(VaultError):
        await unavailable_vault.put("req-1", {"<IV_NIK_1>": "3174011508950001"})

    failing_put = RedisVault(client=_FakeRedisClient(fail_on="put"))
    with pytest.raises(VaultError):
        await failing_put.put("req-1", {"<IV_NIK_1>": "3174011508950001"})

    failing_get = RedisVault(client=_FakeRedisClient(fail_on="get"))
    with pytest.raises(VaultError):
        await failing_get.get("req-1")

    failing_delete = RedisVault(client=_FakeRedisClient(fail_on="delete"))
    with pytest.raises(VaultError):
        await failing_delete.delete("req-1")
