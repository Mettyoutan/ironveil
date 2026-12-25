"""Per-Request Ephemeral Vault adapters (ADR-0001)."""

from __future__ import annotations

from typing import Any, Protocol


class VaultError(Exception):
    """Raised when Ephemeral Vault operations fail."""


class _AsyncRedisPipeline(Protocol):
    def hset(self, name: str, mapping: dict[str, str]) -> Any: ...

    def expire(self, name: str, time: int) -> Any: ...

    async def execute(self) -> Any: ...


class _AsyncRedisClient(Protocol):
    def pipeline(self) -> Any: ...

    def hgetall(self, name: str) -> Any: ...

    def delete(self, *names: str) -> Any: ...


class EphemeralVault(Protocol):
    """Short-lived per-Request Placeholder-to-Personal Data mapping store."""

    async def put(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        """Persist placeholder -> raw Personal Data mapping for a single Request."""
        ...

    async def get(self, request_id: str) -> dict[str, str]:
        """Fetch the placeholder -> raw Personal Data mapping for a Request."""
        ...

    async def delete(self, request_id: str) -> None:
        """Explicitly delete the per-Request mapping."""
        ...


def vault_key(request_id: str) -> str:
    """Return the canonical Redis key for a Request's Ephemeral Vault entry."""
    return f"iv:vault:{request_id}"


class InMemoryVault:
    """In-memory EphemeralVault adapter for fast unit and integration tests."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, str]] = {}

    async def put(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        del ttl_seconds
        if not mapping:
            return
        self._entries[vault_key(request_id)] = dict(mapping)

    async def get(self, request_id: str) -> dict[str, str]:
        return dict(self._entries.get(vault_key(request_id), {}))

    async def delete(self, request_id: str) -> None:
        self._entries.pop(vault_key(request_id), None)

    def has_entry(self, request_id: str) -> bool:
        """Return whether a vault entry currently exists for the Request."""
        return vault_key(request_id) in self._entries

    @property
    def active_keys(self) -> list[str]:
        """Return currently stored vault keys (helpful for test assertions)."""
        return list(self._entries.keys())


class RedisVault:
    """Redis-backed EphemeralVault using Hash + TTL safety net (ADR-0001)."""

    def __init__(
        self,
        client: _AsyncRedisClient | None,
        default_ttl_seconds: int = 120,
    ) -> None:
        self._client = client
        self._default_ttl_seconds = default_ttl_seconds

    def _require_client(self) -> _AsyncRedisClient:
        if self._client is None:
            raise VaultError("Redis client is not configured for Ephemeral Vault")
        return self._client

    async def put(
        self,
        request_id: str,
        mapping: dict[str, str],
        ttl_seconds: int | None = None,
    ) -> None:
        if not mapping:
            return
        client = self._require_client()
        key = vault_key(request_id)
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds
        try:
            pipe = client.pipeline()
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, ttl)
            await pipe.execute()
        except Exception as exc:
            raise VaultError(
                f"Failed to store Ephemeral Vault entry: {type(exc).__name__}"
            ) from exc

    async def get(self, request_id: str) -> dict[str, str]:
        client = self._require_client()
        key = vault_key(request_id)
        try:
            raw_mapping = await client.hgetall(key)
        except Exception as exc:
            raise VaultError(
                f"Failed to read Ephemeral Vault entry: {type(exc).__name__}"
            ) from exc

        result: dict[str, str] = {}
        for k, v in raw_mapping.items():
            key_str = k.decode("utf-8") if isinstance(k, bytes) else str(k)
            val_str = v.decode("utf-8") if isinstance(v, bytes) else str(v)
            result[key_str] = val_str
        return result

    async def delete(self, request_id: str) -> None:
        client = self._require_client()
        key = vault_key(request_id)
        try:
            await client.delete(key)
        except Exception as exc:
            raise VaultError(
                f"Failed to delete Ephemeral Vault entry: {type(exc).__name__}"
            ) from exc
