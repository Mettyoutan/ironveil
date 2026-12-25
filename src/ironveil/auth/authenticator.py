"""Bearer Virtual Key extraction and Tenant authentication."""

from __future__ import annotations

from ironveil.auth.keys import hash_virtual_key
from ironveil.auth.repository import Tenant, TenantRepository


def extract_bearer_virtual_key(authorization: str | None) -> str | None:
    """Extract the raw Virtual Key from an Authorization: Bearer <key> header."""
    if not authorization:
        return None
    parts = authorization.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    raw_key = parts[1].strip()
    if not raw_key or not raw_key.startswith("iv_"):
        return None
    return raw_key


class TenantAuthenticator:
    """Authenticate incoming Requests by SHA-256 hashing their Virtual Key."""

    def __init__(self, repository: TenantRepository) -> None:
        self._repository = repository

    async def authenticate(self, authorization: str | None) -> Tenant | None:
        """Return the active Tenant for the header, or None if invalid/inactive."""
        raw_key = extract_bearer_virtual_key(authorization)
        if raw_key is None:
            return None

        key_hash = hash_virtual_key(raw_key)
        tenant = await self._repository.get_by_key_hash(key_hash)
        if tenant is None or not tenant.is_active:
            return None
        return tenant
