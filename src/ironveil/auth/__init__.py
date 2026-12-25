"""Tenant authentication package."""

from ironveil.auth.authenticator import TenantAuthenticator, extract_bearer_virtual_key
from ironveil.auth.keys import VirtualKey, generate_virtual_key, hash_virtual_key
from ironveil.auth.repository import (
    InMemoryTenantRepository,
    PostgresTenantRepository,
    Tenant,
    TenantRepository,
)

__all__ = [
    "InMemoryTenantRepository",
    "PostgresTenantRepository",
    "Tenant",
    "TenantAuthenticator",
    "TenantRepository",
    "VirtualKey",
    "extract_bearer_virtual_key",
    "generate_virtual_key",
    "hash_virtual_key",
]
