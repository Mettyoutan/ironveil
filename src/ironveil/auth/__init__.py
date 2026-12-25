"""Tenant authentication package."""

from ironveil.auth.keys import VirtualKey, generate_virtual_key, hash_virtual_key

__all__ = ["VirtualKey", "generate_virtual_key", "hash_virtual_key"]
