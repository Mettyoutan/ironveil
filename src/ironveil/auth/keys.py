"""Virtual key generation and hashing shared across auth and CLI tooling."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

KEY_PREFIX = "iv_live_"
DISPLAY_PREFIX_LEN = 12


@dataclass(frozen=True)
class VirtualKey:
    raw: str
    key_hash: str
    key_prefix: str


def hash_virtual_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of a Virtual Key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_virtual_key(prefix: str = KEY_PREFIX) -> VirtualKey:
    """Generate a cryptographically random Virtual Key and its stored metadata."""
    raw = f"{prefix}{secrets.token_urlsafe(24)}"
    return VirtualKey(
        raw=raw,
        key_hash=hash_virtual_key(raw),
        key_prefix=raw[:DISPLAY_PREFIX_LEN],
    )
