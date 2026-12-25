"""Unit tests for Virtual Key generation and SHA-256 hashing."""

from __future__ import annotations

from ironveil.auth.keys import generate_virtual_key, hash_virtual_key


def test_generate_virtual_key_format_and_hash() -> None:
    vkey = generate_virtual_key()

    assert vkey.raw.startswith("iv_live_")
    assert vkey.key_prefix == vkey.raw[:12]
    assert vkey.key_hash == hash_virtual_key(vkey.raw)
    assert len(vkey.key_hash) == 64
    assert vkey.raw not in vkey.key_hash


def test_generate_virtual_key_is_unique() -> None:
    first = generate_virtual_key()
    second = generate_virtual_key()

    assert first.raw != second.raw
    assert first.key_hash != second.key_hash
