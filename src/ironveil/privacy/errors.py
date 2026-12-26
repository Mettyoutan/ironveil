"""Shared error types for the Privacy Engine module."""

from __future__ import annotations


class PrivacyEngineUnavailableError(Exception):
    """Raised when privacy inspection fails or times out (Fail-Closed 503)."""
