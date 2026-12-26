"""Pure, zero-I/O sliding-window StreamRehydrator for SSE deltas."""

from __future__ import annotations

from collections.abc import Mapping

from ironveil.privacy.primitives import (
    PLACEHOLDER_PREFIX,
    normalize_placeholder,
    normalize_placeholder_mapping,
)

DEFAULT_MAX_PLACEHOLDER_LEN = 32


class StreamRehydrator:
    """Sliding-window rehydrator for Placeholders split across streamed chunks.

    Buffers only potential ``<IV_...`` prefixes up to ``max_placeholder_len``
    characters, releasing non-matching text immediately and restoring
    Placeholders case-insensitively.
    """

    def __init__(
        self,
        mapping: Mapping[str, str],
        *,
        max_placeholder_len: int | None = None,
    ) -> None:
        self._normalized: dict[str, str] = normalize_placeholder_mapping(mapping)
        if max_placeholder_len is not None:
            min_len = len(PLACEHOLDER_PREFIX) + 1
            if max_placeholder_len < min_len:
                raise ValueError(f"max_placeholder_len must be at least {min_len}")
            self._max_placeholder_len = max_placeholder_len
        elif self._normalized:
            longest = max(len(key) for key in self._normalized)
            self._max_placeholder_len = max(DEFAULT_MAX_PLACEHOLDER_LEN, longest)
        else:
            self._max_placeholder_len = DEFAULT_MAX_PLACEHOLDER_LEN
        self._buffer = ""

    def feed(self, delta: str) -> str:
        """Consume a text delta and return text safe to emit immediately."""
        if not delta:
            return ""
        if not self._normalized:
            return delta

        buf = self._buffer + delta
        self._buffer = ""
        out: list[str] = []
        i = 0
        n = len(buf)

        while i < n:
            lt = buf.find("<", i)
            if lt == -1:
                out.append(buf[i:])
                break
            if lt > i:
                out.append(buf[i:lt])
                i = lt

            rem = buf[i:]
            rem_normalized = normalize_placeholder(rem)

            if len(rem) < len(PLACEHOLDER_PREFIX):
                if PLACEHOLDER_PREFIX.startswith(rem_normalized):
                    self._buffer = rem
                    break
                out.append("<")
                i += 1
                continue

            if not rem_normalized.startswith(PLACEHOLDER_PREFIX):
                out.append("<")
                i += 1
                continue

            j = i + len(PLACEHOLDER_PREFIX)
            closed = False
            invalid = False
            while j < n and (j - i) < self._max_placeholder_len:
                ch = buf[j]
                if ch == ">":
                    candidate = buf[i : j + 1]
                    out.append(self._normalized.get(normalize_placeholder(candidate), candidate))
                    i = j + 1
                    closed = True
                    break
                if ch.isalnum() or ch == "_":
                    j += 1
                    continue
                out.append(buf[i:j])
                i = j
                invalid = True
                break

            if closed or invalid:
                continue

            if j == n and (j - i) < self._max_placeholder_len:
                self._buffer = buf[i:]
                break

            # Exceeded max_placeholder_len without closing '>' — cannot be a valid Placeholder.
            out.append(buf[i:j])
            i = j

        return "".join(out)

    def flush(self) -> str:
        """Release any remaining buffered text intact at end of stream."""
        remaining = self._buffer
        self._buffer = ""
        return remaining
