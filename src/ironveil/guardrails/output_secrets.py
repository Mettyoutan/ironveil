"""Output Secret Redaction for non-streaming JSON and SSE streams (runs before Rehydration)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from ironveil.privacy.primitives import format_secret_marker
from ironveil.privacy.secrets import SecretDetector

DEFAULT_SECRET_WINDOW_SIZE = 256
DEFAULT_MAX_PEM_BUFFER = 8192

_DEFAULT_SECRET_DETECTOR = SecretDetector()
_PEM_BEGIN_MARKER = "-----BEGIN"
_PEM_END_RE = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")
_BEARER_TAIL_RE = re.compile(r"(?i)\bBearer(?:\s+\S*)?$")
_JWT_TAIL_RE = re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class OutputRedactionResult:
    """Result of redacting Secrets from an Upstream Provider completion payload."""

    payload: dict[str, Any]
    secrets_redacted: int


def _redact_text(
    text: str,
    *,
    detector: SecretDetector,
    secret_to_marker: dict[str, str],
) -> tuple[str, int]:
    """Replace detected Secret spans in ``text`` with ``<REDACTED_SECRET_N>`` markers."""
    if not text:
        return text, 0

    spans = detector.detect(text)
    if not spans:
        return text, 0

    parts: list[str] = []
    cursor = 0
    count = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        marker = secret_to_marker.get(span.text)
        if marker is None:
            marker = format_secret_marker(len(secret_to_marker) + 1)
            secret_to_marker[span.text] = marker
        parts.append(marker)
        cursor = span.end
        count += 1
    parts.append(text[cursor:])
    return "".join(parts), count


def _last_whitespace_end(text: str) -> int:
    """Return the index immediately after the last whitespace char, or 0 if none."""
    for idx in range(len(text) - 1, -1, -1):
        if text[idx].isspace():
            return idx + 1
    return 0


def _find_earliest_unclosed_pem_start(text: str) -> int:
    """Return the start index of the earliest unclosed PEM block, or -1 if none."""
    pos = 0
    while True:
        start = text.find(_PEM_BEGIN_MARKER, pos)
        if start == -1:
            return -1
        end_match = _PEM_END_RE.search(text, start)
        if end_match is None:
            return start
        pos = end_match.end()


def redact_chat_completion_secrets(
    payload: dict[str, Any],
    *,
    secret_detector: SecretDetector | None = None,
) -> OutputRedactionResult:
    """Scan assistant message content and replace detected Secrets in a copy of ``payload``.

    Never mutates the input ``payload``; returns it unchanged when no Secrets are detected.
    """
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return OutputRedactionResult(payload=payload, secrets_redacted=0)

    detector = secret_detector or _DEFAULT_SECRET_DETECTOR
    redacted_payload = copy.deepcopy(payload)
    secret_to_marker: dict[str, str] = {}
    total_redacted = 0

    for choice in redacted_payload["choices"]:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            redacted_text, count = _redact_text(
                content,
                detector=detector,
                secret_to_marker=secret_to_marker,
            )
            message["content"] = redacted_text
            total_redacted += count
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    redacted_text, count = _redact_text(
                        part["text"],
                        detector=detector,
                        secret_to_marker=secret_to_marker,
                    )
                    part["text"] = redacted_text
                    total_redacted += count

    if total_redacted == 0:
        return OutputRedactionResult(payload=payload, secrets_redacted=0)
    return OutputRedactionResult(payload=redacted_payload, secrets_redacted=total_redacted)


class StreamSecretRedactor:
    """Pure, zero-I/O sliding-window Secret redactor for streamed SSE deltas.

    Buffers incomplete trailing tokens (and active ``Bearer`` / PEM blocks) up to a
    bounded window so Secrets split across consecutive chunks are redacted in-place
    before Rehydration without buffering the full stream.
    """

    def __init__(
        self,
        *,
        secret_detector: SecretDetector | None = None,
        window_size: int = DEFAULT_SECRET_WINDOW_SIZE,
        max_pem_buffer: int = DEFAULT_MAX_PEM_BUFFER,
    ) -> None:
        if window_size < 32:
            raise ValueError("window_size must be at least 32")
        if max_pem_buffer < window_size:
            raise ValueError("max_pem_buffer must be at least window_size")
        self._detector = secret_detector or _DEFAULT_SECRET_DETECTOR
        self._window_size = window_size
        self._max_pem_buffer = max_pem_buffer
        self._buffer = ""
        self._secret_to_marker: dict[str, str] = {}
        self._secrets_redacted = 0

    @property
    def secrets_redacted(self) -> int:
        """Return total number of Secret spans redacted so far in this stream."""
        return self._secrets_redacted

    def feed(self, delta: str) -> str:
        """Consume a text delta and return redacted text safe to emit immediately."""
        if not delta:
            return ""

        buf = self._buffer + delta
        self._buffer = ""

        in_unclosed_pem = False
        pem_start = _find_earliest_unclosed_pem_start(buf)
        bearer_match = _BEARER_TAIL_RE.search(buf)
        if pem_start != -1:
            in_unclosed_pem = True
            safe_cut = _last_whitespace_end(buf[:pem_start])
        else:
            safe_cut = _last_whitespace_end(buf)
            if bearer_match is not None:
                safe_cut = min(safe_cut, bearer_match.start())

        if safe_cut > 0:
            self._buffer = buf[safe_cut:]
            return self._redact_segment(buf[:safe_cut])

        limit = self._max_pem_buffer if in_unclosed_pem else self._window_size
        if len(buf) <= limit:
            self._buffer = buf
            return ""

        spans = self._detector.detect(buf)

        # Keep a live growing Secret (touching len(buf)) or in-progress JWT intact up to
        # max_pem_buffer so long JWTs or Bearer tokens are never sliced across window bounds.
        growing_spans = [span for span in spans if span.end == len(buf)]
        jwt_match = _JWT_TAIL_RE.search(buf)
        if (growing_spans or jwt_match is not None) and len(buf) <= self._max_pem_buffer:
            hold_candidates = [span.start for span in growing_spans]
            if jwt_match is not None:
                hold_candidates.append(jwt_match.start())
            hold_from = min(hold_candidates)
            if bearer_match is not None and bearer_match.start() < hold_from:
                hold_from = bearer_match.start()
            if hold_from > 0:
                self._buffer = buf[hold_from:]
                return self._redact_segment(buf[:hold_from])
            self._buffer = buf
            return ""

        # Bounded sliding-window flush when no whitespace boundary exists within limit.
        overlap = max(1, self._window_size // 2)
        emit_end = len(buf) - overlap
        for span in spans:
            if span.start < emit_end < span.end:
                if span.start > 0:
                    emit_end = span.start
                elif span.end < len(buf):
                    emit_end = span.end
                break
        if bearer_match is not None and bearer_match.start() < emit_end:
            emit_end = bearer_match.start()
        if emit_end == 0:
            if len(buf) <= self._max_pem_buffer:
                self._buffer = buf
                return ""
            emit_end = len(buf) - overlap

        self._buffer = buf[emit_end:]
        return self._redact_segment(buf[:emit_end])

    def flush(self) -> str:
        """Redact and release any remaining buffered text at end of stream."""
        if not self._buffer:
            return ""
        remaining = self._buffer
        self._buffer = ""
        return self._redact_segment(remaining)

    def _redact_segment(self, segment: str) -> str:
        redacted, count = _redact_text(
            segment,
            detector=self._detector,
            secret_to_marker=self._secret_to_marker,
        )
        self._secrets_redacted += count
        return redacted
