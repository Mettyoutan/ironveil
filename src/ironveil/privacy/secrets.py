"""Deterministic Secret detection using known credential prefixes and Shannon entropy."""

from __future__ import annotations

import math
import re
from collections import Counter

from ironveil.privacy.deterministic import DetectedSpan, resolve_overlaps

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")

# Structured & known-prefix secret patterns: (pattern, capture_group_index, score).
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], int, float], ...] = (
    # PEM private key block
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        0,
        1.0,
    ),
    # Database / cache / broker connection URI containing credentials (user:password@ or :password@)
    (
        re.compile(
            r"(?i)\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|"
            r"redis|rediss|amqp|amqps|mssql|sqlserver)://"
            r"[^\s:@/\"'<>]*:[^\s@/\"'<>]+@[^\s\"'<>]*[^\s\"'<>.,;)\]]"
        ),
        0,
        0.98,
    ),
    # JSON Web Token (three base64url segments with JSON header & payload)
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])"
            r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}"
            r"(?![A-Za-z0-9_-])"
        ),
        0,
        0.97,
    ),
    # HTTP Bearer token (redact the token value while preserving 'Bearer ')
    (
        re.compile(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{20,})"),
        1,
        0.95,
    ),
    # Known API key / token prefixes
    (
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:"
            r"sk-(?:proj-|svcacct-|ant-api\d+-|live_|test_)?[A-Za-z0-9_-]{20,}|"
            r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,}|"
            r"whsec_[A-Za-z0-9]{20,}|"
            r"iv_(?:live|test)_[A-Za-z0-9_-]{16,}|"
            r"(?:AKIA|ASIA)[0-9A-Z]{16}|"
            r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|"
            r"github_pat_[A-Za-z0-9_]{22,}|"
            r"xox[baprs]-[A-Za-z0-9-]{10,}|"
            r"AIza[0-9A-Za-z_-]{35}|"
            r"(?:hf|gsk)_[A-Za-z0-9]{20,}"
            r")(?![A-Za-z0-9_-])"
        ),
        0,
        0.96,
    ),
)

_DEFAULT_MIN_ENTROPY_LENGTH = 20
_DEFAULT_ENTROPY_THRESHOLD = 4.0
_HEX_MIN_LENGTH = 32
_HEX_ENTROPY_THRESHOLD = 3.5


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    length = len(value)
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_high_entropy_secret(
    token: str,
    *,
    min_length: int,
    entropy_threshold: float,
) -> bool:
    """Return True when a token looks like a random high-entropy secret, not prose."""
    if len(token) < min_length:
        return False
    if _UUID_RE.match(token):
        return False

    has_digit = any(ch.isdigit() for ch in token)
    has_lower = any(ch.islower() for ch in token)
    has_upper = any(ch.isupper() for ch in token)

    # Purely numeric strings (NIK, NPWP, card numbers, order IDs) or purely alphabetic words
    # (Indonesian/English prose, CamelCase/snake_case identifiers) are not entropy secrets.
    if not has_digit or not (has_lower or has_upper):
        return False

    entropy = shannon_entropy(token)
    if _HEX_RE.match(token):
        return len(token) >= _HEX_MIN_LENGTH and entropy >= _HEX_ENTROPY_THRESHOLD

    # Require mixed case + digits for general alphanumeric tokens to avoid prose/ID false positives.
    if not (has_lower and has_upper):
        return False

    return entropy >= entropy_threshold


class SecretDetector:
    """Layer 1 deterministic Secret detector (known prefixes + Shannon entropy)."""

    def __init__(
        self,
        *,
        min_entropy_length: int = _DEFAULT_MIN_ENTROPY_LENGTH,
        entropy_threshold: float = _DEFAULT_ENTROPY_THRESHOLD,
    ) -> None:
        self._min_entropy_length = min_entropy_length
        self._entropy_threshold = entropy_threshold
        # Splits on '=' in key=value while still allowing trailing base64 '=' / '==' padding.
        self._entropy_token_re = re.compile(
            rf"(?<![A-Za-z0-9_+-])[A-Za-z0-9_+-]{{{min_entropy_length},}}={{0,2}}(?![A-Za-z0-9_+-])"
        )

    def detect(self, text: str) -> list[DetectedSpan]:
        """Detect non-overlapping Secret spans in a single text string."""
        if not text:
            return []

        candidates: list[DetectedSpan] = []

        for pattern, group_idx, score in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span(group_idx)
                candidates.append(
                    DetectedSpan(
                        entity_type="SECRET",
                        start=start,
                        end=end,
                        score=score,
                        text=text[start:end],
                    )
                )

        for match in self._entropy_token_re.finditer(text):
            token = match.group(0)
            if _is_high_entropy_secret(
                token,
                min_length=self._min_entropy_length,
                entropy_threshold=self._entropy_threshold,
            ):
                candidates.append(
                    DetectedSpan(
                        entity_type="SECRET",
                        start=match.start(),
                        end=match.end(),
                        score=0.85,
                        text=token,
                    )
                )

        return resolve_overlaps(candidates)
