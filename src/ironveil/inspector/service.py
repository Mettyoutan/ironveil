"""Request parsing, response serialization, and synthetic presets for /inspector."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from ironveil.privacy import (
    MaskResult,
    PrivacyEngine,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
)

logger = logging.getLogger("ironveil")


class InspectorValidationError(ValueError):
    """Raised when POST /inspector/inspect receives an invalid JSON payload."""


@dataclass(frozen=True)
class InspectRequest:
    """Validated input for POST /inspector/inspect."""

    text: str
    strict_block_secrets: bool = False


@dataclass(frozen=True)
class InspectorPreset:
    """Synthetic Indonesian prompt preset displayed in the Live Redaction Inspector."""

    id: str
    label: str
    description: str
    text: str
    strict_block_secrets: bool = False


# 100% synthetic Indonesian fixtures (never real Personal Data or Secrets).
INSPECTOR_PRESETS: tuple[InspectorPreset, ...] = (
    InspectorPreset(
        id="cs_bank",
        label="CS Bank (Personal Data)",
        description="NIK, nama nasabah, nomor HP, dan alamat domisili sintetis.",
        text=(
            "Halo CS, saya Budi Santoso dengan NIK 3273011508950001 dan "
            "nomor HP 0812-3456-7890. Mohon kirim kartu pengganti ke "
            "Jl. Sudirman No. 45, Jakarta Selatan."
        ),
        strict_block_secrets=False,
    ),
    InspectorPreset(
        id="leaked_secret",
        label="Leaked Secret (Redaction)",
        description="Prompt pengembang yang tidak sengaja menyertakan Secret sintetis.",
        text=(
            "Tolong bantu debug request ke gateway menggunakan token "
            "sk-proj-syntheticDemoKey1234567890abcdef untuk nasabah Siti Rahma "
            "(NPWP 01.234.567.8-901.000)."
        ),
        strict_block_secrets=False,
    ),
    InspectorPreset(
        id="hard_negative",
        label="Hard Negative (Order ID)",
        description="Nomor pesanan 16 digit yang seharusnya tidak di-mask sebagai NIK.",
        text="Mohon cek status Order ID 3273011508950001 dan Invoice 9988776655443322.",
        strict_block_secrets=False,
    ),
)


def parse_inspect_request(payload: Any) -> InspectRequest:
    """Validate and parse a JSON payload for POST /inspector/inspect."""
    if not isinstance(payload, dict):
        raise InspectorValidationError("Request body must be a JSON object.")

    raw_text = payload.get("text")
    if not isinstance(raw_text, str):
        raise InspectorValidationError("Field 'text' is required and must be a string.")

    raw_strict = payload.get("strict_block_secrets", False)
    if not isinstance(raw_strict, bool):
        raise InspectorValidationError("Field 'strict_block_secrets' must be a boolean.")

    return InspectRequest(text=raw_text, strict_block_secrets=raw_strict)


def build_inspect_response(
    mask_result: MaskResult,
    *,
    inspection_ms: float,
) -> dict[str, Any]:
    """Serialize a MaskResult into the POST /inspector/inspect JSON response."""
    sanitized_text = ""
    if mask_result.messages and isinstance(mask_result.messages[0].get("content"), str):
        sanitized_text = mask_result.messages[0]["content"]

    spans = [
        {
            "entity_type": span.entity_type,
            "source": span.source,
            "start": span.start,
            "end": span.end,
            "score": round(span.score, 4),
            "placeholder": span.placeholder,
        }
        for span in mask_result.spans
    ]

    return {
        "sanitized_text": sanitized_text,
        "spans": spans,
        "entity_counts": dict(mask_result.entity_counts),
        "secrets_redacted": mask_result.secrets_redacted,
        "inspection_ms": round(max(0.0, inspection_ms), 2),
    }


@dataclass(frozen=True)
class InspectorJsonOutcome:
    """Successful JSON response produced by InspectorService."""

    status_code: int
    payload: dict[str, Any]


@dataclass(frozen=True)
class InspectorErrorOutcome:
    """Domain error translated by the HTTP adapter into an OpenAI-compatible error."""

    status_code: int
    code: str
    message: str


InspectorOutcome = InspectorJsonOutcome | InspectorErrorOutcome


class InspectorService:
    """Deep Live Redaction Inspector using only a PrivacyEngine adapter."""

    def __init__(
        self,
        *,
        privacy_engine: PrivacyEngine,
        privacy_timeout_seconds: float = 5.0,
    ) -> None:
        self._privacy_engine = privacy_engine
        self._privacy_timeout_seconds = privacy_timeout_seconds

    async def inspect(
        self,
        payload: Any,
        *,
        request_id: str | None = None,
    ) -> InspectorOutcome:
        """Validate, inspect, time, and assemble a Live Redaction Inspector response."""
        active_request_id = request_id or str(uuid.uuid4())
        try:
            inspect_req = parse_inspect_request(payload)
        except InspectorValidationError as exc:
            return InspectorErrorOutcome(
                status_code=400,
                code="invalid_request_error",
                message=str(exc),
            )

        inspect_started = time.perf_counter()
        try:
            mask_result = await asyncio.wait_for(
                asyncio.to_thread(
                    self._privacy_engine.mask_messages,
                    [{"role": "user", "content": inspect_req.text}],
                    strict_block_secrets=inspect_req.strict_block_secrets,
                ),
                timeout=self._privacy_timeout_seconds,
            )
        except SecretBlockedError as exc:
            logger.info("inspector_secret_blocked request_id=%s", active_request_id)
            return InspectorErrorOutcome(
                status_code=400,
                code="secret_blocked",
                message=str(exc),
            )
        except (TimeoutError, PrivacyEngineUnavailableError, Exception) as exc:  # noqa: BLE001
            logger.warning(
                "inspector_privacy_engine_failed request_id=%s error=%s",
                active_request_id,
                type(exc).__name__,
            )
            return InspectorErrorOutcome(
                status_code=503,
                code="privacy_engine_unavailable",
                message="Privacy inspection unavailable; request rejected (fail-closed).",
            )

        inspection_ms = (time.perf_counter() - inspect_started) * 1000
        return InspectorJsonOutcome(
            status_code=200,
            payload=build_inspect_response(mask_result, inspection_ms=inspection_ms),
        )
