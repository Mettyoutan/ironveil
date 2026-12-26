"""Integration tests for the OpenAI Python SDK Indonesian CS Bank demo script."""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from openai import OpenAI

from ironveil.app import create_app
from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import DefaultPrivacyEngine
from ironveil.upstream import UpstreamResponse, UpstreamStream
from ironveil.vault import InMemoryVault

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from demo_cs_bank import (  # noqa: E402
    SYNTHETIC_HARD_NEGATIVE_ORDER_ID,
    SYNTHETIC_NIK_FEMALE,
    SYNTHETIC_NIK_MALE,
    SYNTHETIC_NPWP,
    SYNTHETIC_PHONE_LOCAL,
    SYNTHETIC_PHONE_PLUS62,
    SYNTHETIC_SECRET,
    run_demo,
)

_SHARED_PRIVACY_ENGINE = DefaultPrivacyEngine()


class _EchoPlaceholderUpstream:
    """Deterministic OpenAI-compatible fake upstream that echoes placeholders."""

    def __init__(self) -> None:
        self.received_payloads: list[dict[str, Any]] = []

    async def chat_completions(self, payload: Mapping[str, Any]) -> UpstreamResponse:
        captured = dict(payload)
        self.received_payloads.append(captured)
        last_user = str(captured["messages"][-1]["content"])
        return UpstreamResponse(
            status_code=200,
            payload={
                "id": "chatcmpl-demo-nonstream",
                "object": "chat.completion",
                "created": 1735128000,
                "model": str(captured.get("model", "gpt-4o-mini")),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Ringkasan CS Bank: {last_user}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
            },
        )

    async def stream_chat_completions(
        self,
        payload: Mapping[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        captured = dict(payload)
        self.received_payloads.append(captured)
        model = str(captured.get("model", "gpt-4o-mini"))
        last_user = str(captured["messages"][-1]["content"])

        # Slice the masked upstream text into 5-char chunks to split placeholders across SSE frames.
        echo_text = f"Verifikasi CS Bank: {last_user}"
        pieces = [echo_text[i : i + 5] for i in range(0, len(echo_text), 5)]

        async def _lines() -> AsyncIterator[str]:
            for idx, piece in enumerate(pieces):
                chunk = {
                    "id": "chatcmpl-demo-stream",
                    "object": "chat.completion.chunk",
                    "created": 1735128000,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": piece}
                            if idx == 0
                            else {"content": piece},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}"
                yield ""
            yield "data: [DONE]"
            yield ""

        return UpstreamStream(status_code=200, lines=_lines())

    async def aclose(self) -> None:
        return None


def test_demo_cs_bank_runs_all_scenarios_via_openai_sdk() -> None:
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="CS Bank Demo",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
    )
    upstream = _EchoPlaceholderUpstream()
    vault = InMemoryVault()
    audit_logger = InMemoryAuditLogger()

    app = create_app(
        settings=Settings(readiness_timeout_seconds=0.1),
        readiness_checks={},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        privacy_engine=_SHARED_PRIVACY_ENGINE,
        audit_logger=audit_logger,
    )

    with TestClient(app, base_url="http://ironveil.test") as http_client:
        sdk_client = OpenAI(
            base_url="http://ironveil.test/v1",
            api_key=vkey.raw,
            http_client=http_client,
        )
        results = run_demo(sdk_client, model="gpt-4o-mini")

    assert len(results) == 3
    non_stream, streaming, secret_redaction = results

    # 1. Non-streaming Masking & Rehydration (+ hard-negative Order ID untouched)
    assert non_stream.entities_masked >= 3
    assert non_stream.secrets_redacted == 0
    assert non_stream.request_id
    assert SYNTHETIC_NIK_MALE in non_stream.content
    assert SYNTHETIC_NPWP in non_stream.content
    assert SYNTHETIC_PHONE_LOCAL in non_stream.content
    assert SYNTHETIC_HARD_NEGATIVE_ORDER_ID in non_stream.content
    assert "<IV_" not in non_stream.content

    upstream_non_stream = json.dumps(upstream.received_payloads[0])
    assert SYNTHETIC_NIK_MALE not in upstream_non_stream
    assert SYNTHETIC_NPWP not in upstream_non_stream
    assert SYNTHETIC_PHONE_LOCAL not in upstream_non_stream
    assert SYNTHETIC_HARD_NEGATIVE_ORDER_ID in upstream_non_stream
    assert "<IV_NIK_1>" in upstream_non_stream

    # 2. Streaming SSE Rehydration across split placeholder chunks
    assert streaming.is_streaming is True
    assert streaming.entities_masked >= 2
    assert streaming.secrets_redacted == 0
    assert SYNTHETIC_NIK_FEMALE in streaming.content
    assert SYNTHETIC_PHONE_PLUS62 in streaming.content
    assert "<IV_" not in streaming.content

    upstream_stream = json.dumps(upstream.received_payloads[1])
    assert SYNTHETIC_NIK_FEMALE not in upstream_stream
    assert SYNTHETIC_PHONE_PLUS62 not in upstream_stream

    # 3. One-way Secret Redaction (Secret never reaches upstream & never rehydrates)
    assert secret_redaction.entities_masked >= 1
    assert secret_redaction.secrets_redacted == 1
    assert SYNTHETIC_NIK_MALE in secret_redaction.content
    assert SYNTHETIC_SECRET not in secret_redaction.content
    assert "<REDACTED_SECRET_1>" in secret_redaction.content

    upstream_secret = json.dumps(upstream.received_payloads[2])
    assert SYNTHETIC_SECRET not in upstream_secret
    assert "<REDACTED_SECRET_1>" in upstream_secret

    # Ephemeral Vault must be empty after all requests finish
    assert vault.active_keys == []
    assert len(audit_logger.records) == 3
    assert all(rec.outcome == "masked" for rec in audit_logger.records)
