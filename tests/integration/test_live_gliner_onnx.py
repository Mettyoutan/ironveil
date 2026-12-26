"""Opt-in live GLiNER ONNX smoke verification tests.

Skipped during default offline pytest/CI runs. To run locally:
    uv sync --extra ner
    IRONVEIL_RUN_LIVE_ONNX_TESTS=1 uv run --extra ner pytest \
        tests/integration/test_live_gliner_onnx.py
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository, Tenant, generate_virtual_key
from ironveil.config import Settings
from ironveil.privacy import DEFAULT_GLINER_MODEL_ID, GlinerOnnxDetector
from ironveil.upstream import UpstreamResponse, UpstreamStream
from ironveil.vault import InMemoryVault

# 100% synthetic Indonesian fixtures (never real Personal Data)
_SYNTHETIC_PERSON = "Budi Santoso"
_SYNTHETIC_ADDRESS = "Jl. Sudirman No. 45, Jakarta Selatan"
_SYNTHETIC_NIK = "3273011508950001"

pytestmark = pytest.mark.skipif(
    os.environ.get("IRONVEIL_RUN_LIVE_ONNX_TESTS") != "1",
    reason=(
        "Set IRONVEIL_RUN_LIVE_ONNX_TESTS=1 (after `uv sync --extra ner`) "
        "to run live GLiNER ONNX smoke tests."
    ),
)


class _EchoMaskedUpstream:
    """In-memory upstream that records received payloads and echoes the masked user message."""

    def __init__(self) -> None:
        self.received_payloads: list[dict[str, Any]] = []

    async def chat_completions(self, payload: Mapping[str, Any]) -> UpstreamResponse:
        copied = dict(payload)
        self.received_payloads.append(copied)
        last_user = str(payload["messages"][-1]["content"])
        return UpstreamResponse(
            status_code=200,
            payload={
                "id": "chatcmpl-live-onnx-smoke",
                "object": "chat.completion",
                "created": 1735128000,
                "model": str(payload.get("model", "gpt-4o-mini")),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Echo: {last_user}"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def stream_chat_completions(
        self,
        payload: Mapping[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


def _live_onnx_settings() -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        ner_onnx_enabled=True,
        ner_onnx_model_id=os.environ.get("NER_ONNX_MODEL_ID", DEFAULT_GLINER_MODEL_ID),
        ner_onnx_model_path=os.environ.get("NER_ONNX_MODEL_PATH") or None,
        ner_onnx_threshold=float(os.environ.get("NER_ONNX_THRESHOLD", "0.5")),
        privacy_timeout_seconds=15.0,
        readiness_timeout_seconds=5.0,
    )


def test_live_gliner_onnx_detects_synthetic_indonesian_person_and_address() -> None:
    cfg = _live_onnx_settings()
    detector = GlinerOnnxDetector(
        model_id=cfg.ner_onnx_model_id,
        model_path=cfg.ner_onnx_model_path,
        threshold=cfg.ner_onnx_threshold,
    )
    assert detector.is_ready() is True

    prompt = (
        f"Nasabah bernama {_SYNTHETIC_PERSON} berdomisili di {_SYNTHETIC_ADDRESS}. "
        "Mohon verifikasi pembaruan buku tabungan."
    )
    spans = detector.detect(prompt)

    entity_types = {span.entity_type for span in spans}
    assert "PERSON" in entity_types, f"Expected PERSON in live ONNX spans: {spans}"
    assert "ADDRESS" in entity_types, f"Expected ADDRESS in live ONNX spans: {spans}"
    assert all(span.source == "neural_ner" for span in spans)
    assert any(_SYNTHETIC_PERSON in span.text for span in spans if span.entity_type == "PERSON")
    assert any("Sudirman" in span.text for span in spans if span.entity_type == "ADDRESS")


def test_live_gliner_onnx_end_to_end_proxy_masking_and_rehydration() -> None:
    cfg = _live_onnx_settings()
    vkey = generate_virtual_key()
    tenant = Tenant(
        id=uuid.uuid4(),
        name="Live ONNX Smoke Tenant",
        api_key_hash=vkey.key_hash,
        api_key_prefix=vkey.key_prefix,
        is_active=True,
    )
    upstream = _EchoMaskedUpstream()
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    app = create_app(
        settings=cfg,
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([tenant]),
        upstream_client=upstream,
        ephemeral_vault=vault,
        audit_logger=audit,
    )

    prompt = (
        f"Nama saya {_SYNTHETIC_PERSON}, alamat di {_SYNTHETIC_ADDRESS}, dan NIK {_SYNTHETIC_NIK}."
    )

    with TestClient(app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {vkey.raw}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    assert ready_resp.status_code == 200
    assert ready_resp.json()["checks"]["privacy_engine"] == "ok"

    assert chat_resp.status_code == 200
    assert len(upstream.received_payloads) == 1
    egress = json.dumps(upstream.received_payloads[0])
    assert _SYNTHETIC_PERSON not in egress
    assert "Sudirman" not in egress
    assert _SYNTHETIC_NIK not in egress
    assert "<IV_PERSON_1>" in egress
    assert "<IV_ADDRESS_1>" in egress
    assert "<IV_NIK_1>" in egress

    reply = chat_resp.json()["choices"][0]["message"]["content"]
    assert reply == f"Echo: {prompt}"
    assert vault.active_keys == []
    assert len(audit.records) == 1
    assert audit.records[0].outcome == "masked"
    assert audit.records[0].entity_counts.get("PERSON", 0) >= 1
    assert audit.records[0].entity_counts.get("ADDRESS", 0) >= 1
    assert audit.records[0].entity_counts.get("NIK", 0) == 1
