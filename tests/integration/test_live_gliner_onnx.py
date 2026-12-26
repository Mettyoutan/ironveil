"""Opt-in live GLiNER ONNX smoke verification tests.

Skipped during default offline pytest/CI runs. To run locally:
    uv sync --extra ner
    IRONVEIL_RUN_LIVE_ONNX_TESTS=1 uv run --extra ner pytest \
        tests/integration/test_live_gliner_onnx.py
"""

from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

from ironveil.config import Settings
from ironveil.privacy import DEFAULT_GLINER_MODEL_ID, GlinerOnnxDetector
from tests.integration.harness import (
    SYNTHETIC_ADDRESS,
    SYNTHETIC_NIK,
    SYNTHETIC_PERSON,
    EchoUpstream,
    build_test_app,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("IRONVEIL_RUN_LIVE_ONNX_TESTS") != "1",
    reason=(
        "Set IRONVEIL_RUN_LIVE_ONNX_TESTS=1 (after `uv sync --extra ner`) "
        "to run live GLiNER ONNX smoke tests."
    ),
)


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
        f"Nasabah bernama {SYNTHETIC_PERSON} berdomisili di {SYNTHETIC_ADDRESS}. "
        "Mohon verifikasi pembaruan buku tabungan."
    )
    spans = detector.detect(prompt)

    entity_types = {span.entity_type for span in spans}
    assert "PERSON" in entity_types, f"Expected PERSON in live ONNX spans: {spans}"
    assert "ADDRESS" in entity_types, f"Expected ADDRESS in live ONNX spans: {spans}"
    assert all(span.source == "neural_ner" for span in spans)
    assert any(SYNTHETIC_PERSON in span.text for span in spans if span.entity_type == "PERSON")
    assert any("Sudirman" in span.text for span in spans if span.entity_type == "ADDRESS")


def test_live_gliner_onnx_end_to_end_proxy_masking_and_rehydration() -> None:
    upstream = EchoUpstream()
    harness = build_test_app(
        tenant_name="Live ONNX Smoke Tenant",
        settings=_live_onnx_settings(),
        upstream=upstream,
        privacy_engine=None,
    )

    prompt = (
        f"Nama saya {SYNTHETIC_PERSON}, alamat di {SYNTHETIC_ADDRESS}, dan NIK {SYNTHETIC_NIK}."
    )

    with TestClient(harness.app) as client:
        ready_resp = client.get("/ready")
        chat_resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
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
    assert SYNTHETIC_PERSON not in egress
    assert "Sudirman" not in egress
    assert SYNTHETIC_NIK not in egress
    assert "<IV_PERSON_1>" in egress
    assert "<IV_ADDRESS_1>" in egress
    assert "<IV_NIK_1>" in egress

    reply = chat_resp.json()["choices"][0]["message"]["content"]
    assert reply == f"Echo: {prompt}"
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 1
    assert harness.audit.records[0].outcome == "masked"
    assert harness.audit.records[0].entity_counts.get("PERSON", 0) >= 1
    assert harness.audit.records[0].entity_counts.get("ADDRESS", 0) >= 1
    assert harness.audit.records[0].entity_counts.get("NIK", 0) == 1
