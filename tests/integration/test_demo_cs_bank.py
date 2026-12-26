"""Integration tests for the OpenAI Python SDK Indonesian CS Bank demo script."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from openai import OpenAI

from demo_cs_bank import (
    SYNTHETIC_HARD_NEGATIVE_ORDER_ID,
    SYNTHETIC_NIK_FEMALE,
    SYNTHETIC_NIK_MALE,
    SYNTHETIC_NPWP,
    SYNTHETIC_PHONE_LOCAL,
    SYNTHETIC_PHONE_PLUS62,
    SYNTHETIC_SECRET,
    run_demo,
)
from tests.integration.harness import EchoUpstream, build_test_app


def test_demo_cs_bank_runs_all_scenarios_via_openai_sdk() -> None:
    upstream = EchoUpstream(
        non_stream_prefix="Ringkasan CS Bank: ",
        stream_prefix="Verifikasi CS Bank: ",
    )
    harness = build_test_app(upstream=upstream)

    with TestClient(harness.app, base_url="http://ironveil.test") as http_client:
        sdk_client = OpenAI(
            base_url="http://ironveil.test/v1",
            api_key=harness.virtual_key.raw,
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
    assert harness.vault.active_keys == []
    assert len(harness.audit.records) == 3
    assert all(rec.outcome == "masked" for rec in harness.audit.records)
