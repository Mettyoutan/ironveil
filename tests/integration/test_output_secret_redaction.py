"""HTTP integration tests for Output Secret Redaction (non-stream & SSE before Rehydration)."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from ironveil.privacy import MaskResult
from ironveil.upstream import FakeUpstream, UpstreamResponse
from tests.integration.harness import (
    SYNTHETIC_NIK,
    SYNTHETIC_SECRET,
    build_test_app,
    sample_completion,
    serialize_audit_record,
    sse_data_line,
)

LEAKED_API_KEY = "sk-proj-leakedOutputSecretKeyValue9876543210"
LEAKED_BEARER = "ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210"
LEAKED_DB_URI = "postgresql://svc:sup3rS3cr3tPass@db.internal:5432/ledger"


def _reassemble_sse_content(raw_sse: str) -> str:
    parts: list[str] = []
    for block in raw_sse.strip().split("\n\n"):
        line = block.strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        frame = json.loads(line.removeprefix("data: "))
        choices = frame.get("choices", [])
        if choices:
            parts.append(choices[0].get("delta", {}).get("content", ""))
    return "".join(parts)


def test_non_stream_redacts_leaked_secrets_promotes_outcome_and_keeps_ingress_header() -> None:
    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=sample_completion(
                f"API={LEAKED_API_KEY}, Auth: Bearer {LEAKED_BEARER}, DB={LEAKED_DB_URI}"
            ),
        )
    )
    harness = build_test_app(tenant_name="Output NonStream Tenant", upstream=upstream)
    original_messages = [{"role": "user", "content": "Tolong tampilkan konfigurasi koneksi."}]

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={"model": "gpt-4o-mini", "messages": original_messages},
        )

    assert resp.status_code == 200
    assert resp.headers["X-IronVeil-Entities-Masked"] == "0"
    assert resp.headers["X-IronVeil-Secrets-Redacted"] == "0"

    # Tenant Request must not be modified with canary tokens.
    assert len(upstream.received_payloads) == 1
    assert upstream.received_payloads[0]["messages"] == original_messages

    content = resp.json()["choices"][0]["message"]["content"]
    assert content == (
        "API=<REDACTED_SECRET_1>, Auth: Bearer <REDACTED_SECRET_2>, DB=<REDACTED_SECRET_3>"
    )
    assert LEAKED_API_KEY not in content
    assert LEAKED_BEARER not in content
    assert LEAKED_DB_URI not in content

    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.outcome == "masked"
    assert record.secrets_redacted == 3
    serialized = serialize_audit_record(record)
    assert LEAKED_API_KEY not in serialized
    assert LEAKED_BEARER not in serialized
    assert LEAKED_DB_URI not in serialized


def test_non_stream_combines_ingress_and_egress_secrets_and_preserves_personal_data() -> None:
    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=sample_completion(
                f"NIK <IV_NIK_1> terverifikasi. Bocor: {LEAKED_API_KEY} dan {LEAKED_DB_URI}"
            ),
        )
    )
    harness = build_test_app(tenant_name="Output Combined NonStream", upstream=upstream)

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": f"Cek NIK {SYNTHETIC_NIK} dengan key {SYNTHETIC_SECRET}",
                    }
                ],
            },
        )

    assert resp.status_code == 200
    assert resp.headers["X-IronVeil-Entities-Masked"] == "1"
    # Header strictly reports ingress redacted Secrets only.
    assert resp.headers["X-IronVeil-Secrets-Redacted"] == "1"

    content = resp.json()["choices"][0]["message"]["content"]
    assert content == (
        f"NIK {SYNTHETIC_NIK} terverifikasi. Bocor: <REDACTED_SECRET_1> dan <REDACTED_SECRET_2>"
    )
    assert harness.vault.active_keys == []

    record = harness.audit.records[0]
    assert record.outcome == "masked"
    # Audit Record accumulates ingress (1) + egress (2) = 3.
    assert record.secrets_redacted == 3


def test_non_stream_redacts_strictly_before_rehydration() -> None:
    secret_like_personal_data = "sk-proj-restoredPersonalDataValueMustStayIntact99"

    class _FixedMaskPrivacyEngine:
        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            return MaskResult(
                messages=[{"role": "user", "content": "Data <IV_CUSTOM_1>"}],
                mapping={"<IV_CUSTOM_1>": secret_like_personal_data},
                entity_counts={"CUSTOM": 1},
                total_entities_masked=1,
                secrets_redacted=0,
            )

        def is_ready(self) -> bool:
            return True

    upstream = FakeUpstream(
        response=UpstreamResponse(
            status_code=200,
            payload=sample_completion(f"Data <IV_CUSTOM_1>, leak {LEAKED_API_KEY}"),
        )
    )
    harness = build_test_app(
        tenant_name="Ordering Proof NonStream",
        privacy_engine=_FixedMaskPrivacyEngine(),
        upstream=upstream,
    )

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "cek"}]},
        )

    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert content == f"Data {secret_like_personal_data}, leak <REDACTED_SECRET_1>"
    assert harness.audit.records[0].secrets_redacted == 1


def test_sse_stream_redacts_split_secrets_promotes_outcome_and_keeps_ingress_header() -> None:
    stream_lines = [
        sse_data_line("API: sk-proj-leakedOutput", include_role=True),
        "",
        sse_data_line("SecretKeyValue9876543210, Bear"),
        "",
        sse_data_line(f"er {LEAKED_BEARER[:12]}"),
        "",
        sse_data_line(f"{LEAKED_BEARER[12:]} dan DB: postgresql://svc:"),
        "",
        sse_data_line("sup3rS3cr3tPass@db.internal:5432/ledger."),
        "",
        sse_data_line(None, finish_reason="stop"),
        "",
        "data: [DONE]",
        "",
    ]
    upstream = FakeUpstream(stream_lines=stream_lines)
    harness = build_test_app(tenant_name="Output SSE Tenant", upstream=upstream)
    original_messages = [{"role": "user", "content": "Stream konfigurasi."}]

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={"model": "gpt-4o-mini", "stream": True, "messages": original_messages},
        )

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["X-IronVeil-Entities-Masked"] == "0"
    assert resp.headers["X-IronVeil-Secrets-Redacted"] == "0"
    assert upstream.received_payloads[0]["messages"] == original_messages
    assert "data: [DONE]\n\n" in resp.text

    reassembled = _reassemble_sse_content(resp.text)
    assert reassembled == (
        "API: <REDACTED_SECRET_1>, Bearer <REDACTED_SECRET_2> dan DB: <REDACTED_SECRET_3>."
    )
    assert LEAKED_API_KEY not in resp.text
    assert LEAKED_BEARER not in resp.text
    assert LEAKED_DB_URI not in resp.text

    assert len(harness.audit.records) == 1
    record = harness.audit.records[0]
    assert record.is_streaming is True
    assert record.outcome == "masked"
    assert record.secrets_redacted == 3


def test_sse_stream_combines_rehydration_and_split_secret_redaction() -> None:
    stream_lines = [
        sse_data_line("NIK <IV_N", include_role=True),
        "",
        sse_data_line("IK_1> aman, tapi bocor sk-proj-leaked"),
        "",
        sse_data_line("OutputSecretKeyValue9876543210!"),
        "",
        sse_data_line(None, finish_reason="stop"),
        "",
        "data: [DONE]",
        "",
    ]
    upstream = FakeUpstream(stream_lines=stream_lines)
    harness = build_test_app(tenant_name="Output Combined SSE", upstream=upstream)

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Verifikasi NIK {SYNTHETIC_NIK} token {SYNTHETIC_SECRET}",
                    }
                ],
            },
        )

    assert resp.status_code == 200
    assert resp.headers["X-IronVeil-Entities-Masked"] == "1"
    # Header strictly reports ingress redacted Secrets only.
    assert resp.headers["X-IronVeil-Secrets-Redacted"] == "1"

    reassembled = _reassemble_sse_content(resp.text)
    assert reassembled == f"NIK {SYNTHETIC_NIK} aman, tapi bocor <REDACTED_SECRET_1>!"
    assert harness.vault.active_keys == []

    record = harness.audit.records[0]
    assert record.is_streaming is True
    assert record.outcome == "masked"
    # Ingress (1) + egress (1) = 2.
    assert record.secrets_redacted == 2


def test_sse_stream_redacts_strictly_before_rehydration() -> None:
    secret_like_personal_data = "sk-proj-restoredSsePersonalDataMustStayIntact99"

    class _FixedMaskPrivacyEngine:
        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            return MaskResult(
                messages=[{"role": "user", "content": "Data <IV_CUSTOM_1>"}],
                mapping={"<IV_CUSTOM_1>": secret_like_personal_data},
                entity_counts={"CUSTOM": 1},
                total_entities_masked=1,
                secrets_redacted=0,
            )

        def is_ready(self) -> bool:
            return True

    stream_lines = [
        sse_data_line("Data <IV_CUS", include_role=True),
        "",
        sse_data_line("TOM_1>, leak sk-proj-leakedOutput"),
        "",
        sse_data_line("SecretKeyValue9876543210"),
        "",
        sse_data_line(None, finish_reason="stop"),
        "",
        "data: [DONE]",
        "",
    ]
    upstream = FakeUpstream(stream_lines=stream_lines)
    harness = build_test_app(
        tenant_name="Ordering Proof SSE",
        privacy_engine=_FixedMaskPrivacyEngine(),
        upstream=upstream,
    )

    with TestClient(harness.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers=harness.auth_headers,
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "cek"}],
            },
        )

    assert resp.status_code == 200
    assert (
        _reassemble_sse_content(resp.text)
        == f"Data {secret_like_personal_data}, leak <REDACTED_SECRET_1>"
    )
    assert harness.audit.records[0].secrets_redacted == 1
