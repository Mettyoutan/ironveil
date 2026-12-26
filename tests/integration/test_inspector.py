"""HTTP integration tests for the env-gated Live Redaction Inspector (/inspector)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ironveil.app import create_app
from ironveil.audit import InMemoryAuditLogger
from ironveil.auth import InMemoryTenantRepository
from ironveil.config import Settings
from ironveil.inspector import INSPECTOR_PRESETS
from ironveil.privacy import (
    DefaultPrivacyEngine,
    DeterministicIndonesianDetector,
    FakeNeuralNerDetector,
    NeuralNerDetector,
    PrivacyEngine,
)
from ironveil.upstream import FakeUpstream, UpstreamResponse
from ironveil.vault import InMemoryVault

_SHARED_DETECTOR = DeterministicIndonesianDetector()

# 100% synthetic Indonesian test fixtures (never real Personal Data or Secrets)
_SYNTHETIC_PERSON = "Budi Santoso"
_SYNTHETIC_ADDRESS = "Jl. Sudirman No. 45, Jakarta Selatan"
_SYNTHETIC_NIK = "3273011508950001"
_SYNTHETIC_SECRET = "sk-proj-syntheticInspectorKey1234567890abcd"


def _build_app(
    *,
    inspector_enabled: bool = False,
    neural_detector: NeuralNerDetector | None = None,
    privacy_engine: PrivacyEngine | None = None,
    privacy_timeout_seconds: float = 5.0,
) -> tuple[FastAPI, FakeUpstream, InMemoryVault, InMemoryAuditLogger]:
    fake_upstream = FakeUpstream(
        response=UpstreamResponse(status_code=200, payload={"id": "unused"})
    )
    vault = InMemoryVault()
    audit = InMemoryAuditLogger()

    async def ok() -> bool:
        return True

    engine = privacy_engine or DefaultPrivacyEngine(
        detector=_SHARED_DETECTOR,
        neural_detector=neural_detector,
    )

    app = create_app(
        settings=Settings(
            inspector_enabled=inspector_enabled,
            readiness_timeout_seconds=0.1,
            privacy_timeout_seconds=privacy_timeout_seconds,
        ),
        readiness_checks={"postgres": ok, "redis": ok},
        tenant_repository=InMemoryTenantRepository([]),
        upstream_client=fake_upstream,
        ephemeral_vault=vault,
        privacy_engine=engine,
        audit_logger=audit,
    )
    return app, fake_upstream, vault, audit


def test_inspector_routes_return_404_when_disabled_by_default() -> None:
    assert Settings().inspector_enabled is False
    app, fake_upstream, vault, audit = _build_app(inspector_enabled=False)

    with TestClient(app) as client:
        get_resp = client.get("/inspector")
        post_resp = client.post("/inspector/inspect", json={"text": "Halo dunia"})

    assert get_resp.status_code == 404
    assert post_resp.status_code == 404
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


def test_get_inspector_returns_self_contained_html_ui_when_enabled() -> None:
    app, fake_upstream, vault, audit = _build_app(inspector_enabled=True)

    with TestClient(app) as client:
        response = client.get("/inspector")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    assert "<html" in html.lower()
    assert "/inspector/inspect" in html
    assert "strict_block_secrets" in html
    assert "CS Bank" in html
    assert "Secret" in html
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


def test_post_inspector_inspect_returns_sanitized_text_spans_and_zero_side_effects() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            _SYNTHETIC_PERSON: "PERSON",
            _SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    app, fake_upstream, vault, audit = _build_app(
        inspector_enabled=True,
        neural_detector=ner,
    )
    text = (
        f"Nama {_SYNTHETIC_PERSON}, NIK {_SYNTHETIC_NIK}, "
        f"alamat {_SYNTHETIC_ADDRESS}, token {_SYNTHETIC_SECRET}."
    )

    with TestClient(app) as client:
        response = client.post("/inspector/inspect", json={"text": text})

    assert response.status_code == 200
    body = response.json()
    assert body["sanitized_text"] == (
        "Nama <IV_PERSON_1>, NIK <IV_NIK_1>, alamat <IV_ADDRESS_1>, token <REDACTED_SECRET_1>."
    )
    assert body["entity_counts"] == {"PERSON": 1, "NIK": 1, "ADDRESS": 1}
    assert body["secrets_redacted"] == 1
    assert isinstance(body["inspection_ms"], int | float)
    assert body["inspection_ms"] >= 0

    spans = body["spans"]
    assert len(spans) == 4
    expected_entities = {
        "PERSON": (_SYNTHETIC_PERSON, "neural_ner", "<IV_PERSON_1>"),
        "NIK": (_SYNTHETIC_NIK, "deterministic", "<IV_NIK_1>"),
        "ADDRESS": (_SYNTHETIC_ADDRESS, "neural_ner", "<IV_ADDRESS_1>"),
        "SECRET": (_SYNTHETIC_SECRET, "secret", "<REDACTED_SECRET_1>"),
    }
    for span in spans:
        assert set(span.keys()) == {
            "entity_type",
            "source",
            "start",
            "end",
            "score",
            "placeholder",
        }
        expected_text, expected_source, expected_placeholder = expected_entities[
            span["entity_type"]
        ]
        assert text[span["start"] : span["end"]] == expected_text
        assert span["source"] == expected_source
        assert span["placeholder"] == expected_placeholder
        assert isinstance(span["score"], int | float)
        assert 0.0 <= span["score"] <= 1.0

    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


def test_post_inspector_inspect_strict_block_secrets_returns_400() -> None:
    app, fake_upstream, vault, audit = _build_app(inspector_enabled=True)

    with TestClient(app) as client:
        response = client.post(
            "/inspector/inspect",
            json={
                "text": f"Debug key {_SYNTHETIC_SECRET}",
                "strict_block_secrets": True,
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "secret_blocked"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"content": "{malformed-json", "headers": {"Content-Type": "application/json"}},),
        ({"json": ["not", "an", "object"]},),
        ({"json": {}},),
        ({"json": {"text": 12345}},),
        ({"json": {"text": "Halo", "strict_block_secrets": "yes"}},),
    ],
)
def test_post_inspector_inspect_invalid_payload_returns_400(kwargs: dict[str, Any]) -> None:
    app, fake_upstream, vault, audit = _build_app(inspector_enabled=True)

    with TestClient(app) as client:
        response = client.post("/inspector/inspect", **kwargs)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request_error"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


@pytest.mark.parametrize(
    ("detector", "timeout_seconds"),
    [
        (FakeNeuralNerDetector(error=RuntimeError("onnx crash")), 5.0),
        (FakeNeuralNerDetector(delay_seconds=0.25), 0.05),
        (FakeNeuralNerDetector(ready=False), 5.0),
    ],
)
def test_post_inspector_inspect_privacy_engine_failure_returns_503(
    detector: FakeNeuralNerDetector,
    timeout_seconds: float,
) -> None:
    app, fake_upstream, vault, audit = _build_app(
        inspector_enabled=True,
        neural_detector=detector,
        privacy_timeout_seconds=timeout_seconds,
    )

    with TestClient(app) as client:
        response = client.post("/inspector/inspect", json={"text": f"Halo {_SYNTHETIC_PERSON}"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []


def test_inspector_synthetic_presets_inspect_cleanly() -> None:
    app, fake_upstream, vault, audit = _build_app(inspector_enabled=True)
    presets_by_id = {preset.id: preset for preset in INSPECTOR_PRESETS}

    with TestClient(app) as client:
        cs_resp = client.post("/inspector/inspect", json={"text": presets_by_id["cs_bank"].text})
        sec_resp = client.post(
            "/inspector/inspect", json={"text": presets_by_id["leaked_secret"].text}
        )
        neg_resp = client.post(
            "/inspector/inspect", json={"text": presets_by_id["hard_negative"].text}
        )

    assert cs_resp.status_code == 200
    assert cs_resp.json()["entity_counts"].get("NIK", 0) >= 1
    assert cs_resp.json()["entity_counts"].get("PHONE", 0) >= 1

    assert sec_resp.status_code == 200
    assert sec_resp.json()["secrets_redacted"] >= 1

    assert neg_resp.status_code == 200
    assert neg_resp.json()["spans"] == []
    assert neg_resp.json()["entity_counts"] == {}
    assert neg_resp.json()["secrets_redacted"] == 0

    assert fake_upstream.received_payloads == []
    assert vault.active_keys == []
    assert audit.records == []
