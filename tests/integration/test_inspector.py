"""HTTP integration tests for the env-gated Live Redaction Inspector (/inspector)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from ironveil.config import Settings
from ironveil.inspector import INSPECTOR_PRESETS
from ironveil.privacy import FakeNeuralNerDetector
from tests.integration.harness import (
    SYNTHETIC_ADDRESS,
    SYNTHETIC_NIK,
    SYNTHETIC_PERSON,
    SYNTHETIC_SECRET,
    build_test_app,
)


def test_inspector_routes_return_404_when_disabled_by_default() -> None:
    assert Settings().inspector_enabled is False
    harness = build_test_app(inspector_enabled=False)

    with TestClient(harness.app) as client:
        get_resp = client.get("/inspector")
        post_resp = client.post("/inspector/inspect", json={"text": "Halo dunia"})

    assert get_resp.status_code == 404
    assert post_resp.status_code == 404
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


def test_get_inspector_returns_self_contained_html_ui_when_enabled() -> None:
    harness = build_test_app(inspector_enabled=True)

    with TestClient(harness.app) as client:
        response = client.get("/inspector")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html = response.text
    assert "<html" in html.lower()
    assert "/inspector/inspect" in html
    assert "strict_block_secrets" in html
    assert "CS Bank" in html
    assert "Secret" in html
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


def test_post_inspector_inspect_returns_sanitized_text_spans_and_zero_side_effects() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            SYNTHETIC_PERSON: "PERSON",
            SYNTHETIC_ADDRESS: "ADDRESS",
        }
    )
    harness = build_test_app(
        inspector_enabled=True,
        neural_detector=ner,
    )
    text = (
        f"Nama {SYNTHETIC_PERSON}, NIK {SYNTHETIC_NIK}, "
        f"alamat {SYNTHETIC_ADDRESS}, token {SYNTHETIC_SECRET}."
    )

    with TestClient(harness.app) as client:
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
        "PERSON": (SYNTHETIC_PERSON, "neural_ner", "<IV_PERSON_1>"),
        "NIK": (SYNTHETIC_NIK, "deterministic", "<IV_NIK_1>"),
        "ADDRESS": (SYNTHETIC_ADDRESS, "neural_ner", "<IV_ADDRESS_1>"),
        "SECRET": (SYNTHETIC_SECRET, "secret", "<REDACTED_SECRET_1>"),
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

    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


def test_post_inspector_inspect_strict_block_secrets_returns_400() -> None:
    harness = build_test_app(inspector_enabled=True)

    with TestClient(harness.app) as client:
        response = client.post(
            "/inspector/inspect",
            json={
                "text": f"Debug key {SYNTHETIC_SECRET}",
                "strict_block_secrets": True,
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "secret_blocked"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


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
    harness = build_test_app(inspector_enabled=True)

    with TestClient(harness.app) as client:
        response = client.post("/inspector/inspect", **kwargs)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request_error"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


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
    harness = build_test_app(
        inspector_enabled=True,
        neural_detector=detector,
        privacy_timeout_seconds=timeout_seconds,
    )

    with TestClient(harness.app) as client:
        response = client.post("/inspector/inspect", json={"text": f"Halo {SYNTHETIC_PERSON}"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "privacy_engine_unavailable"
    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []


def test_inspector_synthetic_presets_inspect_cleanly() -> None:
    harness = build_test_app(inspector_enabled=True)
    presets_by_id = {preset.id: preset for preset in INSPECTOR_PRESETS}

    with TestClient(harness.app) as client:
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

    assert harness.upstream.received_payloads == []
    assert harness.vault.active_keys == []
    assert harness.audit.records == []
