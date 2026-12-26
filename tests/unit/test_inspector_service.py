"""Direct module-seam unit tests for InspectorService using only a PrivacyEngine adapter."""

from __future__ import annotations

from typing import Any

import pytest

from ironveil.inspector import (
    InspectorErrorOutcome,
    InspectorJsonOutcome,
    InspectorService,
)
from ironveil.privacy import (
    DefaultPrivacyEngine,
    DeterministicIndonesianDetector,
    FakeNeuralNerDetector,
    MaskResult,
    PrivacyEngineUnavailableError,
)

_SHARED_DETECTOR = DeterministicIndonesianDetector()

# 100% synthetic Indonesian test fixtures (never real Personal Data or Secrets)
_SYNTHETIC_PERSON = "Budi Santoso"
_SYNTHETIC_ADDRESS = "Jl. Sudirman No. 45, Jakarta Selatan"
_SYNTHETIC_NIK = "3273011508950001"
_SYNTHETIC_SECRET = "sk-proj-syntheticInspectorKey1234567890abcd"


async def test_inspect_masks_personal_data_redacts_secrets_and_reports_latency() -> None:
    engine = DefaultPrivacyEngine(
        detector=_SHARED_DETECTOR,
        neural_detector=FakeNeuralNerDetector(
            entities={
                _SYNTHETIC_PERSON: "PERSON",
                _SYNTHETIC_ADDRESS: "ADDRESS",
            }
        ),
    )
    service = InspectorService(privacy_engine=engine, privacy_timeout_seconds=5.0)
    text = (
        f"Nama {_SYNTHETIC_PERSON}, NIK {_SYNTHETIC_NIK}, "
        f"alamat {_SYNTHETIC_ADDRESS}, token {_SYNTHETIC_SECRET}."
    )

    outcome = await service.inspect({"text": text})

    assert isinstance(outcome, InspectorJsonOutcome)
    assert outcome.status_code == 200
    assert outcome.payload["sanitized_text"] == (
        "Nama <IV_PERSON_1>, NIK <IV_NIK_1>, alamat <IV_ADDRESS_1>, token <REDACTED_SECRET_1>."
    )
    assert outcome.payload["entity_counts"] == {"PERSON": 1, "NIK": 1, "ADDRESS": 1}
    assert outcome.payload["secrets_redacted"] == 1
    assert isinstance(outcome.payload["inspection_ms"], int | float)
    assert outcome.payload["inspection_ms"] >= 0.0
    assert len(outcome.payload["spans"]) == 4


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "an", "object"],
        None,
        {},
        {"text": 12345},
        {"text": "Halo", "strict_block_secrets": "yes"},
    ],
)
async def test_inspect_invalid_payload_returns_400_without_calling_engine(
    payload: Any,
) -> None:
    class _SpyEngine:
        called = False

        def is_ready(self) -> bool:
            return True

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            self.called = True
            return MaskResult(messages=messages)

    spy = _SpyEngine()
    service = InspectorService(privacy_engine=spy, privacy_timeout_seconds=5.0)

    outcome = await service.inspect(payload)

    assert isinstance(outcome, InspectorErrorOutcome)
    assert outcome.status_code == 400
    assert outcome.code == "invalid_request_error"
    assert spy.called is False


async def test_inspect_strict_block_secrets_returns_400() -> None:
    engine = DefaultPrivacyEngine(detector=_SHARED_DETECTOR)
    service = InspectorService(privacy_engine=engine, privacy_timeout_seconds=5.0)

    outcome = await service.inspect(
        {
            "text": f"Debug key {_SYNTHETIC_SECRET}",
            "strict_block_secrets": True,
        }
    )

    assert isinstance(outcome, InspectorErrorOutcome)
    assert outcome.status_code == 400
    assert outcome.code == "secret_blocked"


@pytest.mark.parametrize(
    ("detector", "timeout_seconds"),
    [
        (FakeNeuralNerDetector(error=RuntimeError("onnx crash")), 5.0),
        (FakeNeuralNerDetector(delay_seconds=0.25), 0.05),
        (FakeNeuralNerDetector(ready=False), 5.0),
    ],
)
async def test_inspect_privacy_engine_failure_or_timeout_fails_closed_with_503(
    detector: FakeNeuralNerDetector,
    timeout_seconds: float,
) -> None:
    engine = DefaultPrivacyEngine(detector=_SHARED_DETECTOR, neural_detector=detector)
    service = InspectorService(
        privacy_engine=engine,
        privacy_timeout_seconds=timeout_seconds,
    )

    outcome = await service.inspect({"text": f"Halo {_SYNTHETIC_PERSON}"})

    assert isinstance(outcome, InspectorErrorOutcome)
    assert outcome.status_code == 503
    assert outcome.code == "privacy_engine_unavailable"


async def test_inspect_unavailable_error_from_engine_fails_closed_with_503() -> None:
    class _UnavailableEngine:
        def is_ready(self) -> bool:
            return False

        def mask_messages(
            self,
            messages: list[dict[str, Any]],
            *,
            strict_block_secrets: bool = False,
        ) -> MaskResult:
            raise PrivacyEngineUnavailableError("engine unavailable")

    service = InspectorService(
        privacy_engine=_UnavailableEngine(),
        privacy_timeout_seconds=5.0,
    )

    outcome = await service.inspect({"text": "Halo dunia"})

    assert isinstance(outcome, InspectorErrorOutcome)
    assert outcome.status_code == 503
    assert outcome.code == "privacy_engine_unavailable"


async def test_inspect_reports_positive_latency_for_delayed_engine() -> None:
    engine = DefaultPrivacyEngine(
        detector=_SHARED_DETECTOR,
        neural_detector=FakeNeuralNerDetector(delay_seconds=0.05),
    )
    service = InspectorService(privacy_engine=engine, privacy_timeout_seconds=5.0)

    outcome = await service.inspect({"text": "Halo dunia"})

    assert isinstance(outcome, InspectorJsonOutcome)
    assert outcome.status_code == 200
    assert outcome.payload["inspection_ms"] >= 30.0
