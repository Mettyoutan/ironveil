"""Unit tests for Layer 2 Neural NER seam, parallel execution, and overlap precedence."""

from __future__ import annotations

import copy
import logging
import threading
import time
from typing import Any

import pytest

from ironveil.privacy import (
    DefaultPrivacyEngine,
    DetectedSpan,
    DeterministicIndonesianDetector,
    FakeNeuralNerDetector,
    PrivacyEngineUnavailableError,
)


def test_masks_person_and_address_across_all_roles_with_consistent_placeholders() -> None:
    ner = FakeNeuralNerDetector(
        entities={
            "Budi Santoso": "PERSON",
            "Siti Rahayu": "PERSON",
            "Jl. Sudirman No. 45, Jakarta Selatan": "ADDRESS",
        }
    )
    engine = DefaultPrivacyEngine(neural_detector=ner)

    original = [
        {
            "role": "system",
            "content": "Bantu nasabah Budi Santoso terkait rekeningnya.",
        },
        {
            "role": "user",
            "content": (
                "Saya Budi Santoso, NIK 3273011508950001, alamat "
                "Jl. Sudirman No. 45, Jakarta Selatan. Istri saya Siti Rahayu."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "Baik Bapak Budi Santoso, surat dikirim ke Jl. Sudirman No. 45, Jakarta Selatan."
            ),
        },
    ]
    snapshot = copy.deepcopy(original)

    result = engine.mask_messages(original)

    assert original == snapshot
    assert result.messages == [
        {
            "role": "system",
            "content": "Bantu nasabah <IV_PERSON_1> terkait rekeningnya.",
        },
        {
            "role": "user",
            "content": (
                "Saya <IV_PERSON_1>, NIK <IV_NIK_1>, alamat <IV_ADDRESS_1>. "
                "Istri saya <IV_PERSON_2>."
            ),
        },
        {
            "role": "assistant",
            "content": "Baik Bapak <IV_PERSON_1>, surat dikirim ke <IV_ADDRESS_1>.",
        },
    ]
    assert result.mapping == {
        "<IV_PERSON_1>": "Budi Santoso",
        "<IV_NIK_1>": "3273011508950001",
        "<IV_ADDRESS_1>": "Jl. Sudirman No. 45, Jakarta Selatan",
        "<IV_PERSON_2>": "Siti Rahayu",
    }
    assert result.entity_counts == {"PERSON": 4, "NIK": 1, "ADDRESS": 2}
    assert result.total_entities_masked == 7
    assert result.secrets_redacted == 0


def test_overlap_precedence_prefers_secret_and_deterministic_over_higher_score_neural_ner() -> None:
    nik = "3273011508950001"
    phone = "0812-3456-7890"
    secret = "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"
    # Bare NIK (score 0.70) and bare phone (score 0.75) without context boost,
    # overlapped by neural_ner spans with much higher confidence (0.99).
    text = f"Data Budi Santoso {nik} {phone} {secret}."

    def overlapping_neural_spans(src: str) -> list[DetectedSpan]:
        nik_start = src.index(nik)
        phone_start = src.index(phone)
        secret_start = src.index(secret)
        budi_start = src.index("Budi Santoso")
        return [
            # Higher confidence & wider span overlapping Layer 1 NIK (score 0.70)
            DetectedSpan(
                entity_type="ADDRESS",
                start=nik_start,
                end=nik_start + len(nik),
                score=0.99,
                text=nik,
                source="neural_ner",
            ),
            # Higher confidence overlapping Layer 1 PHONE (score 0.75)
            DetectedSpan(
                entity_type="PERSON",
                start=phone_start,
                end=phone_start + len(phone),
                score=0.99,
                text=phone,
                source="neural_ner",
            ),
            # Higher confidence overlapping Layer 1 Secret
            DetectedSpan(
                entity_type="PERSON",
                start=secret_start,
                end=secret_start + len(secret),
                score=0.999,
                text=secret,
                source="neural_ner",
            ),
            # Non-overlapping genuine Layer 2 PERSON
            DetectedSpan(
                entity_type="PERSON",
                start=budi_start,
                end=budi_start + len("Budi Santoso"),
                score=0.82,
                text="Budi Santoso",
                source="neural_ner",
            ),
        ]

    engine = DefaultPrivacyEngine(
        neural_detector=FakeNeuralNerDetector(spans_fn=overlapping_neural_spans)
    )
    result = engine.mask_messages([{"role": "user", "content": text}])

    assert result.messages[0]["content"] == (
        "Data <IV_PERSON_1> <IV_NIK_1> <IV_PHONE_1> <REDACTED_SECRET_1>."
    )
    assert result.mapping == {
        "<IV_PERSON_1>": "Budi Santoso",
        "<IV_NIK_1>": nik,
        "<IV_PHONE_1>": phone,
    }
    assert result.entity_counts == {"PERSON": 1, "NIK": 1, "PHONE": 1}
    assert result.total_entities_masked == 3
    assert result.secrets_redacted == 1


def test_layer1_and_layer2_execute_concurrently() -> None:
    barrier = threading.Barrier(2, timeout=2.0)

    class BarrierDeterministicDetector(DeterministicIndonesianDetector):
        def detect(self, text: str) -> list[DetectedSpan]:
            barrier.wait()
            return super().detect(text)

    def barrier_neural(text: str) -> list[DetectedSpan]:
        barrier.wait()
        start = text.index("Budi Santoso")
        return [
            DetectedSpan(
                entity_type="PERSON",
                start=start,
                end=start + len("Budi Santoso"),
                score=0.91,
                text="Budi Santoso",
                source="neural_ner",
            )
        ]

    engine = DefaultPrivacyEngine(
        detector=BarrierDeterministicDetector(),
        neural_detector=FakeNeuralNerDetector(spans_fn=barrier_neural),
    )

    result = engine.mask_messages(
        [{"role": "user", "content": "Nama Budi Santoso NIK 3273011508950001."}]
    )

    assert result.messages[0]["content"] == "Nama <IV_PERSON_1> NIK <IV_NIK_1>."
    assert result.entity_counts == {"PERSON": 1, "NIK": 1}


def test_neural_ner_error_propagates_as_privacy_engine_unavailable() -> None:
    engine = DefaultPrivacyEngine(
        neural_detector=FakeNeuralNerDetector(error=RuntimeError("onnx runtime crash"))
    )

    with pytest.raises(PrivacyEngineUnavailableError):
        engine.mask_messages([{"role": "user", "content": "Halo Budi Santoso."}])


def test_privacy_engine_readiness_delegates_to_neural_detector() -> None:
    detector = DeterministicIndonesianDetector()
    assert DefaultPrivacyEngine(detector=detector).is_ready() is True
    assert (
        DefaultPrivacyEngine(
            detector=detector,
            neural_detector=FakeNeuralNerDetector(ready=True),
        ).is_ready()
        is True
    )
    assert (
        DefaultPrivacyEngine(
            detector=detector,
            neural_detector=FakeNeuralNerDetector(ready=False),
        ).is_ready()
        is False
    )


def test_privacy_engine_readiness_logs_warning_when_neural_probe_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class BrokenReadyNeuralDetector(FakeNeuralNerDetector):
        def is_ready(self) -> bool:
            raise RuntimeError("onnx session probe failed")

    engine = DefaultPrivacyEngine(
        detector=DeterministicIndonesianDetector(),
        neural_detector=BrokenReadyNeuralDetector(),
    )

    with caplog.at_level(logging.WARNING, logger="ironveil.privacy"):
        assert engine.is_ready() is False

    assert len(caplog.records) == 1
    assert "privacy_engine_readiness_check_failed" in caplog.records[0].getMessage()
    assert "RuntimeError" in caplog.records[0].getMessage()


def test_unready_neural_detector_fails_closed_in_mask_messages() -> None:
    engine = DefaultPrivacyEngine(
        detector=DeterministicIndonesianDetector(),
        neural_detector=FakeNeuralNerDetector(ready=False),
    )

    with pytest.raises(PrivacyEngineUnavailableError):
        engine.mask_messages([{"role": "user", "content": "Halo Budi Santoso."}])


def test_parallel_detection_surfaces_exception_without_waiting_for_slow_peer() -> None:
    release_slow_layer = threading.Event()

    class SlowDeterministicDetector(DeterministicIndonesianDetector):
        def detect(self, text: str) -> list[DetectedSpan]:
            release_slow_layer.wait(timeout=5.0)
            return super().detect(text)

    engine = DefaultPrivacyEngine(
        detector=SlowDeterministicDetector(),
        neural_detector=FakeNeuralNerDetector(error=RuntimeError("fast failure")),
    )

    t0 = time.perf_counter()
    try:
        with pytest.raises(PrivacyEngineUnavailableError):
            engine.mask_messages([{"role": "user", "content": "Halo Budi Santoso."}])
        elapsed = time.perf_counter() - t0
    finally:
        release_slow_layer.set()

    assert elapsed < 1.0


def test_default_privacy_engine_reuses_bounded_executor_and_supports_close_fallback() -> None:
    observed_threads: list[set[int]] = []

    def record_thread(text: str) -> list[DetectedSpan]:
        observed_threads[-1].add(threading.get_ident())
        idx = text.find("Budi Santoso")
        if idx == -1:
            return []
        return [
            DetectedSpan(
                entity_type="PERSON",
                start=idx,
                end=idx + len("Budi Santoso"),
                score=0.9,
                text="Budi Santoso",
                source="neural_ner",
            )
        ]

    engine = DefaultPrivacyEngine(
        detector=DeterministicIndonesianDetector(),
        neural_detector=FakeNeuralNerDetector(spans_fn=record_thread),
        max_workers=2,
    )

    for _ in range(4):
        observed_threads.append(set())
        result = engine.mask_messages([{"role": "user", "content": "Halo Budi Santoso."}])
        assert result.messages[0]["content"] == "Halo <IV_PERSON_1>."

    all_threads = set().union(*observed_threads)
    assert 1 <= len(all_threads) <= 2

    # Idempotent shutdown
    engine.close()
    engine.close()

    # Safe standalone fallback after close()
    observed_threads.append(set())
    after_close = engine.mask_messages([{"role": "user", "content": "Halo Budi Santoso."}])
    assert after_close.messages[0]["content"] == "Halo <IV_PERSON_1>."
    assert after_close.mapping == {"<IV_PERSON_1>": "Budi Santoso"}


def test_multi_turn_segment_scanning_avoids_barriers_with_deterministic_placeholders() -> None:
    turn2_done = threading.Event()
    entities = {
        "Budi Santoso": "PERSON",
        "Siti Rahayu": "PERSON",
        "Jl. Sudirman No. 45, Jakarta Selatan": "ADDRESS",
    }

    def out_of_order_neural(text: str) -> list[DetectedSpan]:
        if "Turn 1" in text:
            # Must not deadlock: Turn 2 must be able to run without waiting on Turn 1.
            assert turn2_done.wait(timeout=2.0), "Turn 2 was blocked by a per-message barrier"
        spans: list[DetectedSpan] = []
        for phrase, entity_type in entities.items():
            idx = text.find(phrase)
            if idx != -1:
                spans.append(
                    DetectedSpan(
                        entity_type=entity_type,
                        start=idx,
                        end=idx + len(phrase),
                        score=0.92,
                        text=phrase,
                        source="neural_ner",
                    )
                )
        if "Turn 2" in text:
            turn2_done.set()
        return spans

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Turn 1: nasabah Budi Santoso NIK 3273011508950001."},
        {"role": "user", "content": "Turn 2: istri Siti Rahayu NIK 3174015508950002."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Turn 3a: kirim ke Budi Santoso."},
                {
                    "type": "text",
                    "text": "Turn 3b: alamat Jl. Sudirman No. 45, Jakarta Selatan.",
                },
            ],
        },
    ]

    with DefaultPrivacyEngine(
        detector=DeterministicIndonesianDetector(),
        neural_detector=FakeNeuralNerDetector(spans_fn=out_of_order_neural),
        max_workers=4,
    ) as engine:
        result = engine.mask_messages(messages)

    assert result.messages == [
        {"role": "system", "content": "Turn 1: nasabah <IV_PERSON_1> NIK <IV_NIK_1>."},
        {"role": "user", "content": "Turn 2: istri <IV_PERSON_2> NIK <IV_NIK_2>."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Turn 3a: kirim ke <IV_PERSON_1>."},
                {"type": "text", "text": "Turn 3b: alamat <IV_ADDRESS_1>."},
            ],
        },
    ]
    assert result.mapping == {
        "<IV_PERSON_1>": "Budi Santoso",
        "<IV_NIK_1>": "3273011508950001",
        "<IV_PERSON_2>": "Siti Rahayu",
        "<IV_NIK_2>": "3174015508950002",
        "<IV_ADDRESS_1>": "Jl. Sudirman No. 45, Jakarta Selatan",
    }
    assert [span.placeholder for span in result.spans] == [
        "<IV_PERSON_1>",
        "<IV_NIK_1>",
        "<IV_PERSON_2>",
        "<IV_NIK_2>",
        "<IV_PERSON_1>",
        "<IV_ADDRESS_1>",
    ]
