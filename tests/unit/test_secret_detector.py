"""Unit tests for SecretDetector: known prefixes, Shannon entropy, and overlap rules."""

from __future__ import annotations

import pytest

from ironveil.privacy import DetectedSpan, SecretDetector
from ironveil.privacy.primitives import resolve_overlaps
from ironveil.privacy.secrets import shannon_entropy


@pytest.fixture(scope="module")
def detector() -> SecretDetector:
    return SecretDetector()


def test_shannon_entropy_distinguishes_low_and_high_randomness() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaaaaaaaa") == 0.0
    assert shannon_entropy("selamatpagi") < 3.5
    assert shannon_entropy("aB3dE6gH9jK2mN5pQ8rS1tU4vW7xY0z") > 4.5


@pytest.mark.parametrize(
    ("label", "secret"),
    [
        ("openai_key", "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"),
        ("aws_access_key", "AKIAIOSFODNN7EXAMPLE"),
        ("github_pat", "ghp_1234567890abcdefABCDEF1234567890ab"),
        ("ironveil_vkey", "iv_live_9f8e7d6c5b4a3210fedcba9876543210"),
        (
            "jwt",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRlc3QifQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        ),
        ("postgres_uri", "postgres://admin:S3cr3tPass99@db.internal:5432/ironveil"),
        ("redis_uri", "redis://:R3d1sP4ssw0rd!@cache.internal:6379/0"),
    ],
)
def test_detects_known_prefix_and_structured_secrets(
    detector: SecretDetector,
    label: str,
    secret: str,
) -> None:
    text = f"Konfigurasi {label}: {secret} untuk environment staging."

    spans = detector.detect(text)

    assert len(spans) == 1
    assert spans[0].entity_type == "SECRET"
    assert spans[0].text == secret
    assert text[spans[0].start : spans[0].end] == secret


def test_detects_bearer_token_without_corrupting_prefix(detector: SecretDetector) -> None:
    token = "tok_9f8e7d6c5b4a3210fedcba9876"
    text = f"Header Authorization: Bearer {token} gagal."

    spans = detector.detect(text)

    assert len(spans) == 1
    assert spans[0].entity_type == "SECRET"
    assert spans[0].text == token


@pytest.mark.parametrize(
    ("label", "synthetic_secret"),
    [
        ("mixed_alnum", "wJalrXUtnFEMI7K7MDENG8bPxRfiCY9xK2mN5pQ8"),
        ("aws_base64_with_slash", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        ("base32_upper", "MFRGGZDFMZTWQ2LKNNWG23TP7Q9R4X6V"),
        ("lower_alnum", "k9m2p7q4r8t1v5w3x6y0z2a4b8c7d3e5"),
    ],
)
def test_detects_high_entropy_secret_strings(
    detector: SecretDetector,
    label: str,
    synthetic_secret: str,
) -> None:
    text = f"Gunakan kunci {label}={synthetic_secret} saat verifikasi."

    spans = detector.detect(text)

    assert len(spans) == 1
    assert spans[0].entity_type == "SECRET"
    assert spans[0].text == synthetic_secret


def test_detects_high_entropy_hex_secret_and_respects_entropy_thresholds() -> None:
    hex_secret = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    low_entropy_mixed = "aA1aA1aA1aA1aA1aA1aA1aA1"
    default_detector = SecretDetector()

    hex_spans = default_detector.detect(f"hmac={hex_secret}")
    assert len(hex_spans) == 1
    assert hex_spans[0].text == hex_secret
    assert default_detector.detect(f"code={low_entropy_mixed}") == []

    # Higher custom threshold rejects both base62 and hex tokens that pass the default threshold.
    strict_threshold_detector = SecretDetector(entropy_threshold=5.5)
    sample = "wJalrXUtnFEMI7K7MDENG8bPxRfiCY9xK2mN5pQ8"
    assert len(default_detector.detect(sample)) == 1
    assert strict_threshold_detector.detect(sample) == []
    assert strict_threshold_detector.detect(f"hmac={hex_secret}") == []

    # Higher custom min_entropy_length also applies to hex secrets.
    long_min_detector = SecretDetector(min_entropy_length=len(hex_secret) + 4)
    assert long_min_detector.detect(f"hmac={hex_secret}") == []


@pytest.mark.parametrize(
    "prose",
    [
        "Selamat pagi, mohon bantu cek status transaksi nasabah hari ini.",
        "The authentication middleware validates incoming request headers safely.",
        "Request ID: 550e8400-e29b-41d4-a716-446655440000 selesai diproses.",
        "Dokumentasi tersedia di https://docs.example.com/v1/guides/quickstart.",
        "Endpoint tersedia di https://api.example.com/v2/UserProfile/12345.",
        "Gunakan koneksi postgres://localhost:5432/ironveil tanpa password.",
        "Placeholder <IV_NIK_1> dan <REDACTED_SECRET_1> tidak boleh terdeteksi ulang.",
        "Identifier AuthenticationMiddlewareHandler dan process_incoming_chat_request.",
        "Job process_order_2026_final_v1 berhasil dijalankan.",
    ],
)
def test_no_false_positives_on_ordinary_prose_and_safe_identifiers(
    detector: SecretDetector,
    prose: str,
) -> None:
    assert detector.detect(prose) == []


def test_resolve_overlaps_prefers_secret_over_personal_data() -> None:
    secret_span = DetectedSpan(
        entity_type="SECRET",
        start=0,
        end=48,
        score=0.90,
        text="postgres://u:3273011508950001@db.internal/prod",
    )
    nik_span = DetectedSpan(
        entity_type="NIK",
        start=13,
        end=29,
        score=0.99,
        text="3273011508950001",
    )

    resolved = resolve_overlaps([nik_span, secret_span])

    assert resolved == [secret_span]
