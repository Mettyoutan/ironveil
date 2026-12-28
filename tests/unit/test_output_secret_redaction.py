"""Pure unit tests for output Secret Redaction (non-streaming and sliding-window SSE)."""

from __future__ import annotations

from typing import Any

from ironveil.guardrails import (
    OutputRedactionResult,
    StreamSecretRedactor,
    redact_chat_completion_secrets,
)

SYNTHETIC_API_KEY = "sk-proj-syntheticTestSecretKeyValue1234567890"
SYNTHETIC_BEARER = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
SYNTHETIC_DB_URI = "postgresql://admin:s3cr3tPassw0rd@db.internal:5432/prod"
SYNTHETIC_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJzdWIiOiJ0ZXN0LXVzZXItMTIzIn0."
    "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
)
SYNTHETIC_PEM = (
    "-----BEGIN PRIVATE KEY-----\n"
    "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQCtest\n"
    "-----END PRIVATE KEY-----"
)


def _completion(content: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-out-1",
        "object": "chat.completion",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def test_redact_chat_completion_secrets_passes_clean_response_unchanged() -> None:
    payload = _completion("Halo <IV_NIK_1>, rekening Anda aktif.")

    result = redact_chat_completion_secrets(payload)

    assert isinstance(result, OutputRedactionResult)
    assert result.secrets_redacted == 0
    assert result.payload["choices"][0]["message"]["content"] == (
        "Halo <IV_NIK_1>, rekening Anda aktif."
    )


def test_redact_chat_completion_secrets_redacts_multiple_secret_types_in_place() -> None:
    original = _completion(
        f"API: {SYNTHETIC_API_KEY}, "
        f"Auth: Bearer {SYNTHETIC_BEARER}, "
        f"DB: {SYNTHETIC_DB_URI}, "
        f"Again: {SYNTHETIC_API_KEY}, "
        "NIK: <IV_NIK_1>."
    )

    result = redact_chat_completion_secrets(original)

    assert result.secrets_redacted == 4
    content = result.payload["choices"][0]["message"]["content"]
    assert content == (
        "API: <REDACTED_SECRET_1>, "
        "Auth: Bearer <REDACTED_SECRET_2>, "
        "DB: <REDACTED_SECRET_3>, "
        "Again: <REDACTED_SECRET_1>, "
        "NIK: <IV_NIK_1>."
    )
    # Input payload must not be mutated in-place.
    assert SYNTHETIC_API_KEY in original["choices"][0]["message"]["content"]


def test_redact_chat_completion_secrets_supports_multipart_text_content() -> None:
    payload = _completion(
        [
            {"type": "text", "text": f"Key: {SYNTHETIC_API_KEY}"},
            {"type": "text", "text": "Safe <IV_PERSON_1>"},
        ]
    )

    result = redact_chat_completion_secrets(payload)

    assert result.secrets_redacted == 1
    parts = result.payload["choices"][0]["message"]["content"]
    assert parts[0]["text"] == "Key: <REDACTED_SECRET_1>"
    assert parts[1]["text"] == "Safe <IV_PERSON_1>"


def test_stream_secret_redactor_streams_plain_prose_without_full_buffering() -> None:
    redactor = StreamSecretRedactor()

    out1 = redactor.feed("Halo nasabah, ")
    out2 = redactor.feed("saldo rekening aktif.")
    tail = redactor.flush()

    assert out1 == "Halo nasabah, "
    assert out2 == "saldo rekening "
    assert tail == "aktif."
    assert redactor.secrets_redacted == 0


def test_stream_secret_redactor_catches_api_key_split_across_chunks() -> None:
    redactor = StreamSecretRedactor()
    chunks = [
        "Gunakan key sk-proj-syn",
        "theticTestSecretKey",
        "Value1234567890 untuk ",
        "integrasi.",
    ]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "Gunakan key <REDACTED_SECRET_1> untuk integrasi."
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_handles_single_character_streaming() -> None:
    redactor = StreamSecretRedactor()
    text = (
        f"Key {SYNTHETIC_API_KEY}, Bearer {SYNTHETIC_BEARER}, "
        f"DB {SYNTHETIC_DB_URI}, JWT {SYNTHETIC_JWT}."
    )

    emitted = "".join(redactor.feed(ch) for ch in text) + redactor.flush()

    assert emitted == (
        "Key <REDACTED_SECRET_1>, Bearer <REDACTED_SECRET_2>, "
        "DB <REDACTED_SECRET_3>, JWT <REDACTED_SECRET_4>."
    )
    assert redactor.secrets_redacted == 4


def test_stream_secret_redactor_catches_bearer_split_across_keyword_and_token() -> None:
    redactor = StreamSecretRedactor()
    chunks = ["Header: Bear", "er ", SYNTHETIC_BEARER[:10], SYNTHETIC_BEARER[10:], " selesai"]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "Header: Bearer <REDACTED_SECRET_1> selesai"
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_catches_secret_at_eof_and_flush_is_idempotent() -> None:
    redactor = StreamSecretRedactor()

    out1 = redactor.feed("Token=")
    out2 = redactor.feed(SYNTHETIC_API_KEY[:12])
    out3 = redactor.feed(SYNTHETIC_API_KEY[12:])
    tail1 = redactor.flush()
    tail2 = redactor.flush()

    assert out1 + out2 + out3 + tail1 == "Token=<REDACTED_SECRET_1>"
    assert tail2 == ""
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_catches_multiline_pem_split_across_chunks() -> None:
    redactor = StreamSecretRedactor()
    text = f"Private key:\n{SYNTHETIC_PEM}\nSelesai."
    chunks = [text[i : i + 11] for i in range(0, len(text), 11)]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "Private key:\n<REDACTED_SECRET_1>\nSelesai."
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_preserves_placeholders_and_reuses_secret_markers() -> None:
    redactor = StreamSecretRedactor()
    chunks = [
        "NIK <IV_NIK_1> pakai ",
        SYNTHETIC_API_KEY[:15],
        SYNTHETIC_API_KEY[15:],
        " dan ulangi ",
        SYNTHETIC_API_KEY,
        " serta <REDACTED_SECRET_1>.",
    ]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == (
        "NIK <IV_NIK_1> pakai <REDACTED_SECRET_1> dan ulangi "
        "<REDACTED_SECRET_1> serta <REDACTED_SECRET_1>."
    )
    assert redactor.secrets_redacted == 2


def test_stream_secret_redactor_bounds_buffer_on_long_whitespace_free_text() -> None:
    redactor = StreamSecretRedactor(window_size=64)
    long_safe = "a" * 200

    emitted_during_feed = redactor.feed(long_safe)
    tail = redactor.flush()

    assert emitted_during_feed != ""
    assert emitted_during_feed + tail == long_safe
    assert redactor.secrets_redacted == 0


async def test_rehydrate_sse_stream_redacts_secrets_before_rehydration() -> None:
    import json
    from collections.abc import AsyncIterator

    from ironveil.privacy.secrets import SecretDetector
    from ironveil.streaming import rehydrate_sse_stream

    def _chunk(content: str | None, *, finish_reason: str | None = None) -> str:
        delta: dict[str, object] = {}
        if content is not None:
            delta["content"] = content
        return "data: " + json.dumps(
            {
                "id": "chatcmpl-sse-order",
                "object": "chat.completion.chunk",
                "created": 1735128000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
        )

    async def _lines() -> AsyncIterator[str]:
        # Split both the placeholder and the leaked secret across chunks.
        for line in (
            _chunk("Data <IV_N"),
            _chunk("IK_1> bocor sk-proj-syn"),
            _chunk("theticTestSecretKeyValue1234567890"),
            _chunk(None, finish_reason="stop"),
            "data: [DONE]",
        ):
            yield line

    # Use a secret-like restored value to prove Redaction runs strictly BEFORE Rehydration.
    restored_personal_data = "sk-proj-restoredPersonalDataShouldNotBeRedacted999"
    reported_counts: list[int] = []

    events = [
        event
        async for event in rehydrate_sse_stream(
            _lines(),
            {"<IV_NIK_1>": restored_personal_data},
            secret_detector=SecretDetector(),
            on_secrets_redacted=reported_counts.append,
        )
    ]

    assert events[-1] == "data: [DONE]\n\n"
    combined = "".join(
        json.loads(ev.removeprefix("data: ").strip())["choices"][0]["delta"].get("content", "")
        for ev in events[:-1]
    )
    assert combined == f"Data {restored_personal_data} bocor <REDACTED_SECRET_1>"
    assert reported_counts[-1] == 1


async def test_rehydrate_sse_stream_redacts_secrets_when_mapping_is_empty() -> None:
    import json
    from collections.abc import AsyncIterator

    from ironveil.privacy.secrets import SecretDetector
    from ironveil.streaming import rehydrate_sse_stream

    def _chunk(content: str) -> str:
        return "data: " + json.dumps(
            {
                "id": "chatcmpl-sse-empty-map",
                "object": "chat.completion.chunk",
                "created": 1735128000,
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
        )

    async def _lines() -> AsyncIterator[str]:
        for line in (
            _chunk("DB: postgresql://admin:"),
            _chunk("s3cr3tPassw0rd@db.internal:5432/prod"),
        ):
            yield line

    reported_counts: list[int] = []
    events = [
        event
        async for event in rehydrate_sse_stream(
            _lines(),
            {},
            secret_detector=SecretDetector(),
            on_secrets_redacted=reported_counts.append,
        )
    ]

    assert events[-1] == "data: [DONE]\n\n"
    combined = "".join(
        json.loads(ev.removeprefix("data: ").strip())["choices"][0]["delta"].get("content", "")
        for ev in events[:-1]
    )
    assert combined == "DB: <REDACTED_SECRET_1>"
    assert reported_counts[-1] == 1


def test_stream_secret_redactor_preserves_bearer_keyword_past_window_size() -> None:
    redactor = StreamSecretRedactor(window_size=32)
    low_entropy_bearer = "a" * 48
    chunks = ["Bearer ", low_entropy_bearer[:20], low_entropy_bearer[20:], " done."]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "Bearer <REDACTED_SECRET_1> done."
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_does_not_slice_long_jwt_past_window_size() -> None:
    redactor = StreamSecretRedactor(window_size=64)
    chunks = [SYNTHETIC_JWT[i : i + 25] for i in range(0, len(SYNTHETIC_JWT), 25)]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "<REDACTED_SECRET_1>"
    assert redactor.secrets_redacted == 1


def test_stream_secret_redactor_does_not_flush_earlier_unclosed_pem_on_second_begin() -> None:
    redactor = StreamSecretRedactor()
    chunks = [
        "Key:\n-----BEGIN PRIVATE KEY-----\nMIIEpart1\n",
        "-----BEGIN INNER NOTE-----\nMIIEpart2\n",
        "-----END PRIVATE KEY-----\nDone.",
    ]

    emitted = "".join(redactor.feed(c) for c in chunks) + redactor.flush()

    assert emitted == "Key:\n<REDACTED_SECRET_1>\nDone."
    assert redactor.secrets_redacted == 1
