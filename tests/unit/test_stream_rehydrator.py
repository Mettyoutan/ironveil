"""Pure unit tests for StreamRehydrator sliding-window state machine."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from ironveil.streaming import StreamRehydrator, rehydrate_sse_stream


def test_rehydrator_passes_plain_text_through_immediately() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    assert rehydrator.feed("Halo nasabah, ") == "Halo nasabah, "
    assert rehydrator.feed("status rekening aktif.") == "status rekening aktif."
    assert rehydrator.flush() == ""


def test_rehydrator_passes_through_without_buffering_when_mapping_empty() -> None:
    rehydrator = StreamRehydrator({})

    assert rehydrator.feed("Literal <IV_N") == "Literal <IV_N"
    assert rehydrator.feed("IK_1> text") == "IK_1> text"
    assert rehydrator.flush() == ""


def test_rehydrator_restores_placeholder_split_across_chunks() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    out1 = rehydrator.feed("NIK Anda <IV_N")
    out2 = rehydrator.feed("IK_1> terverifikasi.")
    tail = rehydrator.flush()

    assert out1 == "NIK Anda "
    assert out2 == "3273011508950001 terverifikasi."
    assert tail == ""


def test_rehydrator_handles_single_character_streaming() -> None:
    mapping = {
        "<IV_NIK_1>": "3273011508950001",
        "<IV_PHONE_1>": "081234567890",
    }
    rehydrator = StreamRehydrator(mapping)
    stream_text = "Halo <IV_NIK_1>, nomor HP <IV_PHONE_1> aktif."

    emitted = [rehydrator.feed(ch) for ch in stream_text]
    emitted.append(rehydrator.flush())

    assert "".join(emitted) == "Halo 3273011508950001, nomor HP 081234567890 aktif."


def test_rehydrator_restores_case_altered_placeholders() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    chunks = ["NIK <iv_", "nik_1> dan <Iv_N", "ik_1>."]
    output = "".join(rehydrator.feed(chunk) for chunk in chunks) + rehydrator.flush()

    assert output == "NIK 3273011508950001 dan 3273011508950001."


def test_rehydrator_leaves_false_positive_prefix_intact_on_flush() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    assert rehydrator.feed("Kode <IV_PENDING") == "Kode "
    assert rehydrator.flush() == "<IV_PENDING"
    assert rehydrator.flush() == ""


def test_rehydrator_releases_non_matching_iv_text_immediately() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    assert rehydrator.feed("Unknown <IV_OTHER_1> ok") == "Unknown <IV_OTHER_1> ok"
    assert rehydrator.feed("Broken <IV_foo bar") == "Broken <IV_foo bar"
    assert rehydrator.feed("Nested <IV_foo<IV_NIK_1>!") == "Nested <IV_foo3273011508950001!"
    assert rehydrator.flush() == ""


def test_rehydrator_flushes_when_exceeding_max_placeholder_len() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"}, max_placeholder_len=16)

    long_prefix = "<IV_" + ("A" * 20)
    emitted = rehydrator.feed(long_prefix)
    tail = rehydrator.flush()

    assert emitted != ""
    assert emitted + tail == long_prefix


def test_rehydrator_leaves_redacted_secrets_and_html_tags_intact() -> None:
    rehydrator = StreamRehydrator({"<IV_NIK_1>": "3273011508950001"})

    assert (
        rehydrator.feed("Secret <REDACTED_SECRET_1> dan <b>tebal</b>")
        == "Secret <REDACTED_SECRET_1> dan <b>tebal</b>"
    )
    assert rehydrator.feed("a <") == "a "
    assert rehydrator.feed(" b") == "< b"
    assert rehydrator.flush() == ""


def _sse_chunk(content: str | None, *, finish_reason: str | None = None) -> str:
    delta: dict[str, object] = {}
    if content is not None:
        delta["content"] = content
    payload = {
        "id": "chatcmpl-stream-1",
        "object": "chat.completion.chunk",
        "created": 1735128000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}"


async def _iter_lines(lines: list[str]) -> AsyncIterator[str]:
    for line in lines:
        yield line


async def test_rehydrate_sse_stream_rehydrates_split_chunks_and_flushes_tail() -> None:
    lines = [
        _sse_chunk("NIK <IV_N"),
        "",
        _sse_chunk("IK_1>, secret <REDACTED_SECRET_1>, tail <IV_RAW"),
        "",
        _sse_chunk(None, finish_reason="stop"),
        "",
        "data: [DONE]",
        "",
    ]

    output_events = [
        event
        async for event in rehydrate_sse_stream(
            _iter_lines(lines),
            {"<IV_NIK_1>": "3273011508950001"},
        )
    ]

    assert output_events[-1] == "data: [DONE]\n\n"
    combined = []
    for event in output_events[:-1]:
        assert event.startswith("data: ")
        assert event.endswith("\n\n")
        frame = json.loads(event.removeprefix("data: ").strip())
        content = frame["choices"][0]["delta"].get("content", "")
        combined.append(content)

    assert "".join(combined) == "NIK 3273011508950001, secret <REDACTED_SECRET_1>, tail <IV_RAW"


async def test_rehydrate_sse_stream_emits_done_when_upstream_omits_done_marker() -> None:
    lines = [
        _sse_chunk("NIK <IV_N"),
        "",
        _sse_chunk("IK_1>, trailing <IV_INCOMPLETE"),
        "",
    ]

    output_events = [
        event
        async for event in rehydrate_sse_stream(
            _iter_lines(lines),
            {"<IV_NIK_1>": "3273011508950001"},
        )
    ]

    assert output_events[-1] == "data: [DONE]\n\n"
    combined = [
        json.loads(event.removeprefix("data: ").strip())["choices"][0]["delta"].get("content", "")
        for event in output_events[:-1]
    ]
    assert "".join(combined) == "NIK 3273011508950001, trailing <IV_INCOMPLETE"


async def test_rehydrate_sse_stream_preserves_extra_leading_space_and_ignores_bool_index() -> None:
    bool_index_chunk = json.dumps(
        {
            "id": "chatcmpl-bool",
            "object": "chat.completion.chunk",
            "created": 1735128000,
            "model": "gpt-4o-mini",
            "choices": [
                {"index": True, "delta": {"content": "NIK <IV_NIK_1>"}, "finish_reason": "stop"}
            ],
        }
    )
    lines = [
        "data:   keep-two-leading-spaces",
        f"data: {bool_index_chunk}",
        "data: [DONE]",
    ]

    output_events = [
        event
        async for event in rehydrate_sse_stream(
            _iter_lines(lines),
            {"<IV_NIK_1>": "3273011508950001"},
        )
    ]

    assert output_events[0] == "data:   keep-two-leading-spaces\n\n"
    frame = json.loads(output_events[1].removeprefix("data: ").strip())
    assert frame["choices"][0]["delta"]["content"] == "NIK 3273011508950001"
    assert output_events[-1] == "data: [DONE]\n\n"
