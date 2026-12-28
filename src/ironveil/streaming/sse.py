"""OpenAI-compatible SSE stream parser and Rehydration pipeline."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ironveil.ratelimit import TokenUsage, extract_token_usage
from ironveil.streaming.rehydrator import StreamRehydrator


@dataclass
class _ChunkMeta:
    id: str = "chatcmpl-ironveil-flush"
    created: int = 0
    model: str = ""


def _build_flush_chunk(
    index: int,
    flushed_text: str,
    last_meta: _ChunkMeta,
) -> str:
    payload: dict[str, Any] = {
        "id": last_meta.id,
        "object": "chat.completion.chunk",
        "created": last_meta.created,
        "model": last_meta.model,
        "choices": [
            {
                "index": index,
                "delta": {"content": flushed_text},
                "finish_reason": None,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _flush_pending_chunks(
    rehydrators: dict[int, StreamRehydrator],
    last_meta: _ChunkMeta,
) -> list[str]:
    events: list[str] = []
    for idx in sorted(rehydrators):
        tail = rehydrators[idx].flush()
        if tail:
            events.append(_build_flush_chunk(idx, tail, last_meta))
    return events


async def rehydrate_sse_stream(
    lines: AsyncIterator[str],
    mapping: Mapping[str, str],
    *,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> AsyncIterator[str]:
    """Transform upstream OpenAI SSE lines into rehydrated SSE event strings.

    Each yielded item is a complete SSE event block ending with ``\\n\\n``.
    """
    rehydrators: dict[int, StreamRehydrator] = {}
    last_meta = _ChunkMeta()
    done_emitted = False

    def get_rehydrator(index: int) -> StreamRehydrator:
        rehydrator = rehydrators.get(index)
        if rehydrator is None:
            rehydrator = StreamRehydrator(mapping)
            rehydrators[index] = rehydrator
        return rehydrator

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue

        data_str = line[5:].removeprefix(" ")
        if data_str == "[DONE]":
            for flush_event in _flush_pending_chunks(rehydrators, last_meta):
                yield flush_event
            yield "data: [DONE]\n\n"
            done_emitted = True
            continue

        try:
            chunk = json.loads(data_str)
        except ValueError:
            yield f"data: {data_str}\n\n"
            continue

        if not isinstance(chunk, dict):
            yield f"data: {data_str}\n\n"
            continue

        chunk_id = chunk.get("id")
        if isinstance(chunk_id, str):
            last_meta.id = chunk_id
        chunk_created = chunk.get("created")
        if isinstance(chunk_created, int) and not isinstance(chunk_created, bool):
            last_meta.created = chunk_created
        chunk_model = chunk.get("model")
        if isinstance(chunk_model, str):
            last_meta.model = chunk_model

        if on_usage is not None:
            usage = extract_token_usage(chunk)
            if usage is not None:
                on_usage(usage)

        choices = chunk.get("choices")
        if isinstance(choices, list) and mapping:
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                raw_index = choice.get("index", 0)
                idx = (
                    raw_index
                    if isinstance(raw_index, int) and not isinstance(raw_index, bool)
                    else 0
                )
                delta = choice.get("delta")
                finish_reason = choice.get("finish_reason")

                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    rehydrator = get_rehydrator(idx)
                    restored = rehydrator.feed(delta["content"])
                    if finish_reason is not None:
                        restored += rehydrator.flush()
                    delta["content"] = restored
                elif finish_reason is not None and idx in rehydrators:
                    tail = rehydrators[idx].flush()
                    if tail:
                        if isinstance(delta, dict):
                            delta["content"] = tail
                        else:
                            choice["delta"] = {"content": tail}

        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    if not done_emitted:
        for flush_event in _flush_pending_chunks(rehydrators, last_meta):
            yield flush_event
        yield "data: [DONE]\n\n"
