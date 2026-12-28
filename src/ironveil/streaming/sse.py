"""OpenAI-compatible SSE stream parser, output Secret Redaction, and Rehydration pipeline."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ironveil.guardrails.output_secrets import StreamSecretRedactor
from ironveil.privacy.secrets import SecretDetector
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


def _flush_choice_tail(
    idx: int,
    secret_redactors: dict[int, StreamSecretRedactor],
    rehydrators: dict[int, StreamRehydrator],
    mapping: Mapping[str, str],
    get_rehydrator: Callable[[int], StreamRehydrator],
) -> str:
    """Flush output Secret Redaction first, then feed into and flush Rehydration."""
    secret_tail = secret_redactors[idx].flush() if idx in secret_redactors else ""
    if mapping and (secret_tail or idx in rehydrators):
        rehydrator = get_rehydrator(idx)
        return (rehydrator.feed(secret_tail) if secret_tail else "") + rehydrator.flush()
    return secret_tail


def _flush_pending_chunks(
    secret_redactors: dict[int, StreamSecretRedactor],
    rehydrators: dict[int, StreamRehydrator],
    mapping: Mapping[str, str],
    get_rehydrator: Callable[[int], StreamRehydrator],
    last_meta: _ChunkMeta,
) -> list[str]:
    events: list[str] = []
    for idx in sorted(set(secret_redactors) | set(rehydrators)):
        tail = _flush_choice_tail(idx, secret_redactors, rehydrators, mapping, get_rehydrator)
        if tail:
            events.append(_build_flush_chunk(idx, tail, last_meta))
    return events


async def rehydrate_sse_stream(
    lines: AsyncIterator[str],
    mapping: Mapping[str, str],
    *,
    secret_detector: SecretDetector | None = None,
    on_usage: Callable[[TokenUsage], None] | None = None,
    on_secrets_redacted: Callable[[int], None] | None = None,
) -> AsyncIterator[str]:
    """Transform upstream OpenAI SSE lines into redacted and rehydrated SSE event strings.

    When ``secret_detector`` is provided, output Secret Redaction runs strictly before
    Personal Data Rehydration on every choice delta. Each yielded item is a complete SSE
    event block ending with ``\\n\\n``.
    """
    secret_redactors: dict[int, StreamSecretRedactor] = {}
    rehydrators: dict[int, StreamRehydrator] = {}
    last_meta = _ChunkMeta()
    done_emitted = False

    def get_secret_redactor(index: int) -> StreamSecretRedactor:
        redactor = secret_redactors.get(index)
        if redactor is None:
            redactor = StreamSecretRedactor(secret_detector=secret_detector)
            secret_redactors[index] = redactor
        return redactor

    def get_rehydrator(index: int) -> StreamRehydrator:
        rehydrator = rehydrators.get(index)
        if rehydrator is None:
            rehydrator = StreamRehydrator(mapping)
            rehydrators[index] = rehydrator
        return rehydrator

    def _report_secrets() -> None:
        if on_secrets_redacted is not None:
            total = sum(r.secrets_redacted for r in secret_redactors.values())
            on_secrets_redacted(total)

    should_process_choices = bool(mapping) or secret_detector is not None

    try:
        async for raw_line in lines:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue

            data_str = line[5:].removeprefix(" ")
            if data_str == "[DONE]":
                for flush_event in _flush_pending_chunks(
                    secret_redactors, rehydrators, mapping, get_rehydrator, last_meta
                ):
                    yield flush_event
                _report_secrets()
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
            if isinstance(choices, list) and should_process_choices:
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
                        text = delta["content"]
                        if secret_detector is not None:
                            redactor = get_secret_redactor(idx)
                            text = redactor.feed(text)
                            if finish_reason is not None:
                                text += redactor.flush()
                        if mapping:
                            rehydrator = get_rehydrator(idx)
                            text = rehydrator.feed(text) if text else ""
                            if finish_reason is not None:
                                text += rehydrator.flush()
                        delta["content"] = text
                    elif finish_reason is not None and (
                        idx in secret_redactors or idx in rehydrators
                    ):
                        tail = _flush_choice_tail(
                            idx, secret_redactors, rehydrators, mapping, get_rehydrator
                        )
                        if tail:
                            if isinstance(delta, dict):
                                delta["content"] = tail
                            else:
                                choice["delta"] = {"content": tail}

            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        if not done_emitted:
            for flush_event in _flush_pending_chunks(
                secret_redactors, rehydrators, mapping, get_rehydrator, last_meta
            ):
                yield flush_event
            _report_secrets()
            yield "data: [DONE]\n\n"
    finally:
        _report_secrets()
