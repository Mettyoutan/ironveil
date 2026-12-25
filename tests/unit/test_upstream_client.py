"""Unit tests for OpenAICompatibleUpstream HTTP adapter using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from ironveil.upstream import (
    OpenAICompatibleUpstream,
    UpstreamError,
    UpstreamResponse,
    UpstreamStream,
)


async def test_openai_upstream_forwards_payload_with_server_credentials() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            status_code=200,
            json={"id": "chatcmpl-123", "choices": []},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1/",
            api_key="upstream-secret-key",
            client=http_client,
        )
        result = await upstream.chat_completions(
            {"model": "gemini-2.0-flash", "messages": [{"role": "user", "content": "halo"}]}
        )

    assert result.status_code == 200
    assert result.payload == {"id": "chatcmpl-123", "choices": []}
    assert len(captured_requests) == 1
    sent = captured_requests[0]
    assert str(sent.url) == "https://api.example.test/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer upstream-secret-key"
    assert json.loads(sent.content.decode("utf-8")) == {
        "model": "gemini-2.0-flash",
        "messages": [{"role": "user", "content": "halo"}],
    }


@pytest.mark.parametrize("status_code", [500, 502, 503])
async def test_openai_upstream_raises_upstream_error_on_5xx(status_code: int) -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(status_code=status_code, json={"error": "server failure"})
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        with pytest.raises(UpstreamError):
            await upstream.chat_completions({"model": "gpt-4o-mini", "messages": []})


async def test_openai_upstream_raises_upstream_error_on_network_failure() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(failing_handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        with pytest.raises(UpstreamError):
            await upstream.chat_completions({"model": "gpt-4o-mini", "messages": []})


async def test_openai_upstream_raises_upstream_error_on_non_json_response() -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(status_code=200, text="<html>bad gateway</html>")
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        with pytest.raises(UpstreamError):
            await upstream.chat_completions({"model": "gpt-4o-mini", "messages": []})


async def test_openai_upstream_passes_through_4xx_json_response() -> None:
    error_body = {"error": {"message": "Unknown model", "type": "invalid_request_error"}}
    transport = httpx.MockTransport(lambda _req: httpx.Response(status_code=400, json=error_body))
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        result = await upstream.chat_completions({"model": "bad-model", "messages": []})

    assert result.status_code == 400
    assert result.payload == error_body


async def test_openai_upstream_streams_sse_lines_with_server_credentials() -> None:
    captured_requests: list[httpx.Request] = []
    sse_body = (
        'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"Halo"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1/",
            api_key="upstream-secret-key",
            client=http_client,
        )
        stream = await upstream.stream_chat_completions(
            {"model": "gpt-4o-mini", "stream": True, "messages": []}
        )
        assert isinstance(stream, UpstreamStream)
        try:
            lines = [line async for line in stream.lines]
        finally:
            await stream.aclose()

    assert stream.status_code == 200
    assert "data: [DONE]" in lines
    assert len(captured_requests) == 1
    assert captured_requests[0].headers["authorization"] == "Bearer upstream-secret-key"


async def test_openai_upstream_stream_passes_through_4xx_json_response() -> None:
    error_body = {"error": {"message": "Unknown model", "type": "invalid_request_error"}}
    transport = httpx.MockTransport(lambda _req: httpx.Response(status_code=400, json=error_body))
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        result = await upstream.stream_chat_completions(
            {"model": "bad-model", "stream": True, "messages": []}
        )

    assert isinstance(result, UpstreamResponse)
    assert result.status_code == 400
    assert result.payload == error_body


async def test_openai_upstream_stream_raises_upstream_error_on_5xx() -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(status_code=503, json={"error": "overloaded"})
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        with pytest.raises(UpstreamError):
            await upstream.stream_chat_completions(
                {"model": "gpt-4o-mini", "stream": True, "messages": []}
            )


@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "application/json"},
        {},
    ],
)
async def test_openai_upstream_stream_raises_upstream_error_on_non_sse_content_type(
    headers: dict[str, str],
) -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            status_code=200,
            headers=headers,
            content=b'{"id": "chatcmpl-non-sse"}',
        )
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        with pytest.raises(UpstreamError, match="non-SSE content-type"):
            await upstream.stream_chat_completions(
                {"model": "gpt-4o-mini", "stream": True, "messages": []}
            )


async def test_openai_upstream_stream_accepts_sse_content_type_with_charset() -> None:
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            status_code=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            content=b"data: [DONE]\n\n",
        )
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        stream = await upstream.stream_chat_completions(
            {"model": "gpt-4o-mini", "stream": True, "messages": []}
        )
        assert isinstance(stream, UpstreamStream)
        try:
            lines = [line async for line in stream.lines]
        finally:
            await stream.aclose()

    assert "data: [DONE]" in lines
