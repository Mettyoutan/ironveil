"""Unit tests for OpenAICompatibleUpstream HTTP adapter using httpx.MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from ironveil.upstream import OpenAICompatibleUpstream, UpstreamError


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
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(status_code=400, json=error_body)
    )
    async with httpx.AsyncClient(transport=transport) as http_client:
        upstream = OpenAICompatibleUpstream(
            base_url="https://api.example.test/v1",
            api_key="upstream-secret-key",
            client=http_client,
        )
        result = await upstream.chat_completions({"model": "bad-model", "messages": []})

    assert result.status_code == 400
    assert result.payload == error_body
