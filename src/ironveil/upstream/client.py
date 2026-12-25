"""OpenAI-compatible Upstream Provider HTTP client and test double."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


class UpstreamError(Exception):
    """Raised when an Upstream Provider is unreachable or returns a 5xx/invalid response."""


@dataclass(frozen=True)
class UpstreamResponse:
    """JSON response returned by an Upstream Provider."""

    status_code: int
    payload: dict[str, Any]


@dataclass
class UpstreamStream:
    """Open SSE line stream returned by an Upstream Provider."""

    status_code: int
    lines: AsyncIterator[str]
    _close: Callable[[], Awaitable[None]] | None = None

    async def aclose(self) -> None:
        """Close the underlying upstream HTTP stream."""
        if self._close is not None:
            await self._close()


class UpstreamClient(Protocol):
    """Boundary for forwarding sanitized Requests to an Upstream Provider."""

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        """Forward a non-streaming chat completion payload and return the JSON response."""
        ...

    async def stream_chat_completions(
        self,
        payload: dict[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        """Forward a streaming chat completion payload and return an open SSE stream or 4xx JSON."""
        ...

    async def aclose(self) -> None:
        """Release underlying network resources."""
        ...


class OpenAICompatibleUpstream:
    """HTTP adapter targeting any OpenAI-compatible chat completions endpoint (ADR-0003)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _build_headers(self, *, accept: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if accept is not None:
            headers["Accept"] = accept
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _parse_json_object(self, response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError("Upstream Provider returned non-JSON response") from exc

        if not isinstance(data, dict):
            raise UpstreamError("Upstream Provider returned unexpected JSON structure")

        return data

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        headers = self._build_headers()

        try:
            response = await self._client.post(
                self._endpoint,
                json=payload,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Upstream Provider request failed: {type(exc).__name__}") from exc

        if response.status_code >= 500:
            raise UpstreamError(
                f"Upstream Provider returned server error HTTP {response.status_code}"
            )

        return UpstreamResponse(
            status_code=response.status_code,
            payload=self._parse_json_object(response),
        )

    async def stream_chat_completions(
        self,
        payload: dict[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        headers = self._build_headers(accept="text/event-stream")

        request = self._client.build_request(
            "POST",
            self._endpoint,
            json=payload,
            headers=headers,
        )
        try:
            response = await self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Upstream Provider request failed: {type(exc).__name__}") from exc

        if response.status_code >= 500:
            await response.aclose()
            raise UpstreamError(
                f"Upstream Provider returned server error HTTP {response.status_code}"
            )

        if response.status_code >= 400:
            try:
                await response.aread()
                data = self._parse_json_object(response)
            except httpx.HTTPError as exc:
                raise UpstreamError(
                    f"Upstream Provider error response unreadable: {type(exc).__name__}"
                ) from exc
            finally:
                await response.aclose()
            return UpstreamResponse(status_code=response.status_code, payload=data)

        content_type = response.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "text/event-stream":
            await response.aclose()
            raise UpstreamError(
                f"Upstream Provider returned non-SSE content-type: {media_type or 'missing'}"
            )

        return UpstreamStream(
            status_code=response.status_code,
            lines=response.aiter_lines(),
            _close=response.aclose,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class FakeUpstream:
    """Deterministic UpstreamClient adapter for tests (no network I/O)."""

    def __init__(
        self,
        response: UpstreamResponse | None = None,
        error: Exception | None = None,
        stream_lines: list[str] | None = None,
        stream_status_code: int = 200,
        stream_factory: Callable[[dict[str, Any]], AsyncIterator[str]] | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self._stream_lines = stream_lines
        self._stream_status_code = stream_status_code
        self._stream_factory = stream_factory
        self.received_payloads: list[dict[str, Any]] = []
        self.stream_closed_count = 0

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        self.received_payloads.append(payload)
        if self._error is not None:
            raise self._error
        if self._response is not None:
            return self._response
        raise UpstreamError("FakeUpstream has no response configured")

    async def stream_chat_completions(
        self,
        payload: dict[str, Any],
    ) -> UpstreamStream | UpstreamResponse:
        self.received_payloads.append(payload)
        if self._error is not None:
            raise self._error

        async def _mark_closed() -> None:
            self.stream_closed_count += 1

        if self._stream_factory is not None:
            return UpstreamStream(
                status_code=self._stream_status_code,
                lines=self._stream_factory(payload),
                _close=_mark_closed,
            )

        if self._stream_lines is not None:
            lines_snapshot = list(self._stream_lines)

            async def _iter() -> AsyncIterator[str]:
                for line in lines_snapshot:
                    yield line

            return UpstreamStream(
                status_code=self._stream_status_code,
                lines=_iter(),
                _close=_mark_closed,
            )

        if self._response is not None and self._response.status_code >= 400:
            return self._response

        raise UpstreamError("FakeUpstream has no stream configured")

    async def aclose(self) -> None:
        return None
