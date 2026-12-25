"""OpenAI-compatible Upstream Provider HTTP client and test double."""

from __future__ import annotations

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


class UpstreamClient(Protocol):
    """Boundary for forwarding sanitized Requests to an Upstream Provider."""

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        """Forward a non-streaming chat completion payload and return the JSON response."""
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

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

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

        try:
            data = response.json()
        except ValueError as exc:
            raise UpstreamError("Upstream Provider returned non-JSON response") from exc

        if not isinstance(data, dict):
            raise UpstreamError("Upstream Provider returned unexpected JSON structure")

        return UpstreamResponse(status_code=response.status_code, payload=data)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class FakeUpstream:
    """Deterministic UpstreamClient adapter for tests (no network I/O)."""

    def __init__(
        self,
        response: UpstreamResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self._response = response
        self._error = error
        self.received_payloads: list[dict[str, Any]] = []

    async def chat_completions(self, payload: dict[str, Any]) -> UpstreamResponse:
        self.received_payloads.append(payload)
        if self._error is not None:
            raise self._error
        if self._response is not None:
            return self._response
        raise UpstreamError("FakeUpstream has no response configured")

    async def aclose(self) -> None:
        return None
