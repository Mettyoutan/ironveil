"""OpenAI Python SDK demo for IronVeil (Indonesian CS Bank scenario).

Demonstrates drop-in OpenAI SDK integration routed through IronVeil using
100% synthetic Indonesian banking data (never real Personal Data or Secrets):
  1. Non-streaming Masking & Rehydration (with hard-negative Order ID untouched)
  2. Streaming SSE Masking & Rehydration
  3. One-way Secret Redaction (never stored in Ephemeral Vault or rehydrated)

Usage:
    uv run python scripts/demo_cs_bank.py --api-key iv_live_...
    IRONVEIL_VIRTUAL_KEY=iv_live_... uv run python scripts/demo_cs_bank.py
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

# Synthetic-only demo fixtures (never use real Personal Data or real Secrets).
SYNTHETIC_NIK_MALE = "3273011508950001"
SYNTHETIC_NIK_FEMALE = "3174015508950002"
SYNTHETIC_NPWP = "09.254.294.3-407.000"
SYNTHETIC_PHONE_LOCAL = "0812-3456-7890"
SYNTHETIC_PHONE_PLUS62 = "+62 813-9876-5432"
SYNTHETIC_HARD_NEGATIVE_ORDER_ID = "ORDER-9988776655443322"
SYNTHETIC_SECRET = "sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l"


@dataclass(frozen=True)
class DemoScenarioResult:
    """Captured response and IronVeil observability headers for one demo Request."""

    title: str
    is_streaming: bool
    request_id: str
    entities_masked: int
    secrets_redacted: int
    overhead_ms: int
    content: str


def _require_header(headers: Mapping[str, str], name: str) -> str:
    value = headers.get(name)
    if not value:
        raise ValueError(f"Missing required IronVeil observability header: {name}")
    return value


def _parse_int_header(headers: Mapping[str, str], name: str) -> int:
    raw = _require_header(headers, name)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer header {name}={raw!r}") from exc


def _build_result(
    *,
    title: str,
    is_streaming: bool,
    headers: Mapping[str, str],
    content: str,
) -> DemoScenarioResult:
    return DemoScenarioResult(
        title=title,
        is_streaming=is_streaming,
        request_id=_require_header(headers, "X-IronVeil-Request-Id"),
        entities_masked=_parse_int_header(headers, "X-IronVeil-Entities-Masked"),
        secrets_redacted=_parse_int_header(headers, "X-IronVeil-Secrets-Redacted"),
        overhead_ms=_parse_int_header(headers, "X-IronVeil-Overhead-Ms"),
        content=content,
    )


def _run_non_streaming_scenario(
    client: OpenAI,
    *,
    title: str,
    model: str,
    messages: list[ChatCompletionMessageParam],
) -> DemoScenarioResult:
    raw_response = client.chat.completions.with_raw_response.create(
        model=model,
        messages=messages,
    )
    headers = raw_response.headers
    completion = raw_response.parse()
    content = (completion.choices[0].message.content or "") if completion.choices else ""
    return _build_result(
        title=title,
        is_streaming=False,
        headers=headers,
        content=content,
    )


def _run_streaming_scenario(
    client: OpenAI,
    *,
    title: str,
    model: str,
    messages: list[ChatCompletionMessageParam],
) -> DemoScenarioResult:
    parts: list[str] = []
    with client.chat.completions.with_streaming_response.create(
        model=model,
        messages=messages,
        stream=True,
    ) as raw_stream:
        headers = raw_stream.headers
        for chunk in raw_stream.parse():
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                parts.append(delta)

    return _build_result(
        title=title,
        is_streaming=True,
        headers=headers,
        content="".join(parts),
    )


def run_demo(
    client: OpenAI,
    *,
    model: str = "gpt-4o-mini",
) -> list[DemoScenarioResult]:
    """Run all three synthetic Indonesian CS Bank demo scenarios via the OpenAI SDK."""
    system_prompt: ChatCompletionMessageParam = {
        "role": "system",
        "content": (
            "Anda adalah asisten Customer Service Bank Nusantara. "
            "Jawab singkat dalam Bahasa Indonesia dan pertahankan referensi data nasabah."
        ),
    }

    non_streaming = _run_non_streaming_scenario(
        client,
        title="1. Non-Streaming Masking & Rehydration (Personal Data + Hard-Negative Order ID)",
        model=model,
        messages=[
            system_prompt,
            {
                "role": "user",
                "content": (
                    f"Nasabah dengan NIK {SYNTHETIC_NIK_MALE}, NPWP {SYNTHETIC_NPWP}, "
                    f"dan HP {SYNTHETIC_PHONE_LOCAL} menanyakan status transaksi "
                    f"{SYNTHETIC_HARD_NEGATIVE_ORDER_ID}. Tolong konfirmasi data tersebut."
                ),
            },
        ],
    )

    streaming = _run_streaming_scenario(
        client,
        title="2. Streaming SSE Masking & Rehydration",
        model=model,
        messages=[
            system_prompt,
            {
                "role": "user",
                "content": (
                    f"Tolong verifikasi pembaruan data untuk NIK {SYNTHETIC_NIK_FEMALE} "
                    f"dengan nomor telepon {SYNTHETIC_PHONE_PLUS62}."
                ),
            },
        ],
    )

    secret_redaction = _run_non_streaming_scenario(
        client,
        title="3. One-Way Secret Redaction (Secret Redacted, Personal Data Rehydrated)",
        model=model,
        messages=[
            system_prompt,
            {
                "role": "user",
                "content": (
                    f"Tiket eskalasi untuk NIK {SYNTHETIC_NIK_MALE}: log integrasi "
                    f"terlanjur memuat {SYNTHETIC_SECRET}. Tolong rangkum insidennya."
                ),
            },
        ],
    )

    return [non_streaming, streaming, secret_redaction]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the IronVeil Indonesian CS Bank demo using the OpenAI Python SDK."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("IRONVEIL_BASE_URL", "http://localhost:8000/v1"),
        help="IronVeil OpenAI-compatible base URL (default: http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("IRONVEIL_VIRTUAL_KEY", ""),
        help="IronVeil Tenant Virtual Key (or set IRONVEIL_VIRTUAL_KEY).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("IRONVEIL_DEMO_MODEL", "gpt-4o-mini"),
        help="Target model identifier sent in chat completion Requests.",
    )
    return parser


def _print_result(result: DemoScenarioResult) -> None:
    print(f"\n=== {result.title} ===")
    print(f"  X-IronVeil-Request-Id:       {result.request_id}")
    print(f"  X-IronVeil-Entities-Masked:  {result.entities_masked}")
    print(f"  X-IronVeil-Secrets-Redacted: {result.secrets_redacted}")
    print(f"  X-IronVeil-Overhead-Ms:      {result.overhead_ms}")
    print(f"  Response:                    {result.content}")


def main() -> int:
    args = build_parser().parse_args()
    if not args.api_key:
        print(
            "Error: provide a Virtual Key via --api-key or IRONVEIL_VIRTUAL_KEY.",
            file=sys.stderr,
        )
        return 2

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    try:
        results = run_demo(client, model=args.model)
    except Exception as exc:
        print(f"Demo failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()

    for result in results:
        _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
