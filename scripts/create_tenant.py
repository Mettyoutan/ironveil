"""CLI utility to create a tenant and print its one-time Virtual Key.

Usage:
    uv run python scripts/create_tenant.py "CS Bank Demo"
    uv run python scripts/create_tenant.py "Strict Corp" \
        --strict-block-secrets --monthly-token-budget 1000000
"""

from __future__ import annotations

import argparse
import asyncio
import sys

import asyncpg

from ironveil.auth.keys import generate_virtual_key
from ironveil.config import get_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create an IronVeil tenant and generate a Virtual Key."
    )
    parser.add_argument("name", help="Tenant display name (e.g. 'CS Bank Demo')")
    parser.add_argument(
        "--strict-block-secrets",
        action="store_true",
        help="Reject requests containing detected secrets with HTTP 400 instead of redacting.",
    )
    parser.add_argument(
        "--monthly-token-budget",
        type=int,
        default=None,
        help="Optional positive monthly token budget for rate limiting (M3).",
    )
    return parser


async def create_tenant(
    name: str,
    strict_block_secrets: bool,
    monthly_token_budget: int | None,
) -> None:
    if monthly_token_budget is not None and monthly_token_budget <= 0:
        raise ValueError("--monthly-token-budget must be a positive integer")

    settings = get_settings()
    vkey = generate_virtual_key()

    conn = await asyncpg.connect(dsn=settings.database_url.get_secret_value())
    try:
        row = await conn.fetchrow(
            """
            INSERT INTO tenants (
                name, api_key_hash, api_key_prefix, strict_block_secrets, monthly_token_budget
            )
            VALUES ($1, $2, $3, $4, $5)
            RETURNING
                id, name, api_key_prefix, strict_block_secrets, monthly_token_budget, created_at
            """,
            name,
            vkey.key_hash,
            vkey.key_prefix,
            strict_block_secrets,
            monthly_token_budget,
        )
    finally:
        await conn.close()

    print("Tenant created successfully.")
    print(f"  id:                   {row['id']}")
    print(f"  name:                 {row['name']}")
    print(f"  api_key_prefix:       {row['api_key_prefix']}")
    print(f"  strict_block_secrets: {row['strict_block_secrets']}")
    print(f"  monthly_token_budget: {row['monthly_token_budget']}")
    print()
    print("SAVE THIS VIRTUAL KEY NOW (only its SHA-256 hash is stored):")
    print(f"  {vkey.raw}")


def main() -> int:
    args = build_parser().parse_args()
    try:
        asyncio.run(
            create_tenant(
                name=args.name,
                strict_block_secrets=args.strict_block_secrets,
                monthly_token_budget=args.monthly_token_budget,
            )
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Failed to create tenant: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
