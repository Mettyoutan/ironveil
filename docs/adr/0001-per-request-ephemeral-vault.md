# Per-Request Ephemeral Vault Instead of Session-Scoped Mapping

We scope the Ephemeral Vault to a single Request (re-scanning the full `messages[]` history on every turn and deleting the mapping as soon as the response finishes, with a short Redis TTL as a crash safety net) instead of maintaining multi-turn session mappings. This keeps IronVeil a true drop-in OpenAI proxy requiring zero custom session headers and enforces UU PDP data minimization by ensuring Personal Data never lingers in memory between turns.

## Considered Options

- **Session-scoped persistent mapping (`X-Session-Id`, 15–30 min TTL):** Preserves identical Placeholders across turns, but breaks drop-in OpenAI SDK compatibility and increases the exposure window of raw Personal Data in Redis.
- **One-way redaction only (no Vault):** Eliminates Vault state entirely, but prevents customer-service or HR assistants from referencing restored names, account numbers, or IDs in their answers.

## Consequences

- Every turn in a multi-turn conversation re-runs the Privacy Engine over the full `messages[]` array, which increases per-turn CPU work as conversation length grows.
- Placeholder indices (e.g., `<IV_NIK_1>`) are consistent within a single Request, not guaranteed to keep the same numeric index across separate turns.
