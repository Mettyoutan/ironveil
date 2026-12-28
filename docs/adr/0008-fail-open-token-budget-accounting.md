# Fail-Open Token Budget with Post-Response Accounting

IronVeil enforces per-**Tenant** monthly **Token Budgets** using a pre-flight check against Redis (`iv:budget:{tenant_id}:{YYYY-MM}`, UTC) followed by post-response `INCRBY` of actual `prompt_tokens + completion_tokens`, and deliberately fails **open** (logs a structured warning and allows the **Request**) when Redis is unreachable for budget checks. Unlike the **Ephemeral Vault**—where Redis failure must be **Fail-Closed** (`HTTP 503`, ADR-0002) to prevent **Personal Data** egress—a transient Redis outage should not block non-sensitive traffic solely because a usage counter cannot be read, and post-response accounting avoids brittle token-estimation heuristics before the **Upstream Provider** responds.

## Considered Options

- **Fail-Closed (`HTTP 503`) on Redis budget errors:** Guarantees strict quota enforcement even during Redis outages, but couples availability of all **Requests** (including those with zero **Personal Data**) to the usage counter store.
- **Pre-flight token reservation (estimate + reconcile):** Eliminates overshoot on the final **Request** that crosses `monthly_token_budget`, but requires maintaining provider-specific tokenizers and rollback logic for aborted streams.

## Consequences

- The final **Request** that crosses a **Tenant**'s `monthly_token_budget` may slightly overshoot the monthly ceiling before subsequent **Requests** receive `HTTP 429` (`token_budget_exceeded`) with a `Retry-After` header pointing to the next UTC month boundary.
- For streaming **Requests**, IronVeil injects `stream_options: {"include_usage": true}` when not explicitly set by the **Tenant**; if an **Upstream Provider** still omits `usage` (or a stream aborts mid-flight), IronVeil records `NULL` token counts in the **Audit Record**, skips `INCRBY`, and emits a structured warning log.
- Redis unavailability remains strictly **Fail-Closed** whenever a **Request** requires **Ephemeral Vault** storage for **Personal Data**.
