# Pass-Through Model Selection and Token-Only Budgets

IronVeil forwards the **Tenant**'s requested `model` to the **Upstream Provider** verbatim without automatic model routing, and enforces usage governance strictly through per-**Tenant** **Token Budgets** rather than USD cost estimation. Model selection belongs to the **Tenant** or an upstream meta-router (such as OpenRouter), while tracking USD spend would require maintaining a brittle, provider-specific pricing table that conflicts with IronVeil's provider-agnostic proxy design (ADR-0003).

## Considered Options

- **Dynamic Cost Router (weak vs. strong model selector):** Adds prompt-complexity classification latency and quality-regression risk to the proxy path, duplicating capabilities already available client-side or at meta-router **Upstream Providers**.
- **Static per-Tenant model allowlist/override:** Simpler than dynamic routing, but unnecessary while **Tenants** are trusted to select their own models; can be added later as an additive policy without breaking pass-through semantics.
- **USD cost estimation (`estimated_cost_usd`) in Audit Records:** Useful for chargeback dashboards, but requires continuously syncing per-model pricing across arbitrary OpenAI-compatible **Upstream Providers**.

## Consequences

- IronVeil does not emit `X-IronVeil-Model-Routed` and does not include a `router/` module.
- `audit_logs` drops `routed_model` and `estimated_cost_usd`, recording only `requested_model` plus `prompt_tokens` and `completion_tokens`.
- FinOps governance in M3 is scoped strictly to per-**Tenant** monthly **Token Budgets** (`HTTP 429`).
