# Best-Effort Audit Record Persistence Instead of Fail-Closed

Although IronVeil enforces a strict Fail-Closed policy on authentication, privacy inspection, and the Ephemeral Vault (see ADR-0002), persisting an Audit Record to PostgreSQL is intentionally best-effort: if `audit_logs` fails to write due to a transient database error after a Request has already been safely protected, IronVeil emits a structured, Personal Data-free error log and still returns the response to the Tenant. At that stage the privacy boundary has already been upheld and the Upstream Provider Request has already been incurred, so failing the Request would waste paid completions and turn the audit database into a hot-path availability bottleneck without improving privacy protection.

## Considered Options

- **Fail-Closed audit writes (return HTTP 503 if `audit_logs` insert fails):** Guarantees zero silent gaps in PostgreSQL audit history, but drops already-sanitized responses during transient database hiccups and cannot cleanly abort a streaming SSE response once chunks have already reached the Tenant.
- **Asynchronous queue / outbox worker:** Decouples audit durability from the Request path, but introduces extra broker or durable-spool infrastructure and operational complexity that is disproportionate for the current single-service gateway.

## Consequences

- Operators must monitor structured `audit_record_persist_failed` error logs and alert on PostgreSQL write failures so transient audit gaps do not go unnoticed.
- Compliance reporting cannot assume `audit_logs` is 100% lossless during a PostgreSQL outage; log aggregation serves as the fallback trail for `request_id`, `tenant_id`, and `outcome`.
