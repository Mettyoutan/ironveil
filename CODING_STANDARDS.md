# Coding Standards

Review-time standards for IronVeil. Mechanical style, lint, and type checks live in `ruff`, `mypy`, and CI (`pyproject.toml`, `.github/workflows/ci.yml`); do not duplicate them here.

## Contracts & Domain Terms

- **HTTP & error contract:** Every route, observability header, and OpenAI-compatible error payload must match `docs/ARCHITECTURE.md` §2. When a new error code or header is intentionally introduced, update `docs/ARCHITECTURE.md` §2 in the same change.
- **Core invariants & ADRs:** Preserve the 5 Core Invariants in `docs/ARCHITECTURE.md` §1 and all accepted decisions under `docs/adr/`.
- **Terminology:** Use canonical domain nouns from `GLOSSARY.md` in code, logs, and docs, except where `docs/ARCHITECTURE.md` §2–§3 fixes wire/schema names (`invalid_api_key`, `api_key_hash`, `rate_limited`) or when naming standard external protocols/formats (`Bearer token`, `JWT`, `PEM private key`).

## Module Boundaries

- **Thin composition root:** Keep `src/ironveil/app.py` limited to wiring, middleware, and thin HTTP handlers. Move domain logic, protocol parsing, and persistence into focused subpackages under `src/ironveil/`.
- **Injectable adapters:** Every external or stateful boundary (PostgreSQL, Redis, Upstream Provider, Privacy Engine, Token Budget store, Prompt Injection detector) sits behind a `Protocol` with an in-memory/fake adapter so HTTP integration tests run without live infrastructure.
- **Fail-closed on protection boundaries:** Never silently swallow errors on auth, privacy inspection, Prompt Injection guardrails, or vault operations. Log structured non-PII context (`request_id`, `tenant_id`, exception type) and reject with the documented error contract. Local ONNX detectors must fail closed when model or label-mapping config (`config.json`) cannot be loaded, and intentionally latch `is_ready() == False` on runtime inference errors so orchestrators stop routing traffic via `/ready`.
- **Streaming resource lifecycle:** Defer `vault.get()` until the Upstream Provider confirms a streaming `200` SSE response, close the upstream stream if `vault.get()` fails, and attach idempotent cleanup (close upstream stream + delete vault entry) to both the stream generator `finally` block and `StreamingResponse` `BackgroundTask`.

## Privacy & Test Hygiene

- **Synthetic test data only:** Never commit real NIK, NPWP, phone numbers, emails, or real API keys anywhere in `tests/`, fixtures, or docs.
- **No raw Personal Data in logs or audit records:** Structured logs and `audit_logs` may record entity types and counts only, never raw prompt/response text or detected values.
