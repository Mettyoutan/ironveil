# IronVeil — Technical Architecture Blueprint

**Version:** 1.0 (Milestone 1–4 Blueprint)  
**Stack:** Python 3.12 · FastAPI · httpx · PostgreSQL · Redis · ONNX Runtime  
**Scope:** Drop-in OpenAI-compatible LLM reverse proxy for UU PDP (No. 27/2022) privacy masking, secret redaction, prompt security, and per-tenant token-budget governance.

---

## 1. System Overview & Request Lifecycle

```mermaid
flowchart LR
    Client["Client App (OpenAI SDK)"] -->|POST /v1/chat/completions| Auth["Tenant Auth (Virtual Key)"]
    Auth -->|401 Invalid| Client
    Auth --> Budget["Token Budget Gate (Redis, Fail-Open)"]
    Budget -->|429 Budget Exceeded| Client
    Budget --> Injection["Prompt Injection Guardrail (ONNX, non-system)"]
    Injection -->|400 Injection / 503 Fail-Closed| Client
    Injection --> Privacy["Privacy Engine (Layer 1 + Layer 2)"]
    Privacy -->|Timeout / Error: 503 Fail-Closed| Client
    Privacy -->|Strict Secret: 400| Client
    Privacy -->|Store Mapping TTL| Vault["Ephemeral Vault (Redis)"]
    Privacy -->|Masked Payload| Upstream["Upstream Adapter (OpenAI-Compatible)"]
    Upstream -->|Non-stream / SSE Stream| OutputScan["Output Secret Redaction + Stream Rehydrator"]
    Vault -->|Fetch & Delete Mapping| OutputScan
    OutputScan -->|Rehydrated Response| Client
    OutputScan -.->|INCRBY Tokens & Non-PII Event| Audit["Token Budget + Audit Logger (Redis / PostgreSQL)"]
```

### Core Invariants
1. **Zero Raw Personal Data Egress:** Personal Data detected by the Privacy Engine must never leave IronVeil to an Upstream Provider. Masking and Redaction apply to **all message roles** in `messages[]` (including `system`, `user`, and `assistant`).
2. **Zero Raw Personal Data Persistence:** PostgreSQL `audit_logs` must never store raw prompts, responses, or Personal Data values—only entity type counts and metadata.
3. **Fail-Closed Privacy Gate:** If any detector times out or raises an unexpected error, IronVeil rejects the request with `HTTP 503` rather than forwarding raw text.
4. **Irreversible Secret Redaction:** Detected Secrets are replaced with `<REDACTED_SECRET_N>` (never stored in the Ephemeral Vault, never rehydrated), or hard-blocked with `HTTP 400` when the tenant enables `strict_block_secrets`.
5. **Best-Effort Audit on All Outcomes:** Every terminal outcome (`allowed`, `masked`, `blocked_*`, `rate_limited`, `fail_closed`, `upstream_error`) emits an Audit Record. If writing `audit_logs` fails due to a transient Postgres error after a response is safely processed, IronVeil emits a structured non-PII error log rather than failing the already-protected response.

---

## 2. HTTP API Contract

### Endpoints
| Method | Path | Purpose | Milestone |
| :--- | :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (`stream: false` and `stream: true` SSE) | M1 |
| `GET` | `/health` | Liveness check (process up) | M1 |
| `GET` | `/ready` | Readiness check (Redis, Postgres, Privacy Engine, and Prompt Injection Guardrail when enabled) | M1/M3 |
| `GET` | `/inspector` | Thin HTML Live Redaction Inspector UI (dev/demo only, gated by `INSPECTOR_ENABLED`, no Virtual Key required, zero upstream/vault/audit side effects) | M2 |
| `POST` | `/inspector/inspect` | Live Privacy Engine inspection endpoint returning sanitized text, detected spans, entity counts, secrets redacted, and inspection latency (dev/demo only, gated by `INSPECTOR_ENABLED`, no Virtual Key required, zero upstream/vault/audit side effects) | M2 |

### Authentication
- Header: `Authorization: Bearer iv_<random_token>`
- IronVeil hashes the incoming bearer token with SHA-256 and looks up `tenants.api_key_hash`.
- Upstream provider credentials live exclusively in IronVeil server configuration (`UPSTREAM_BASE_URL`, `UPSTREAM_API_KEY`).

### Response Headers (Observability)
Returned on every `/v1/chat/completions` response:
- `X-IronVeil-Request-Id`: UUIDv4 for tracing and audit correlation.
- `X-IronVeil-Entities-Masked`: Integer count of masked Personal Data spans (never values).
- `X-IronVeil-Secrets-Redacted`: Integer count of ingress redacted Secrets (total ingress + egress count is recorded in `audit_logs.secrets_redacted`).
- `X-IronVeil-Overhead-Ms`: Proxy ingress processing time in milliseconds.

Additional error-specific headers:
- `Retry-After`: Integer seconds until the next UTC month boundary, returned only on `HTTP 429` (`token_budget_exceeded`).

### Error Contract (OpenAI-Compatible JSON)
```json
{
  "error": {
    "message": "Privacy inspection unavailable; request rejected (fail-closed).",
    "type": "ironveil_error",
    "param": null,
    "code": "privacy_engine_unavailable"
  }
}
```

| HTTP Status | `error.code` | Trigger |
| :--- | :--- | :--- |
| `400` | `invalid_request_error` | Malformed JSON body, non-object payload, or invalid request parameter (e.g., non-boolean `stream` or non-array `messages`) |
| `400` | `secret_blocked` | Secret detected and tenant has `strict_block_secrets = true` |
| `400` | `prompt_injection_blocked` | Prompt injection classifier exceeds threshold (M3) |
| `401` | `invalid_api_key` | Missing, unknown, or inactive Virtual Key |
| `429` | `token_budget_exceeded` | Tenant exceeded monthly token budget (M3) |
| `502` | `upstream_error` | Upstream Provider unreachable or returned 5xx |
| `503` | `service_unavailable` | Authentication store unavailable (**Fail-Closed**) |
| `503` | `privacy_engine_unavailable` | Detector timeout, model crash, or Vault failure (**Fail-Closed**) |

---

## 3. PostgreSQL Schema (Non-PII & Append-Only Audit)

Follows Postgres best practices: `uuid` keys, `timestamptz`, `text` over `varchar(n)`, `bigint` for counters/budgets, targeted composite indexes, and append-only enforcement on `audit_logs`.

```sql
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Tenants (Virtual Keys & Policy Configuration)
CREATE TABLE tenants (
    id                   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name                 text NOT NULL,
    api_key_hash         text NOT NULL UNIQUE,
    api_key_prefix       text NOT NULL, -- e.g. 'iv_live_8f3a' for support lookup
    is_active            boolean NOT NULL DEFAULT true,
    strict_block_secrets boolean NOT NULL DEFAULT false,
    monthly_token_budget bigint CHECK (monthly_token_budget IS NULL OR monthly_token_budget > 0),
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now()
);

-- 2. Immutable Non-PII Audit Logs
CREATE TABLE audit_logs (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id         uuid NOT NULL UNIQUE,
    tenant_id          uuid NOT NULL REFERENCES tenants(id),
    requested_model    text NOT NULL,
    is_streaming       boolean NOT NULL,
    outcome            text NOT NULL CHECK (outcome IN (
                           'allowed',
                           'masked',
                           'blocked_secret',
                           'blocked_injection',
                           'rate_limited',
                           'fail_closed',
                           'upstream_error'
                       )),
    entity_counts      jsonb NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"NIK": 1, "PERSON": 2}
    secrets_redacted   integer NOT NULL DEFAULT 0 CHECK (secrets_redacted >= 0),
    prompt_tokens      integer CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens  integer CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    proxy_overhead_ms  integer NOT NULL CHECK (proxy_overhead_ms >= 0),
    total_latency_ms   integer NOT NULL CHECK (total_latency_ms >= 0),
    created_at         timestamptz NOT NULL DEFAULT now()
);

-- Indexes aligned with query patterns (tenant timeline & security incident lookup)
CREATE INDEX idx_audit_logs_tenant_created_at
    ON audit_logs (tenant_id, created_at DESC);

CREATE INDEX idx_audit_logs_outcome_created_at
    ON audit_logs (outcome, created_at DESC)
    WHERE outcome <> 'allowed';

-- Append-only enforcement (prevents accidental UPDATE/DELETE of audit history)
CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_logs is append-only; UPDATE and DELETE are forbidden';
END;
$$;

CREATE TRIGGER trg_audit_logs_immutable
    BEFORE UPDATE OR DELETE ON audit_logs
    FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();
```

---

## 4. Redis Key Schema & TTL Design

| Key Pattern | Type | TTL | Purpose | Milestone |
| :--- | :--- | :--- | :--- | :--- |
| `iv:vault:{request_id}` | Hash (`placeholder -> raw_value`) | `120s` (configurable `VAULT_TTL_SECONDS`) | Ephemeral mapping for a single request. Explicitly deleted in `finally` when response/stream finishes; TTL is a safety net against crashes. | M1 |
| `iv:budget:{tenant_id}:{YYYY-MM}` | String (Integer) | 35 days | Monthly UTC token usage counter (pre-flight check + post-response `INCRBY`, Fail-Open on Redis errors; ADR-0008). | M3 |

### Placeholder Format
- Personal Data: `<IV_{ENTITY_TYPE}_{INDEX}>` (e.g., `<IV_NIK_1>`, `<IV_PERSON_1>`, `<IV_PHONE_1>`).
  - Distinct `<IV_...>` prefix minimizes collision with normal HTML/XML tags and gives the SSE sliding-window buffer a crisp trigger prefix.
  - Consistent within a single request: identical values map to the same Placeholder across all `messages[]`.
- Secret: `<REDACTED_SECRET_{INDEX}>` (one-way, never written to Redis).

---

## 5. Deep Module Layout (`src/ironveil/`)

Designed around deep modules: small interfaces at clean seams, complex logic hidden inside, testable through the interface.

```text
ironveil/
├── BENCHMARKS.md              # Consolidated V1 vs V2 benchmark report
├── CODING_STANDARDS.md
├── GLOSSARY.md
├── README.md
├── docker-compose.yml
├── pyproject.toml
├── benchmarks/                # Frozen datasets & Track A/B evaluation reports
├── docs/
│   ├── ARCHITECTURE.md
│   └── adr/
├── migrations/
│   └── 0001_initial_schema.sql
├── training/                  # Isolated Colab T4 training & ONNX INT8 export pipelines
├── src/ironveil/
│   ├── app.py                 # Thin FastAPI composition root & HTTP handlers
│   ├── config.py              # Typed Pydantic settings from environment
│   ├── auth/                  # Module: TenantAuthenticator (Virtual Key -> Tenant)
│   ├── proxy/                 # Module: RequestProxy (end-to-end proxy orchestration)
│   ├── inspector/             # Module: Dev-only /inspector service & HTML UI
│   ├── privacy/               # Module: PrivacyEngine (Layer 1 + Layer 2 + Overlap Resolver)
│   │   ├── engine.py          # Public interface: mask_messages()
│   │   ├── primitives.py      # Shared span primitives, overlap resolution, rehydration
│   │   ├── deterministic.py   # NIK Kemendagri, NPWP, HP, Luhn, Presidio context
│   │   ├── secrets.py         # Shannon entropy + credential regex patterns
│   │   ├── ner_token_onnx.py  # Default Layer 2: BIO token-classification ONNX adapter (M4)
│   │   ├── ner_onnx.py        # Legacy Layer 2: GLiNER ONNX adapter (M2 rollback)
│   │   └── postprocess.py     # Deterministic post-processing guardrails for neural spans
│   ├── vault/                 # Module: EphemeralVault (RedisVault + InMemoryVault)
│   ├── streaming/             # Module: StreamRehydrator (pure zero-I/O sliding window)
│   ├── upstream/              # Module: UpstreamClient (OpenAICompatibleUpstream + Fake)
│   ├── audit/                 # Module: AuditLogger (PostgresAuditLogger + InMemory)
│   ├── guardrails/            # M3/M4: Prompt Injection ONNX (non-system) + Output Secret Redaction
│   ├── ratelimit/             # M3: Redis Token Budget gate (Fail-Open, UTC monthly)
│   └── eval/                  # Shared dataset loaders, char-level & injection eval metrics
├── scripts/
│   └── demo_cs_bank.py        # OpenAI SDK drop-in demo (Indonesian CS Bank scenario)
└── tests/
    ├── unit/                  # Deterministic recognizers, secrets, StreamRehydrator, ONNX adapters
    └── integration/           # Full FastAPI proxy with FakeUpstream + Fail-Closed tests
```

### Key Module Seams
1. **`PrivacyEngine.mask_messages(messages, strict_block_secrets) -> MaskResult`**
   - Hides text normalization, parallel detector execution (Layer 1 + Layer 2), timeout enforcement (`asyncio.wait_for`), span overlap resolution (higher-priority/deterministic spans win over weaker overlaps), and placeholder assignment.
   - Raises `SecretBlockedError` (`400`) or `PrivacyEngineUnavailableError` (`503`).
2. **`StreamRehydrator.feed(delta: str) -> str` & `flush() -> str`**
   - Pure state machine with zero I/O.
   - Buffers up to `MAX_PLACEHOLDER_LEN` (e.g., 32 chars) whenever a partial `<IV_` prefix appears at the end of a chunk, releasing text immediately when no prefix match is possible.
   - Handles case-insensitive fallback (`<iv_nik_1>` → original value) in case an LLM alters placeholder casing.
3. **`EphemeralVault`**
   - Two adapters: `RedisVault` (production/Docker) and `InMemoryVault` (fast unit/integration tests).
4. **`UpstreamClient`**
   - Two adapters: `OpenAICompatibleUpstream` (`httpx.AsyncClient` with streaming support) and `FakeUpstream` (deterministic SSE chunk-splitting tests).

---

## 6. Milestone Roadmap & Verification Criteria

| Milestone | Scope | Verification (`verify:`) |
| :--- | :--- | :--- |
| **M1 (W1–2)** | Repo scaffold, Docker Compose (Redis + Postgres), Virtual Key auth, OpenAI proxy (stream & non-stream), Layer 1 (NIK/NPWP/HP/Luhn + Presidio context + Secret Scanner), Redis Ephemeral Vault, SSE `StreamRehydrator`, Postgres non-PII `audit_logs`, Fail-Closed `503`. | `pytest` proves: (a) NIK/NPWP/Luhn & hard-negative order IDs pass, (b) split SSE chunks (`"<IV_N"` + `"IK_1>"`) rehydrate cleanly, (c) detector timeout returns `503`, (d) Redis key deleted post-stream, (e) 0 raw PII in Postgres, (f) `demo_cs_bank.py` runs end-to-end via OpenAI SDK. |
| **M2 (W3)** | Layer 2 `GLiNER` ONNX parallel adapter + thin `/inspector` UI + V1 baseline metrics (Recall, Precision, FPR, p50/p95 latency). | `pytest` + benchmark script reports V1 Recall/FPR on synthetic Indonesian dataset & proxy overhead latency. |
| **M3 (W4)** | Per-Tenant UTC monthly **Token Budget** (`429` + `Retry-After`, Fail-Open on Redis errors, `stream_options.include_usage`), **Prompt Injection** ONNX (`400`, opt-in env flag, Fail-Closed `503` when enabled, per-message non-`system` before `PrivacyEngine`), **Output Secret Redaction** (in-place via `SecretDetector` before **Rehydration**, sliding-window on SSE). | `pytest` proves `429` budget enforcement & Fail-Open behavior, Output Secret Redaction on non-stream + split SSE chunks, and ASR + FPR eval on 100+ ID+EN injection payloads & benign hard-negatives. |
| **M4 (W5–6)** | Fine-tune multilingual `mDeBERTa-v3-base` (Colab T4) → ONNX INT8 for both **Prompt Injection V2** (sequence classification) and **Layer 2 BIO NER V2** (token classification for `PERSON` & `ADDRESS`, default backend) → `BENCHMARKS.md` (V1 vs V2). | Side-by-side V1 vs V2 ASR/FPR, Char Recall/F1, and CPU latency tables reproduced by eval scripts. |
