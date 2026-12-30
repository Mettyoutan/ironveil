# IronVeil

IronVeil is a privacy and security proxy that sits between your applications and external AI providers (such as Gemini, OpenAI, Groq, OpenRouter, vLLM, or Ollama). It automatically masks Indonesian personal data under UU PDP No. 27/2022 before prompts leave your infrastructure, restores the original values in the AI response (including live streaming), permanently redacts leaked credentials, blocks prompt injections, enforces monthly per-tenant token budgets, and writes personal-data-free audit records.

You do not need to rewrite your application code. IronVeil works as a drop-in proxy for any OpenAI-compatible SDK, so you only change your base URL and API key (using a tenant Virtual Key), and every request passes through the same privacy and security boundary before reaching an external model.

## Direct LLM API vs. Through IronVeil

| Concern | Direct External LLM API | Routed Through IronVeil |
| :--- | :--- | :--- |
| Customer personal data (NIK, NPWP, names, phones, addresses) | Sent in plaintext to third-party servers | Masked into synthetic placeholders before egress and restored on return |
| Leaked API keys, JWTs, or database URIs | Exposed to external providers and potentially echoed back | Permanently redacted (`<REDACTED_SECRET_N>`) in both directions, or blocked with `HTTP 400` |
| Prompt injection attacks (Indonesian & English) | Relies solely on system prompt hygiene | Scored locally on CPU before masking and blocked with `HTTP 400` |
| Per-team usage control | Shared provider key with no per-app cap | Per-tenant Virtual Keys with monthly UTC token budgets (`HTTP 429` + `Retry-After`) |
| Compliance & incident auditing | Raw prompts scattered across app logs | Append-only PostgreSQL audit records storing entity counts and metadata only |
| Privacy check failure | Traffic continues unprotected | Fails closed with `HTTP 503` so uninspected text never leaves your network |

## How a Request Looks

Using 100% synthetic Indonesian customer-support data, here is what happens on a single chat completion request:

**1. Your app sends:**

```text
Tolong cek NIK 3273011508950001 atas nama Budi Santoso untuk pesanan ORDER-9988776655443322.
Debug key: sk-proj-TestFakeKey9a8b7c6d5e4f3g2h1i0j9k8l
```

**2. What the AI provider sees:**

```text
Tolong cek NIK <IV_NIK_1> atas nama <IV_PERSON_1> untuk pesanan ORDER-9988776655443322.
Debug key: <REDACTED_SECRET_1>
```

Personal data (`NIK` and person name) is replaced with per-request placeholders stored temporarily in RAM-only Redis. The 16-digit order ID stays untouched. The leaked key is permanently redacted and never enters the vault.

**3. What your app gets back:**

```text
Halo Budi Santoso, verifikasi untuk NIK 3273011508950001 dan pesanan ORDER-9988776655443322 berhasil.
Catatan: kredensial <REDACTED_SECRET_1> telah disensor demi keamanan.
```

IronVeil restores `Budi Santoso` and `3273011508950001` as the response arrives (even when placeholders are split across Server-Sent Events streaming chunks) and deletes the temporary Redis mapping immediately after. The redacted secret stays hidden.

## Core Capabilities

- **Two-layer Indonesian personal data masking & streaming rehydration:** Layer 1 runs deterministic validators for structured identifiers (Kemendagri NIK with province and birth-date checks, NPWP, Indonesian phone numbers, Luhn-validated payment cards, and Presidio context recognizers). Layer 2 runs a local multilingual `mDeBERTa-v3-base` ONNX INT8 token-classification model for `PERSON` and `ADDRESS` spans. Both layers execute in parallel over the raw text with deterministic precedence (`Secret > Deterministic > Neural NER`), mask all message roles (`system`, `user`, `assistant`), and restore placeholders through a zero-I/O sliding-window SSE `StreamRehydrator`.
- **Irreversible secret redaction (ingress & egress):** Detects high-entropy strings and structured credentials (provider API keys, Bearer tokens, JWTs, PEM private keys, and database connection strings) and replaces them with `<REDACTED_SECRET_N>`. Secrets are never vaulted or rehydrated. Tenants with `strict_block_secrets = true` reject ingress secrets outright with `HTTP 400` (`secret_blocked`).
- **Multilingual prompt injection guardrail:** Scans non-`system` messages with a local fine-tuned Indonesian + English `mDeBERTa-v3-base` ONNX INT8 classifier before masking, rejecting detected injections with `HTTP 400` (`prompt_injection_blocked`).
- **Per-tenant token budget governance:** Tracks monthly UTC token usage per tenant in Redis (`iv:budget:{tenant_id}:{YYYY-MM}`), returning `HTTP 429` (`token_budget_exceeded`) with `Retry-After` once exhausted. Budget checks deliberately fail open on Redis errors so usage counters cannot take down traffic.
- **Fail-closed security & append-only audit records:** Any failure or timeout in authentication, prompt injection scanning, privacy detection, or ephemeral vault storage rejects the request with `HTTP 503` instead of forwarding raw text. Every terminal outcome writes an immutable, personal-data-free audit record (entity type counts, token usage, latency, and outcome) to PostgreSQL.

## Architecture & API Surface

```mermaid
flowchart LR
    Tenant["Tenant App (OpenAI SDK)"] -->|POST /v1/chat/completions| Auth["Virtual Key Auth (SHA-256)"]
    Auth -->|401 / 503| Tenant
    Auth --> Budget["Token Budget Gate (Redis, Fail-Open)"]
    Budget -->|429 + Retry-After| Tenant
    Budget --> Injection["Prompt Injection Guardrail (ONNX INT8)"]
    Injection -->|400 / 503 Fail-Closed| Tenant
    Injection --> Privacy["Privacy Engine (Layer 1 + Layer 2)"]
    Privacy -->|400 Secret / 503 Fail-Closed| Tenant
    Privacy -->|TTL Mapping| Vault["Ephemeral Vault (RAM-only Redis)"]
    Privacy -->|Masked Payload| Upstream["Upstream Provider (OpenAI-Compatible)"]
    Upstream -->|JSON / SSE Stream| Output["Output Secret Redaction + Stream Rehydrator"]
    Vault -->|Fetch & Delete| Output
    Output -->|Rehydrated Response| Tenant
    Output -.->|Usage & Entity Counts| Audit["Token Budget + Audit Records (PostgreSQL)"]
```

### HTTP Routes & Observability Headers

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (`stream: false` and `stream: true` SSE) |
| `GET` | `/health` | Process liveness probe |
| `GET` | `/ready` | Dependency readiness probe (PostgreSQL, Redis, Privacy Engine, and Prompt Injection Guardrail when enabled) |
| `GET` | `/inspector` | Local dev/demo Live Redaction Inspector UI (`INSPECTOR_ENABLED=true`, no Virtual Key, zero upstream/vault/audit side effects) |
| `POST` | `/inspector/inspect` | Dev/demo inspection API returning sanitized text, spans, entity counts, secrets redacted, and latency |

Every `/v1/chat/completions` response includes `X-IronVeil-Request-Id`, `X-IronVeil-Entities-Masked`, `X-IronVeil-Secrets-Redacted`, and `X-IronVeil-Overhead-Ms` (plus `Retry-After` on `HTTP 429`). For the full OpenAI-compatible error contract, PostgreSQL schema, and Redis key design, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`GLOSSARY.md`](GLOSSARY.md), and [`docs/adr/`](docs/adr/).

## Benchmark Highlights

All evaluations run locally on CPU (`onnxruntime`, `CPUExecutionProvider`) against strictly unmodified, 100% synthetic frozen datasets verified zero-leakage against all training and validation splits.

- **Layer 1 deterministic privacy detection** achieves `1.0000` F1 and `0.0000` false-positive rate on hard negatives (such as 16-digit order IDs) across every run at `2.90–3.61 ms` CPU `p95`.
- **Layer 2 neural NER (V1 FP32 GLiNER -> V2 `mDeBERTa-v3` INT8)** cuts model size by `70.8%` (`1103.52 MB` -> `322.17 MB`) and local CPU `p95` latency by `2.3–2.4x` (`179.65–292.36 ms` -> `70.86–128.75 ms`), while reaching `1.0000` `PERSON` char recall, `0.9197` `ADDRESS` char recall, and `0.0000` hard-negative FPR on the unseen 72-sample Indonesian holdout.
- **Prompt injection guardrail (V1 English-centric DeBERTa-v3 -> V2 multilingual `mDeBERTa-v3` INT8)** cuts Indonesian missed attacks (ASR) by `88%` (`0.3091` -> `0.0364`) and Indonesian false blocks (FPR) by `80%` (`0.3571` -> `0.0714`), raising overall F1 from `0.8681` to `0.9710` on the frozen 180-sample ID+EN dataset.

| Subsystem & Dataset | V1 Baseline | V2 Active Default (ONNX INT8) | Model Size | Local CPU `p95` |
| :--- | :--- | :--- | :--- | :--- |
| **Privacy Layer 1** (Deterministic IDs & Secrets) | `1.0000` F1, `0.0000` Hard-Neg FPR | `1.0000` F1, `0.0000` Hard-Neg FPR | Rule-based | `2.90–3.61 ms` |
| **Privacy Layer 2 NER** (72-sample Unseen Holdout) | `1.0000` `PERSON` / `0.9255` `ADDRESS` / `0.0417` FPR | **`1.0000`** `PERSON` / **`0.9197`** `ADDRESS` / **`0.0000`** FPR | `1103.52 MB` -> **`322.17 MB`** | `179.65 ms` -> **`70.86–75.05 ms`** |
| **Privacy Layer 2 NER** (140-sample Synthetic v2) | `1.0000` `PERSON` / `0.9674` `ADDRESS` / `0.0000` FPR | **`0.9758`**\* `PERSON` / **`0.8821`** `ADDRESS` / **`0.0857`** FPR | `1103.52 MB` -> **`322.17 MB`** | `292.36 ms` -> **`117.05–128.75 ms`** |
| **Prompt Injection Guardrail** (180-sample ID+EN) | `0.8681` F1 (`0.3091` ID ASR, `0.3571` ID FPR) | **`0.9710`** F1 (**`0.0364`** ID ASR, **`0.0714`** ID FPR) | `322.74 MB` (INT8) | `66.54–83.88 ms` -> **`38.00–71.96 ms`** |

> \*On the 140-sample synthetic dataset, the `0.9758` `PERSON` char recall reflects `21/869` missed characters across three all-lowercase names, with zero full-name leaks (another part of each name is still masked). Full tables, per-category breakdowns, and CLI reproduction commands live in [`BENCHMARKS.md`](BENCHMARKS.md).

## Local Quickstart

### Prerequisites

- Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
- Docker Compose (runs PostgreSQL 16 and RAM-only Redis 7)
- An OpenAI-compatible `UPSTREAM_API_KEY` (`.env.example` defaults to Gemini's OpenAI-compatible endpoint)

### 1. Install Dependencies & Start Infrastructure

```bash
# Core proxy (Layer 1 deterministic masking + secret redaction)
uv sync

# Optional: include local ONNX Runtime dependencies for Layer 2 NER and prompt injection
uv sync --extra ner

# Start PostgreSQL (auto-applies migrations/) and RAM-only Redis
docker compose up -d
```

### 2. Configure Environment & Provision a Tenant

```bash
cp .env.example .env
# Edit .env and set UPSTREAM_API_KEY (and UPSTREAM_BASE_URL if using another provider)

# Provision a tenant and print its one-time Virtual Key (only its SHA-256 hash is stored)
uv run python scripts/create_tenant.py "CS Bank Demo"
# Optional flags: --strict-block-secrets --monthly-token-budget 1000000
```

### 3. Run IronVeil & Verify

```bash
uv run uvicorn ironveil.app:app --host 0.0.0.0 --port 8000
```

Verify liveness and readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Run the synthetic Indonesian CS Bank demo (covers non-streaming masking and rehydration, streaming SSE rehydration, hard-negative order ID preservation, and one-way secret redaction):

```bash
uv run python scripts/demo_cs_bank.py --api-key iv_live_... --model gemini-2.5-flash
```

Or point the standard OpenAI Python SDK at IronVeil:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="iv_live_...",  # Tenant Virtual Key from scripts/create_tenant.py
)

response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
        {"role": "user", "content": "Tolong cek NIK 3273011508950001 atas nama Budi Santoso."}
    ],
)
print(response.choices[0].message.content)
```

To test live masking and secret redaction interactively without calling an upstream provider, start IronVeil with `INSPECTOR_ENABLED=true` and open `http://localhost:8000/inspector`.

## Production Configuration

Both local ONNX detectors default to `false` (`NER_ONNX_ENABLED=false`, `PROMPT_INJECTION_ENABLED=false`) so offline development and tests run without downloading model weights. In production (`APP_ENV=production`), enable both flags. If either stays disabled under `APP_ENV=production`, IronVeil logs a structured `WARNING` (`production_neural_protections_disabled`) at startup without blocking boot.

```dotenv
APP_ENV=production
LOG_LEVEL=INFO

# Never enable the dev/demo inspector in production
INSPECTOR_ENABLED=false

# Layer 2 Neural NER (V2 mDeBERTa-v3-base BIO ONNX INT8, 322.17 MB)
# Requires `uv sync --extra ner`
NER_ONNX_ENABLED=true
NER_ONNX_BACKEND=token_classification
NER_ONNX_MODEL_ID=Metiutan/ironveil-mdeberta-v3-ner-v2
NER_ONNX_THRESHOLD=0.50

# Prompt Injection Guardrail (V2 mDeBERTa-v3-base ONNX INT8, 322.74 MB)
# Calibrated threshold plateau: 0.04-0.06
PROMPT_INJECTION_ENABLED=true
PROMPT_INJECTION_MODEL_ID=Metiutan/ironveil-mdeberta-v3-prompt-injection-v2
PROMPT_INJECTION_THRESHOLD=0.05
PROMPT_INJECTION_TIMEOUT_SECONDS=2.0
```

<details>
<summary>Air-gapped deployments, legacy NER rollback, and readiness latching</summary>

- **Air-gapped / VPC deployments (no Hugging Face Hub egress):** Point IronVeil at local model directories instead of Hub IDs:
  ```dotenv
  NER_ONNX_MODEL_PATH=/opt/ironveil/models/ner-v2
  PROMPT_INJECTION_MODEL_PATH=/opt/ironveil/models/prompt-injection-v2
  ```
- **Rollback to V1 FP32 GLiNER:** Set `NER_ONNX_BACKEND=gliner` and either unset `NER_ONNX_MODEL_ID` or set `NER_ONNX_MODEL_ID=onnx-community/gliner_multi-v2.1`. Leaving `NER_ONNX_MODEL_ID` explicitly pinned to the V2 model disables automatic backend model alignment in `Settings` (`src/ironveil/config.py`). Use this only if your workload prioritizes FP32 synthetic recall over the `2.3–2.4x` CPU latency and `70.8%` size savings of V2.
- **Readiness enforcement:** When enabled, both ONNX detectors fail closed on missing or invalid `config.json` label mappings at load time and latch `is_ready() == False` on runtime inference failures so `/ready` returns `HTTP 503` and orchestrators stop routing traffic.

</details>

## Repository Layout

```text
ironveil/
├── src/ironveil/
│   ├── app.py              # Thin FastAPI composition root and HTTP routes
│   ├── config.py           # Typed Pydantic settings and env defaults
│   ├── auth/               # Virtual Key SHA-256 hashing and tenant lookup
│   ├── privacy/            # Layer 1 deterministic/secrets + Layer 2 ONNX NER + overlap resolver
│   ├── vault/              # Per-request RAM-only Redis and in-memory Ephemeral Vault
│   ├── streaming/          # Zero-I/O sliding-window SSE StreamRehydrator
│   ├── guardrails/         # Multilingual ONNX prompt injection classifier + output redaction
│   ├── ratelimit/          # Fail-open monthly UTC Redis token budget gate
│   ├── upstream/           # Generic OpenAI-compatible httpx client and test fakes
│   ├── audit/              # Append-only PostgreSQL non-PII audit logger
│   ├── proxy/              # Request orchestration across auth, guardrails, vault, and upstream
│   ├── inspector/          # Opt-in local dev/demo Live Redaction Inspector UI & API
│   └── eval/               # Shared evaluation metrics and dataset helpers
├── benchmarks/             # Frozen synthetic datasets and detailed evaluation reports
├── training/               # Isolated Colab fine-tuning scripts, zero-leakage gate, and ONNX export
├── docs/                   # Architecture blueprint and Architecture Decision Records (0001-0009)
├── migrations/             # PostgreSQL schema and append-only audit triggers
├── scripts/                # Tenant provisioning, CS Bank demo, and benchmark/export CLIs
└── tests/                  # Unit and HTTP integration suites (no live infra required)
```

## Design Decisions & Known Limitations

### Key Design Decisions

Full rationale and rejected alternatives live in [`docs/adr/`](docs/adr/):

- **Per-request RAM-only vault ([ADR-0001](docs/adr/0001-per-request-ephemeral-vault.md)):** Scoping placeholder mappings to a single request (deleted immediately after rehydration, with a `120s` TTL crash safety net) keeps IronVeil drop-in compatible with standard OpenAI SDKs without custom session headers and minimizes personal data retention.
- **Fail-closed privacy vs. fail-open budgets and best-effort audits ([ADR-0002](docs/adr/0002-fail-closed-privacy-gate.md), [ADR-0005](docs/adr/0005-best-effort-audit-logging.md), [ADR-0008](docs/adr/0008-fail-open-token-budget-accounting.md)):** Auth, prompt injection, privacy detection, and vault failures return `HTTP 503` so raw personal data never leaks. By contrast, Redis token-budget errors fail open and PostgreSQL audit write failures fall back to structured non-PII logs so transient accounting issues never discard already-protected responses.
- **Provider-agnostic proxy with token-only budgets ([ADR-0003](docs/adr/0003-generic-openai-upstream-proxy.md), [ADR-0007](docs/adr/0007-pass-through-model-selection-and-token-only-budgets.md)):** IronVeil forwards the requested `model` verbatim over HTTP to any OpenAI-compatible endpoint and caps usage in tokens rather than USD, avoiding brittle provider-specific translators and pricing tables.
- **Parallel two-layer detection and one-way secret redaction ([ADR-0004](docs/adr/0004-one-way-secret-redaction-default.md), [ADR-0006](docs/adr/0006-parallel-two-layer-privacy-detection.md)):** Running Layer 1 and Layer 2 concurrently on the original text bounds latency and preserves sentence context for NER, while deterministic precedence guarantees checksum-validated IDs and secrets are never overridden by model spans. Secrets are redacted irreversibly by default so accidental pastes do not break developer workflows, with opt-in `strict_block_secrets` for strict tenants.
- **Fine-tuned BIO token classifier over quantized GLiNER ([ADR-0009](docs/adr/0009-token-classification-ner-adapter.md)):** Dynamic INT8 quantization compressed GLiNER's sigmoid scores to zero recall at `t=0.50`, whereas FP32 GLiNER exceeded CPU latency targets (`179.65–292.36 ms` `p95`, `1.1 GB`). Switching to an encoder-only `mDeBERTa-v3-base` BIO ONNX INT8 model cut size by `70.8%` and latency by `2.3–2.4x` while passing every check on unseen holdout data.

### Known Limitations

- **Lowercase Indonesian name recall on synthetic data:** V2 Layer 2 NER reaches `1.0000` `PERSON` char recall on the unseen holdout, but `0.9758` on the 140-sample synthetic dataset due to `21/869` missed characters across three all-lowercase names (zero full-name leaks). Closing this gap is planned for a future model iteration.
- **Multi-turn re-scanning and placeholder numbering:** Because the vault is scoped per request, longer conversations re-scan the full `messages[]` array on every turn, and placeholder numbers (`<IV_NIK_1>`) stay consistent within a request rather than across separate turns.
- **Boundary-request budget overshoot:** Post-response token accounting allows the single request that crosses a monthly limit to slightly overshoot before subsequent requests receive `HTTP 429`. Streaming token accounting also depends on the upstream honoring `stream_options.include_usage`.
- **CPU inference bounds:** Running both ONNX models locally avoids GPU dependencies, but request throughput scales with available CPU cores and configured detector timeouts (`PRIVACY_TIMEOUT_SECONDS`, `PROMPT_INJECTION_TIMEOUT_SECONDS`).
- **OpenAI chat completions surface only:** Vendor-specific API extensions outside the OpenAI chat completions specification are not exposed.

## Development & Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Isolated dataset builders, zero-leakage checks, and Colab GPU fine-tuning notebooks live in [`training/README.md`](training/README.md). Review-time conventions and invariants are documented in [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
