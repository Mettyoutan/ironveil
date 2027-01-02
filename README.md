# IronVeil

[![CI](https://github.com/Mettyoutan/ironveil/actions/workflows/ci.yml/badge.svg)](https://github.com/Mettyoutan/ironveil/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Redis 7](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_INT8-005CED?logo=onnx&logoColor=white)

**IronVeil is a privacy and security proxy that sits between your applications and external AI providers** (Gemini, OpenAI, Groq, OpenRouter, vLLM, or Ollama). Point any OpenAI-compatible SDK at IronVeil by changing `base_url` and `api_key`: Indonesian personal data under UU PDP No. 27/2022 is masked before egress and restored in the response (including SSE streaming), leaked secrets are permanently redacted, and prompt injections are blocked on local CPU.

### Hard Guarantees & Proven Local-CPU Accuracy

**Enforced by architecture (hard invariants):**
- **Fail-closed privacy boundary:** Any error or timeout in auth, prompt-injection scanning, privacy detection, or vault storage returns `HTTP 503`. Uninspected text never leaves your network.
- **Zero personal data on disk or in audit logs:** Placeholder mappings live only in RAM-only Redis per request and are deleted right after rehydration. PostgreSQL audit records store entity counts and metadata only.
- **Zero secret rehydration:** Detected API keys, JWTs, private keys, and DB URIs are replaced with `<REDACTED_SECRET_N>` in both directions (or blocked with `HTTP 400`) and never enter the vault.

**Measured on frozen, zero-leakage CPU benchmarks (no GPU required):**
- **100% F1 / 0% false positives** on structured Indonesian IDs & secrets (`NIK`, `NPWP`, phone, payment card, credentials) at `2.9–3.6 ms` CPU `p95`.
- **100% `PERSON` recall / 92.0% `ADDRESS` recall / 0% false positives** on the unseen Indonesian holdout (`70.9–75.1 ms` CPU `p95`).
- **97.5% prompt injections blocked** (`96.4%` Indonesian, `98.2%` English, `100%` code-switched; `97.1%` F1) at `38.0–72.0 ms` CPU `p95`.

## Direct LLM API vs. Through IronVeil

| Concern | Direct External LLM API | Routed Through IronVeil |
| :--- | :--- | :--- |
| Customer personal data (NIK, NPWP, names, phones, addresses) | Sent in plaintext to third-party servers | Masked into per-request placeholders before egress and restored on return |
| Leaked API keys, JWTs, or database URIs | Exposed to external providers and potentially echoed back | Permanently redacted (`<REDACTED_SECRET_N>`) in both directions, or blocked with `HTTP 400` |
| Prompt injection attacks (Indonesian & English) | Relies solely on system prompt hygiene | Scored locally on CPU before masking and blocked with `HTTP 400` |
| Per-team usage control | Shared provider key with no per-app cap | Per-tenant Virtual Keys with monthly UTC token budgets (`HTTP 429` + `Retry-After`) |
| Compliance & incident auditing | Raw prompts scattered across app logs | Append-only PostgreSQL audit records storing entity counts and metadata only |
| Privacy check failure | Traffic continues unprotected | Fails closed with `HTTP 503` so uninspected text never leaves your network |

## How a Request Looks

Using 100% synthetic Indonesian customer-support data, here is a single chat completion request end to end:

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

Personal data (`NIK` and person name) is replaced with temporary placeholders in RAM-only Redis. The 16-digit order ID stays untouched, and the leaked key is permanently redacted.

**3. What your app gets back:**

```text
Halo Budi Santoso, verifikasi untuk NIK 3273011508950001 dan pesanan ORDER-9988776655443322 berhasil.
Catatan: kredensial <REDACTED_SECRET_1> telah disensor demi keamanan.
```

IronVeil restores `Budi Santoso` and `3273011508950001` as chunks arrive (even across split SSE frames), then deletes the Redis mapping immediately. The redacted secret stays hidden.

![IronVeil Live Redaction Inspector showing Layer 1 deterministic NIK masking, Layer 2 neural PERSON masking, and irreversible Secret redaction in 69.79 ms](docs/assets/inspector-demo.png)

## Proven Accuracy & Benchmarks

All evaluations run locally on CPU (`onnxruntime`, `CPUExecutionProvider`) against strictly unmodified, 100% synthetic frozen datasets verified zero-leakage against all training and validation splits.

- **Layer 1 deterministic privacy & secrets:** `100%` F1 and `0%` hard-negative false-positive rate (including 16-digit order IDs) at `2.9–3.6 ms` CPU `p95`.
- **Layer 2 neural NER ([`ironveil-mdeberta-v3-ner-v2`](https://huggingface.co/Metiutan/ironveil-mdeberta-v3-ner-v2) ONNX INT8):** Cuts model size by `70.8%` (`1103.5 MB` -> `322.2 MB`) and CPU `p95` latency by `2.3–2.4x` vs. V1 FP32 GLiNER, reaching `100%` `PERSON` recall, `92.0%` `ADDRESS` recall, and `0%` hard-negative FPR on the unseen 72-sample holdout.
- **Prompt injection guardrail ([`ironveil-mdeberta-v3-prompt-injection-v2`](https://huggingface.co/Metiutan/ironveil-mdeberta-v3-prompt-injection-v2) ONNX INT8):** Cuts missed Indonesian attacks by `88%` (`30.9%` -> `3.6%`) and Indonesian false blocks by `80%` (`35.7%` -> `7.1%`), blocking `97.5%` of attacks overall (`97.1%` F1) on the frozen 180-sample ID+EN+mixed dataset.

| Subsystem & Dataset | V1 Baseline | V2 Active Default (ONNX INT8) | Model Size | Local CPU `p95` |
| :--- | :--- | :--- | :--- | :--- |
| **Privacy Layer 1** (NIK, NPWP, Phone, Card, Secret) | `100%` F1, `0%` Hard-Neg FPR | **`100%`** F1, **`0%`** Hard-Neg FPR | Rule-based | `2.9–3.6 ms` |
| **Privacy Layer 2 NER** (72-sample Unseen Holdout) | `100%` `PERSON` / `92.6%` `ADDRESS` / `4.2%` FPR | **`100%`** `PERSON` / **`92.0%`** `ADDRESS` / **`0%`** FPR | `1103.5 MB` -> **`322.2 MB`** | `179.7 ms` -> **`70.9–75.1 ms`** |
| **Privacy Layer 2 NER** (140-sample Synthetic v2) | `100%` `PERSON` / `96.7%` `ADDRESS` / `0%` FPR | **`97.6%`**\* `PERSON` / **`88.2%`** `ADDRESS` / **`8.6%`** FPR | `1103.5 MB` -> **`322.2 MB`** | `292.4 ms` -> **`117.1–128.8 ms`** |
| **Prompt Injection** (180-sample ID+EN+Mixed) | `85.0%` blocked, `86.8%` F1 (`30.9%` ID miss, `35.7%` ID FPR) | **`97.5%`** blocked, **`97.1%`** F1 (**`3.6%`** ID miss, **`7.1%`** ID FPR) | `322.7 MB` (INT8) | `66.5–83.9 ms` -> **`38.0–72.0 ms`** |

> \*On the 140-sample synthetic dataset, `97.6%` `PERSON` char recall reflects `21/869` missed characters across three all-lowercase names, with zero full-name leaks (another part of each name is still masked). Full decimals, per-category breakdowns, and CLI reproduction commands live in [`BENCHMARKS.md`](BENCHMARKS.md).

## Core Capabilities

- **Parallel two-layer masking & SSE rehydration:** Runs Layer 1 deterministic validators (Kemendagri NIK, NPWP, phone, Luhn card, Presidio) and Layer 2 `mDeBERTa-v3` ONNX INT8 NER (`PERSON`, `ADDRESS`) concurrently with `Secret > Deterministic > Neural NER` precedence, then restores placeholders over streaming responses via a zero-I/O sliding-window `StreamRehydrator`.
- **Irreversible secret redaction (ingress & egress):** Redacts API keys, Bearer tokens, JWTs, PEM keys, and DB URIs to `<REDACTED_SECRET_N>` in both directions, with optional per-tenant `strict_block_secrets` (`HTTP 400`).
- **Multilingual prompt injection guardrail:** Scans non-`system` messages on CPU with a fine-tuned ID+EN `mDeBERTa-v3` ONNX INT8 classifier before masking and rejects attacks with `HTTP 400` (`prompt_injection_blocked`).
- **Per-tenant token budgets:** Tracks monthly UTC token usage in Redis (`iv:budget:{tenant_id}:{YYYY-MM}`) with `HTTP 429` + `Retry-After` on exhaustion; fails open on Redis errors so counters never block traffic.
- **Fail-closed security & append-only audits:** Rejects requests with `HTTP 503` on any security or vault failure, and writes immutable, personal-data-free audit records to PostgreSQL.

## Local Quickstart

### Prerequisites

- Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
- Docker Compose (PostgreSQL 16 + RAM-only Redis 7)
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

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Run the synthetic Indonesian CS Bank demo (non-streaming, SSE streaming, hard-negative order IDs, and one-way secret redaction):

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

To inspect masking interactively without an upstream provider, run with `INSPECTOR_ENABLED=true` and open `http://localhost:8000/inspector`.

## Architecture & API Surface

```mermaid
flowchart TD
    Tenant["Tenant App (OpenAI SDK)"] -->|POST /v1/chat/completions| Auth

    subgraph Ingress["Ingress Inspection (Fail-Closed)"]
        Auth["Virtual Key Auth (SHA-256)"] --> Budget["Token Budget Gate (Redis, Fail-Open)"]
        Budget --> Injection["Prompt Injection Guardrail (ONNX INT8)"]
        Injection --> Privacy["Privacy Engine (Layer 1 + Layer 2 NER)"]
    end

    Privacy -->|TTL Mapping| Vault["Ephemeral Vault (RAM-only Redis)"]
    Privacy -->|Masked Payload| Upstream["Upstream Provider (OpenAI-Compatible)"]

    subgraph Egress["Egress Restoration & Audit"]
        Output["Secret Redaction + SSE Stream Rehydrator"]
        Audit["Token Budget + Non-PII Audit (PostgreSQL)"]
    end

    Upstream -->|JSON / SSE Stream| Output
    Vault -->|Fetch & Delete| Output
    Output -->|Rehydrated Response| Tenant
    Output -.->|Counts & Usage Only| Audit
```

*Policy rejections return `HTTP 401` (auth), `HTTP 429` + `Retry-After` (budget), or `HTTP 400` (prompt injection / strict secret block). Any error or timeout in Auth, Prompt Injection, Privacy Engine, or Vault returns `HTTP 503`.*

### HTTP Routes & Observability Headers

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (`stream: false` and `stream: true` SSE) |
| `GET` | `/health` | Process liveness probe |
| `GET` | `/ready` | Dependency readiness probe (PostgreSQL, Redis, Privacy Engine, and Prompt Injection Guardrail when enabled) |
| `GET` | `/inspector` | Local dev/demo Live Redaction Inspector UI (`INSPECTOR_ENABLED=true`, no Virtual Key, zero side effects) |
| `POST` | `/inspector/inspect` | Dev/demo inspection API returning sanitized text, spans, entity counts, secrets redacted, and latency |

Every `/v1/chat/completions` response includes `X-IronVeil-Request-Id`, `X-IronVeil-Entities-Masked`, `X-IronVeil-Secrets-Redacted`, and `X-IronVeil-Overhead-Ms`. For the full error contract, schema, and Redis key design, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`GLOSSARY.md`](GLOSSARY.md), and [`docs/adr/`](docs/adr/).

## Production Configuration

Both ONNX detectors default to `false` so offline dev and tests run without downloading weights. In production (`APP_ENV=production`), enable both; if either stays disabled, IronVeil logs a `WARNING` (`production_neural_protections_disabled`) at startup.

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
- **Rollback to V1 FP32 GLiNER:** Set `NER_ONNX_BACKEND=gliner` and unset `NER_ONNX_MODEL_ID` (or set `onnx-community/gliner_multi-v2.1`). Keeping `NER_ONNX_MODEL_ID` pinned to V2 disables automatic backend alignment in `src/ironveil/config.py`.
- **Readiness enforcement:** Both ONNX detectors fail closed on missing/invalid `config.json` label maps at load time and latch `is_ready() == False` on runtime inference failures so `/ready` returns `HTTP 503`.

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

- **Per-request RAM-only vault ([ADR-0001](docs/adr/0001-per-request-ephemeral-vault.md)):** Mappings expire right after rehydration (with a `120s` TTL crash safety net), keeping OpenAI SDK compatibility without custom session headers.
- **Fail-closed security vs. fail-open budgets ([ADR-0002](docs/adr/0002-fail-closed-privacy-gate.md), [ADR-0005](docs/adr/0005-best-effort-audit-logging.md), [ADR-0008](docs/adr/0008-fail-open-token-budget-accounting.md)):** Security and vault errors return `HTTP 503`; Redis budget errors fail open and PostgreSQL audit failures fall back to non-PII structured logs.
- **Provider-agnostic proxy & token-only budgets ([ADR-0003](docs/adr/0003-generic-openai-upstream-proxy.md), [ADR-0007](docs/adr/0007-pass-through-model-selection-and-token-only-budgets.md)):** Forwards `model` verbatim to any OpenAI-compatible endpoint and caps usage in tokens rather than provider pricing tables.
- **Parallel detection & one-way secret redaction ([ADR-0004](docs/adr/0004-one-way-secret-redaction-default.md), [ADR-0006](docs/adr/0006-parallel-two-layer-privacy-detection.md)):** Layer 1 and Layer 2 run concurrently on raw text with deterministic precedence; secrets redact irreversibly by default (with opt-in `strict_block_secrets`).
- **Fine-tuned BIO NER over quantized GLiNER ([ADR-0009](docs/adr/0009-token-classification-ner-adapter.md)):** Dynamic INT8 broke GLiNER's sigmoid scores (`0%` recall at `t=0.50`), so IronVeil uses a fine-tuned `mDeBERTa-v3-base` BIO ONNX INT8 model (`70.8%` smaller, `2.3–2.4x` faster on CPU).

### Known Limitations

- **All-lowercase Indonesian names on synthetic data:** V2 NER reaches `100%` `PERSON` recall on unseen holdout, but `97.6%` on the 140-sample synthetic set (`21/869` missed chars across three lowercase names, zero full-name leaks).
- **Multi-turn re-scanning:** Per-request vaults re-scan the full `messages[]` array each turn; placeholder numbers (`<IV_NIK_1>`) stay consistent within a request rather than across turns.
- **Boundary-request budget overshoot:** Post-response accounting allows the single crossing request to slightly overshoot before subsequent calls get `HTTP 429`; streaming usage requires upstream support for `stream_options.include_usage`.
- **CPU throughput & API scope:** Local ONNX throughput scales with CPU cores and detector timeouts, and only the OpenAI chat completions surface is exposed.

## Development & Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Isolated dataset builders, zero-leakage checks, and Colab GPU fine-tuning notebooks live in [`training/README.md`](training/README.md). Review-time conventions are documented in [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
