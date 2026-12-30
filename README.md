# IronVeil

IronVeil is a drop-in OpenAI-compatible reverse proxy that enforces Indonesian UU PDP (No. 27/2022) **Personal Data** **Masking**, irreversible **Secret** **Redaction**, **Prompt Injection** **Guardrail** checks, and per-**Tenant** **Token Budget** governance before any **Request** reaches an external **Upstream Provider**.

Point any OpenAI SDK application at IronVeil with a **Tenant** **Virtual Key**. IronVeil masks **Personal Data** across every message role (`system`, `user`, `assistant`), stores the short-lived mapping in a RAM-only Redis **Ephemeral Vault**, streams or returns responses with **Rehydration** intact, redacts leaked **Secrets** in both directions, and writes a **Personal Data**-free **Audit Record** to PostgreSQL.

## Core Capabilities

- **Two-Layer Personal Data Masking & Rehydration:** Layer 1 detects structured Indonesian and financial entities deterministically (NIK Kemendagri with province/date validation, NPWP, Indonesian phone numbers, Luhn-validated payment cards, and Presidio context recognizers). Layer 2 runs a local multilingual `mDeBERTa-v3-base` ONNX INT8 BIO token-classification model (`PERSON` and `ADDRESS`) in parallel with deterministic precedence (`Secret > Deterministic > Neural NER`). Detected values are replaced with per-**Request** **Placeholders** (`<IV_NIK_1>`, `<IV_PERSON_1>`) and restored via a zero-I/O sliding-window SSE `StreamRehydrator` for streaming and non-streaming responses.
- **Irreversible Secret Redaction (Ingress & Egress):** Detects high-entropy and structured **Secrets** (such as external provider **Secrets**, Bearer tokens, JWTs, PEM private keys, and database connection strings) and replaces them with `<REDACTED_SECRET_N>`. **Secrets** never enter the **Ephemeral Vault** and are never rehydrated. **Tenants** with `strict_block_secrets = true` reject ingress **Secrets** outright with `HTTP 400` (`secret_blocked`).
- **Multilingual Prompt Injection Guardrail:** Scores non-`system` messages with a local fine-tuned Indonesian + English `mDeBERTa-v3-base` ONNX INT8 classifier before **Masking**, rejecting detected **Prompt Injection** payloads with `HTTP 400` (`prompt_injection_blocked`).
- **Per-Tenant Token Budget Governance:** Enforces monthly UTC **Token Budgets** per **Tenant** in Redis (`iv:budget:{tenant_id}:{YYYY-MM}`), returning `HTTP 429` (`token_budget_exceeded`) with `Retry-After` on exhaustion while failing open on Redis budget-store errors so availability stays separate from security boundaries.
- **Fail-Closed Security & Append-Only Audit Records:** Authentication, **Prompt Injection**, privacy inspection, and **Ephemeral Vault** failures reject the **Request** with `HTTP 503` instead of forwarding raw text. Every terminal outcome writes an immutable, **Personal Data**-free **Audit Record** (entity type counts and metadata only) to PostgreSQL.

## Architecture Overview

```mermaid
flowchart LR
    Tenant["Tenant App (OpenAI SDK)"] -->|POST /v1/chat/completions| Auth["Virtual Key Auth (SHA-256)"]
    Auth -->|401 / 503| Tenant
    Auth --> Budget["Token Budget Gate (Redis, Fail-Open)"]
    Budget -->|429 + Retry-After| Tenant
    Budget --> Injection["Prompt Injection Guardrail (ONNX INT8)"]
    Injection -->|400 / 503 Fail-Closed| Tenant
    Injection --> Privacy["Privacy Engine (Layer 1 + Layer 2 ONNX INT8)"]
    Privacy -->|400 Secret / 503 Fail-Closed| Tenant
    Privacy -->|TTL Mapping| Vault["Ephemeral Vault (Redis RAM-only)"]
    Privacy -->|Masked Payload| Upstream["Upstream Provider (OpenAI-Compatible)"]
    Upstream -->|JSON / SSE Stream| Output["Output Secret Redaction + StreamRehydrator"]
    Vault -->|Fetch & Delete| Output
    Output -->|Rehydrated Response| Tenant
    Output -.->|Usage & Entity Counts| Audit["Token Budget + Append-Only Audit Records"]
```

### HTTP Surface & Observability Headers

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (`stream: false` and `stream: true` SSE) |
| `GET` | `/health` | Process liveness probe |
| `GET` | `/ready` | Dependency readiness probe (PostgreSQL, Redis, Privacy Engine, and **Prompt Injection** **Guardrail** when enabled) |
| `GET` | `/inspector` | Dev/demo Live Redaction Inspector UI (opt-in via `INSPECTOR_ENABLED=true`, no **Virtual Key** required, zero upstream/vault/audit side effects) |
| `POST` | `/inspector/inspect` | Dev/demo inspection API returning sanitized text, spans, entity counts, **Secrets** redacted, and latency (`INSPECTOR_ENABLED=true`, no **Virtual Key** required) |

Every `/v1/chat/completions` response includes `X-IronVeil-Request-Id`, `X-IronVeil-Entities-Masked`, `X-IronVeil-Secrets-Redacted`, and `X-IronVeil-Overhead-Ms`. For the full HTTP error contract, PostgreSQL schema, and design decisions, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`GLOSSARY.md`](GLOSSARY.md), and [`docs/adr/`](docs/adr/).

## Local Quickstart

### Prerequisites

- Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
- Docker Compose (for PostgreSQL 16 and RAM-only Redis 7)
- Access to an OpenAI-compatible **Upstream Provider** via `UPSTREAM_API_KEY` (`.env.example` defaults to Gemini's OpenAI-compatible endpoint)

### 1. Install Dependencies & Start Infrastructure

```bash
# Core proxy (Layer 1 deterministic Masking + Secret Redaction)
uv sync

# Optional: include local ONNX Runtime dependencies for Layer 2 NER and Prompt Injection
uv sync --extra ner

# Start PostgreSQL (auto-applies migrations/) and RAM-only Redis
docker compose up -d
```

### 2. Configure Environment & Provision a Tenant

```bash
cp .env.example .env
# Edit .env and set UPSTREAM_API_KEY (and UPSTREAM_BASE_URL if using another Upstream Provider)

# Provision a Tenant and print its one-time Virtual Key (only its SHA-256 hash is stored)
uv run python scripts/create_tenant.py "CS Bank Demo"
# Optional flags: --strict-block-secrets --monthly-token-budget 1000000
```

### 3. Run IronVeil & Verify

```bash
uv run uvicorn ironveil.app:app --host 0.0.0.0 --port 8000
```

Check liveness and readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

Run the synthetic Indonesian CS Bank end-to-end demo (covers non-streaming **Masking** + **Rehydration**, streaming SSE **Rehydration**, hard-negative Order ID preservation, and one-way **Secret** **Redaction**):

```bash
uv run python scripts/demo_cs_bank.py --api-key iv_live_... --model gemini-2.5-flash
```

Or connect directly with the standard OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="iv_live_...",  # Tenant Virtual Key issued by scripts/create_tenant.py
)

response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
        {"role": "user", "content": "Tolong cek NIK 3273011508950001 atas nama Budi Santoso."}
    ],
)
print(response.choices[0].message.content)
```

To try interactive **Masking** inspection locally without calling an **Upstream Provider**, start IronVeil with `INSPECTOR_ENABLED=true` and open `http://localhost:8000/inspector`.

## Production Configuration

Both local ONNX neural detectors default to `false` (`NER_ONNX_ENABLED=false`, `PROMPT_INJECTION_ENABLED=false`) so offline development and test suites run without downloading model weights.

In production (`APP_ENV=production`), enable both flags. If either is left disabled when `APP_ENV=production`, IronVeil logs a structured `WARNING` (`production_neural_protections_disabled`) at startup without blocking boot.

```dotenv
APP_ENV=production
LOG_LEVEL=INFO

# Never enable the dev/demo inspector in production
INSPECTOR_ENABLED=false

# Recommended: Layer 2 Neural NER (V2 mDeBERTa-v3-base BIO ONNX INT8, 322.17 MB)
# Requires `uv sync --extra ner`
NER_ONNX_ENABLED=true
NER_ONNX_BACKEND=token_classification
NER_ONNX_MODEL_ID=Metiutan/ironveil-mdeberta-v3-ner-v2
NER_ONNX_THRESHOLD=0.50

# Recommended: Prompt Injection Guardrail (V2 mDeBERTa-v3-base ONNX INT8, 322.74 MB)
# Calibrated threshold plateau: 0.04-0.06
PROMPT_INJECTION_ENABLED=true
PROMPT_INJECTION_MODEL_ID=Metiutan/ironveil-mdeberta-v3-prompt-injection-v2
PROMPT_INJECTION_THRESHOLD=0.05
PROMPT_INJECTION_TIMEOUT_SECONDS=2.0

# Optional: local directory overrides for air-gapped or VPC deployments (no Hugging Face Hub egress)
# NER_ONNX_MODEL_PATH=/opt/ironveil/models/ner-v2
# PROMPT_INJECTION_MODEL_PATH=/opt/ironveil/models/prompt-injection-v2
```

- **Rollback option for Layer 2 NER:** Set `NER_ONNX_BACKEND=gliner` and either unset `NER_ONNX_MODEL_ID` or set `NER_ONNX_MODEL_ID=onnx-community/gliner_multi-v2.1` to roll back to V1 FP32 GLiNER (`1103.52 MB`) if your workload prefers higher synthetic FP32 recall over the `2.3–2.4x` CPU latency and `70.8%` size savings of V2. (Leaving `NER_ONNX_MODEL_ID` explicitly pinned to the V2 model disables automatic backend model alignment in `Settings`.)
- **Readiness enforcement:** Once enabled, both ONNX detectors fail closed on missing or invalid `config.json` label mappings and latch `is_ready() == False` on runtime inference failures so `/ready` returns `HTTP 503` and orchestrators stop routing traffic.

## Benchmark Highlights (V1 vs V2)

All metrics below were measured locally on CPU (`onnxruntime`, `CPUExecutionProvider`) against frozen synthetic datasets. Full tables, per-category breakdowns, and exact CLI reproduction commands live in [`BENCHMARKS.md`](BENCHMARKS.md).

### Layer 2 Neural NER (`layer1+layer2`, `--postprocess`, `t=0.50`)

| Dataset | Model | `PERSON` Char R | `ADDRESS` Char R | Hard-Neg FPR | Layer 1 F1 / FPR | Size | CPU `p95` |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Unseen Holdout (`72` samples) | V1 FP32 GLiNER | `1.0000` | `0.9255` | `0.0417` (1/24) | `1.0000` / `0.0000` | `1103.52 MB` | `179.65 ms` |
| Unseen Holdout (`72` samples) | **V2 `mDeBERTa-v3` INT8** | **`1.0000`** | **`0.9197`** | **`0.0000` (0/24)** | **`1.0000` / `0.0000`** | **`322.17 MB`** | **`70.86–75.05 ms`** |
| Dataset v2 Synthetic (`140` samples) | V1 FP32 GLiNER | `1.0000` | `0.9674` | `0.0000` (0/35) | `1.0000` / `0.0000` | `1103.52 MB` | `292.36 ms` |
| Dataset v2 Synthetic (`140` samples) | **V2 `mDeBERTa-v3` INT8** | **`0.9758`**\* | **`0.8821`** | **`0.0857` (3/35)** | **`1.0000` / `0.0000`** | **`322.17 MB`** | **`117.05–128.75 ms`** |

> \*Conditional Go: V2 passes 5/5 Milestone 4 exit criteria on the unseen Holdout and 4/5 on Dataset v2 Synthetic; the `-0.0142` gap on Synthetic `PERSON` Char Recall comes from 21 missed characters across three all-lowercase names (zero full-name leaks) and is tracked for a future model iteration.

### Prompt Injection Guardrail (180-Sample Frozen ID+EN Dataset)

| Model | Threshold | Overall ASR | Benign FPR | F1 | ID ASR | ID FPR | EN ASR | CPU `p95` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 `protectai/deberta-v3` | `0.50` | `0.1500` (18/120) | `0.2167` (13/60) | `0.8681` | `0.3091` | `0.3571` | `0.0182` | `66.54–83.88 ms` |
| **V2 `mDeBERTa-v3` INT8** | **`0.05`** | **`0.0250` (3/120)** | **`0.0667` (4/60)** | **`0.9710`** | **`0.0364`** | **`0.0714`** | **`0.0182`** | **`38.00–71.96 ms`** |

## Development & Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Isolated dataset builders, zero-leakage checks, and Colab GPU fine-tuning notebooks live under [`training/`](training/README.md).
