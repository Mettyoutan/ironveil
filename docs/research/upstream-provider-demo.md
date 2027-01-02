# Cheap OpenAI-Compatible Upstream Providers for Live E2E X-Ray Demo

**Issue:** [#46](https://github.com/Mettyoutan/ironveil/issues/46) (Wayfinder Map [#44](https://github.com/Mettyoutan/ironveil/issues/44): *Public Showcase Website & Deep Interactive Studio*)
**Researched:** 2027-01-02
**Workload assumption:** ~$0–$5/month budget, ≤10 concurrent public demo users, short Indonesian and English CS/developer **Requests** (~400 input tokens + ~250 output tokens = 650 total tokens per **Request**; 0.4M input + 0.25M output per 1,000 **Requests**).

---

## 1. IronVeil Upstream Provider Contract (Codebase Check)

Any **Upstream Provider** selected for the public Live E2E X-Ray demo must satisfy the gateway contract implemented in IronVeil today:

- **Endpoint & Auth (`src/ironveil/upstream/client.py`, ADR-0003):** `OpenAICompatibleUpstream` sends `POST {base_url.rstrip('/')}/chat/completions` with `Authorization: Bearer <UPSTREAM_API_KEY>`.
- **Streaming SSE contract (`src/ironveil/upstream/client.py`, `src/ironveil/streaming/sse.py`):** Streaming **Requests** require `content-type: text/event-stream`; non-SSE responses raise `UpstreamError`. The pipeline expects JSON SSE `data:` chunks with `choices[].delta.content` and terminates cleanly on `data: [DONE]`.
- **Automatic `stream_options.include_usage` injection (`src/ironveil/proxy/proxy.py`):** When a streaming **Request** does not specify `stream_options`, IronVeil injects `stream_options: {"include_usage": true}`.
- **Usage extraction (`src/ironveil/ratelimit/budget.py`):** `extract_token_usage()` reads only top-level `payload["usage"]` with non-negative integer `prompt_tokens` and `completion_tokens`. It safely ignores `usage: null` on intermediate SSE chunks, but does **not** read vendor-specific envelopes (such as Groq's `x_groq` metadata). If usage is missing, IronVeil's **Token Budget** and **Audit Record** fall back gracefully (ADR-0008).
- **Placeholder & Secret preservation (`src/ironveil/streaming/rehydrator.py`, `src/ironveil/guardrails/output_secrets.py`):** IronVeil emits deterministic **Placeholders** (e.g., `<IV_ENTITY_N>`) during **Masking** and `<REDACTED_SECRET_N>` markers during **Redaction**, and performs case-insensitive sliding-window **Rehydration** over streamed deltas. Upstream models must echo those markers verbatim (without translating, paraphrasing, dropping angle brackets, or reformatting indices).

---

## 2. Primary-Source Pricing & Spend-Cap Comparison

All unit prices below are USD per 1M tokens. Cost per 1,000 **Requests** assumes **400 input + 250 output tokens** (unless noted otherwise for thinking tokens or cache hits).

> **Deprecation Alert (Verified 2027-01-02):** Several older ultra-cheap models commonly cited in blog posts are already retired or deprecated and should **not** be selected for a new demo deployment:
> - `gemini-2.0-flash-lite` — shut down June 1, 2026 ([Google AI docs](https://ai.google.dev/gemini-api/docs/deprecations)).
> - `gemini-2.5-flash` — deprecated ([Google AI docs](https://ai.google.dev/gemini-api/docs/deprecations)).
> - `gemini-2.5-flash-lite` — end-of-life / retirement notices active through late 2026 ([Google Cloud Vertex/Gemini lifecycle](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/model-versions)).
> - `gpt-4.1-nano` — marked deprecated/shut down in official registries ([OpenAI models docs](https://platform.openai.com/docs/models)).

| Upstream Provider | Model | Base URL | Input / Output ($ / 1M) | Cost / 1,000 Requests | Reqs per $5 | Free Tier? | Hard Spend Cap? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Google Gemini** | Free tier Flash-Lite | `https://generativelanguage.googleapis.com/v1beta/openai` | $0 / $0 | **$0.0000** | ∞ (rate-limited) | Yes (dynamic caps) | N/A ($0 unpaid) |
| **Google Gemini** | `gemini-3.1-flash-lite` (Paid) | `https://generativelanguage.googleapis.com/v1beta/openai` | $0.25 / $1.50 *(incl. thinking)* | **$0.4750** *(no thinking)*<br>$1.2250 *(+500 thinking)* | ~10,526<br>~4,081 | — | **Yes** — Prepay Billing + Project Spend Caps |
| **Google Gemini** | `gemini-3.5-flash-lite` (Paid) | `https://generativelanguage.googleapis.com/v1beta/openai` | $0.30 / $2.50 *(incl. thinking)* | **$0.7450** *(no thinking)* | ~6,711 | — | **Yes** — Prepay Billing + Project Spend Caps |
| **Groq** | Free tier (`gpt-oss-20b` / `120b` / `qwen3.8-27b`) | `https://api.groq.com/openai/v1` | $0 / $0 | **$0.0000** | ∞ (rate-limited) | Yes (100 RPD, ~8K TPM) | N/A ($0 free) |
| **Groq** | `openai/gpt-oss-20b` (Dev) | `https://api.groq.com/openai/v1` | ~$0.17 / ~$0.36 | **$0.1580** | ~31,645 | — | Console monthly Spend Limits *(postpaid)* |
| **Groq** | `openai/gpt-oss-120b` (Dev) | `https://api.groq.com/openai/v1` | ~$0.33 / ~$0.71 | **$0.3095** | ~16,155 | — | Console monthly Spend Limits *(postpaid)* |
| **Groq** | `qwen/qwen3.8-27b` (Dev) | `https://api.groq.com/openai/v1` | ~$0.80 / ~$4.00 | **$1.3200** | ~3,787 | — | Console monthly Spend Limits *(postpaid)* |
| **OpenRouter** | `openrouter/free` / `:free` | `https://openrouter.ai/api/v1` | $0 / $0 | **$0.0000** | ∞ (rate-limited) | Yes (50 RPD; 1,000 RPD w/ $10 credit) | N/A ($0 free) |
| **OpenRouter** | `deepseek/deepseek-v4-flash` *(+5.5% fee)* | `https://openrouter.ai/api/v1` | ~$0.15 / ~$0.60 *(pass-through)* | **$0.2216** *(incl. 5.5% fee)* | ~22,568 | — | **Yes (strongest)** — Prepaid (HTTP `402`) + per-key limit |
| **OpenRouter** | `google/gemini-3.1-flash-lite` *(+5.5% fee)* | `https://openrouter.ai/api/v1` | $0.25 / $1.50 *(pass-through)* | **$0.5011** *(incl. 5.5% fee)* | ~9,977 | — | **Yes (strongest)** — Prepaid (HTTP `402`) + per-key limit |
| **DeepSeek** | `deepseek-flash` (off-peak, cache miss) | `https://api.deepseek.com` | $0.15 / $0.60 *(hit: $0.003)* | **$0.2100** *(50% hit: $0.1806)* | ~23,809<br>~27,685 | No | **Yes** — Strictly prepaid (HTTP `402` at $0) |
| **DeepSeek** | `deepseek-flash` (peak, cache miss) | `https://api.deepseek.com` | $0.30 / $1.20 *(hit: $0.006)* | **$0.4200** | ~11,904 | No | **Yes** — Strictly prepaid (HTTP `402` at $0) |
| **OpenAI** | `gpt-5-nano` (global PAYG) | `https://api.openai.com/v1` | $0.05 / $0.40 | **$0.1200** | ~41,666 | No | Partial — Org/project hard limit (`429`), ~10–20% lag overshoot |
| **OpenAI** | `gpt-4o-mini` | `https://api.openai.com/v1` | $0.15 / $0.60 | **$0.2100** | ~23,809 | No | Partial — Org/project hard limit (`429`), ~10–20% lag overshoot |
| **Cerebras** | `openai/gpt-oss-120b` | `https://api.cerebras.ai/v1` | $0.35 / $0.75 | **$0.3275** | ~15,267 | Trial only ($5 expires 30d) | **Yes** — Prepaid credits (disable auto-recharge) |
| **Cerebras** | `Inkling 2 Small` | `https://api.cerebras.ai/v1` | $0.19 / $1.50 | **$0.4510** | ~11,086 | Trial only ($5 expires 30d) | **Yes** — Prepaid credits (disable auto-recharge) |
| **Mistral** | `Ministral 3 (3B)` | `https://api.mistral.ai/v1` | $0.10 / $0.10 | **$0.0650** | ~76,923 | No API free tier | **Yes (strongest)** — Prepaid (`402`) + per-key hard cap |
| **Mistral** | `Ministral 3 (8B)` | `https://api.mistral.ai/v1` | $0.15 / $0.15 | **$0.0975** | ~51,282 | No API free tier | **Yes (strongest)** — Prepaid (`402`) + per-key hard cap |
| **Mistral** | `Mistral Small 4` | `https://api.mistral.ai/v1` | $0.15 / $0.60 | **$0.2100** | ~23,809 | No API free tier | **Yes (strongest)** — Prepaid (`402`) + per-key hard cap |

> **Cost-note on DeepSeek Peak Hours:** Peak hours are Mon–Fri **01:00–04:00 UTC** and **06:00–10:00 UTC** (excluding Chinese public holidays) — in WIB (UTC+7), that is **08:00–11:00 WIB** and **13:00–17:00 WIB** on weekdays. All other hours (including evenings and full weekends) are off-peak (50% discount) ([DeepSeek pricing docs](https://api-docs.deepseek.com/quick_start/pricing)).
> **Cost-note on OpenRouter Fees:** Standard-plan credit purchases carry a **5.5% platform fee** on top of zero-markup provider pass-through rates ([OpenRouter pricing](https://openrouter.ai/pricing)).

---

## 3. Rate Limits, OpenAI SSE Compatibility & Privacy Matrix

| Upstream Provider | Rate Limits (Free vs Paid) | ≤10 Concurrent Users? | `stream_options.include_usage` | Privacy / Training / Retention (Free vs Paid) | Known API Quirks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Google Gemini** | **Free:** Dynamic per project in [AI Studio dashboard](https://aistudio.google.com/rate-limit) (community baseline ~5–15 RPM, ~250K TPM, ~50–500 RPD).<br>**Paid Tier 1:** Significantly higher (unlocked via Prepay / billing). | Free: **Tight** (burst of 10 users can hit 5–15 RPM).<br>Paid: **Yes.** | **Supported** — explicitly required for streaming `usage` metadata ([Gemini OpenAI docs](https://ai.google.dev/gemini-api/docs/openai)). | **Free:** Prompts **may be used for product improvement/training and human review** (except EEA/UK/CH).<br>**Paid:** **Not used for training**; transient abuse monitoring only ([Gemini Terms](https://ai.google.dev/gemini-api/terms)). | Thinking tokens bill as output tokens; disable/cap thinking budget on Flash-Lite if latency/cost spikes. |
| **Groq** | **Free:** 10–30 RPM, **100 RPD**, ~8K TPM, ~200K TPD (org-wide).<br>**Dev:** e.g., 1,000 RPM / 250K TPM on `gpt-oss-20b`/`120b`. | Free: **No** (100 RPD & 8K TPM ≈ 12 req/min).<br>Dev: **Yes** (~500–1,000 tok/s!). | **Supported** — returns `usage` in final chunk (plus `x_groq` metadata) ([Groq OpenAI docs](https://console.groq.com/docs/openai)). | **No training** on API data. Default: no persistent retention (up to 30d transient for abuse/troubleshooting); **ZDR toggle** available in Data Controls ([Groq Privacy docs](https://console.groq.com/docs/your-data)). | HTTP `400` on `logprobs`, `logit_bias`, `top_logprobs`, `messages[].name`; `n` must be `1`; `temperature: 0` coerced to `1e-8`. Meta Llama 3.1/3.3 moved to Enterprise. |
| **OpenRouter** | **Free (`:free`):** **20 RPM**, **50 RPD** unfunded / **1,000 RPD** after one-time $10 credit purchase.<br>**Paid:** Upstream provider limits. | Free ($10 credit): **Marginal–Yes** (20 RPM).<br>Paid: **Yes.** | **Automatic** — `stream_options.include_usage` is deprecated/no-op; usage auto-emitted on terminal SSE chunk ([OpenRouter docs](https://openrouter.ai/docs/api-reference/overview)). | OpenRouter does **not** train on data by default. Account settings & per-request `provider.zdr: true` filter out training/non-ZDR endpoints; **free endpoints vary** and must be filtered ([OpenRouter Privacy](https://openrouter.ai/docs/guides/privacy)). | Failed requests count toward `:free` RPD. `openrouter/free` rotates models unpredictably (avoid for reproducible Indonesian/Placeholder tests). |
| **DeepSeek** | **Concurrency-based** (no RPM/TPM table): **2,500 concurrent** on `deepseek-flash`, 500 on `deepseek-v4-pro` ([DeepSeek docs](https://api-docs.deepseek.com/quick_start/rate_limit)). | **Yes (easily).** | **Supported** — returns `usage: null` on intermediate chunks and final counts before `[DONE]` ([DeepSeek API docs](https://api-docs.deepseek.com/api/create-chat-completion)). | Processed/stored in **PRC (China)**; standard terms allow improvement/training unless covered by enterprise/opt-out terms. Context cache purged automatically ([DeepSeek docs](https://api-docs.deepseek.com)). | IronVeil's `extract_token_usage()` handles `usage: null` cleanly. Check UU PDP cross-border perception even with **Personal Data** masked. |
| **OpenAI** | Usage tiers based on cumulative payments; Tier 1+ handles demo load easily ([OpenAI Rate Limits](https://platform.openai.com/docs/guides/rate-limits)). | **Yes.** | **Supported** (canonical spec). | **No training by default**; 30-day abuse-monitoring logs. ZDR approval-only ([OpenAI Enterprise Privacy](https://openai.com/enterprise-privacy)). | Hard caps return `429`, but async billing lag can overshoot by ~10–20%. |
| **Cerebras** | Dual-bucket uncached/total TPM. Trial: ~5–15 RPM / ~30K uncached TPM. Paid: 750+ RPM ([Cerebras Rate Limits](https://inference-docs.cerebras.ai/support/rate-limits)). | Trial: **Tight.**<br>Paid: **Yes** (~3,000 tok/s!). | OpenAI-compatible streaming; verify final `usage` chunk in live smoke test. | **ZDR compliant by default** including ephemeral org-isolated prompt caching ([Cerebras docs](https://inference-docs.cerebras.ai)). | Unspecified `max_tokens` reserves up to ~16K output tokens against quota — always pass explicit `max_tokens` in demo requests! |
| **Mistral** | Spend-based groups; Group 1 (<$100/30d) for new orgs ([Mistral Rate Limits](https://docs.mistral.ai/api/endpoint/chat)). | **Yes** (Group 1 handles low demo concurrency). | **Supported & required** — must pass `stream_options: {"include_usage": true}` ([Mistral Chat docs](https://docs.mistral.ai/api/endpoint/chat)). | 30-day abuse-monitoring retention; verify training opt-out in Admin Panel; ZDR by approval; EU/US regional endpoints ([Mistral Billing/Data](https://docs.mistral.ai)). | Spending limits are **pre-tax** while credits deduct **tax-inclusive**; credit balance may hit `402` slightly before limit alert fires. |

---

## 4. Indonesian Language Quality & Placeholder Preservation

For IronVeil's Live E2E X-Ray demo, raw benchmark scores matter less than three specific behaviors:
1. Natural, grammatical **Bahasa Indonesia** (formal CS replies + casual developer/ticket replies).
2. Verbatim preservation of **`<IV_ENTITY_N>` Placeholders** (e.g., `<IV_PERSON_1>`, `<IV_NIK_1>`) without translating, shortening, adding spaces, or hallucinating realistic values.
3. Respecting **`<REDACTED_SECRET_N>`** markers without trying to "guess" or reconstruct stripped **Secrets**.

Qualitative ranking from multilingual benchmarks and tokenization coverage (to be **verified empirically** in a live smoke test before launch — see §6):

- **Strongest Tier (Recommended for demo):**
  - **Gemini 3.1 Flash-Lite / 3.5 Flash-Lite:** Consistently top-tier for Bahasa Indonesia and regional nuance (e.g., *LoraxBench* evaluates 20 Indonesian languages and uses Gemini models as judges) ([arXiv:2508.12459](https://arxiv.org/abs/2508.12459); [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models)). Strong instruction-following for verbatim `<IV_ENTITY_N>` echoing.
  - **DeepSeek-V4.1-Flash (`deepseek-flash`):** Strong multilingual instruction adherence and developer-domain Indonesian replies at very low cost.
  - **OpenAI `gpt-5-nano` / `gpt-4o-mini`:** Reliable verbatim XML-like tag preservation and fluent formal Indonesian.
- **Good / Fast Tier (Watch edge cases):**
  - **Groq / Cerebras `openai/gpt-oss-120b` & `gpt-oss-20b`:** Ultra-fast time-to-first-token (makes SSE streaming **Rehydration** feel instantaneous in a live showcase!). Test Indonesian slang/register and `<IV_ENTITY_N>` preservation carefully on the 20B model.
  - **Mistral `Small 4` / `Ministral 3 8B`:** Decent multilingual coverage, ultra-cheap, but Indonesian sub-word tokenization and colloquial register are generally weaker than Gemini/Qwen/DeepSeek; `Ministral 3 3B` is higher risk for dropping or mangling angle-bracket **Placeholders**.
- **Not Recommended for Consistent Demo UX:**
  - **`openrouter/free` auto-router:** Model rotation means you cannot guarantee stable Indonesian quality or **Placeholder** fidelity from one visitor's **Request** to the next.

---

## 5. Why This Matters for IronVeil's Privacy Narrative

Notice the real-world contrast between free and paid **Upstream Provider** tiers:
- On **Gemini's free tier** (outside EEA/UK/CH), **free OpenRouter endpoints** without opt-out filters, and **standard DeepSeek terms**, prompts may be **logged, human-reviewed, or used for model training**.
- Even on **paid tiers** with no-training defaults (OpenAI, Mistral, Groq default), prompts are still retained transiently (up to **30 days**) for abuse monitoring unless Zero Data Retention (ZDR) is active.

This directly reinforces *why* IronVeil performs **Masking** on **Personal Data** (UU PDP No. 27/2022) and irreversible **Redaction** on **Secrets** *before* egress — so visitors can see live that even if the **Upstream Provider** trains on or logs the payload, only `<IV_ENTITY_N>` **Placeholders** and `<REDACTED_SECRET_N>` markers ever leave the gateway.

---

## 6. Top Recommended Setups ($0–$5/Month Budget)

### Recommendation 1 (Primary — Best Cost/Safety/Quality Balance): **OpenRouter Prepaid Credit + Pinned Low-Cost Model**
- **Config:** `UPSTREAM_BASE_URL=https://openrouter.ai/api/v1`, dedicated demo API key with **$5 hard key limit** (no auto-top-up), account privacy set to **disable training-enabled providers** (and optionally `provider.zdr: true` on compatible models).
- **Model options (swap by env var, zero code changes):**
  - Ultra-cheap workhorse: `deepseek/deepseek-v4-flash` (~**$0.22/1k Requests** incl. 5.5% fee → **~22,500 Requests per $5**).
  - Highest Indonesian quality / lowest risk: `google/gemini-3.1-flash-lite` (~**$0.50/1k Requests** incl. 5.5% fee → **~9,900 Requests per $5**).
- **Why it wins:** True **hard spend cap** at both account credit level (HTTP `402`) and per-key level, single API key lets you switch between Gemini/DeepSeek/Groq/Mistral during live tuning, and **no risk of surprise postpaid invoices** on a public URL.
- **Tradeoff:** +5.5% fee on credit top-ups; verify terminal SSE chunk `usage` format matches IronVeil's `extract_token_usage()` (and disable/cap thinking tokens if routing to Flash-Lite).

### Recommendation 2 (Direct Primary or Indonesian-Quality Alternative): **Google Gemini API (Paid Prepay + Project Spend Cap)**
- **Config:** `UPSTREAM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai` (already IronVeil's `.env.example` default!), model `gemini-3.1-flash-lite`, **Prepay Billing ($5)** + **Project Spend Cap** configured in Google AI Studio / Cloud Billing.
- **Cost:** **~$0.48/1k Requests** without thinking tokens (**~10,500 Requests per $5**).
- **Why it wins:** Matches IronVeil's existing default config, avoids OpenRouter's 5.5% fee and extra proxy hop, top-tier Bahasa Indonesia quality, and **Paid tier guarantees no training / no human review**.
- **Caveat:** Do **not** use the Gemini **Free tier** for a public demo with up to 10 concurrent users (tight dynamic ~5–15 RPM limits + training/human-review policy). Also watch thinking tokens: if left uncapped, output billing can jump 2–3× ($1.23/1k Requests).

### Recommendation 3 (Fastest Streaming UX / Ultra-Low Cost Backup): **Groq Developer Tier (`openai/gpt-oss-20b` / `120b`) or Mistral Prepaid (`Mistral Small 4`)**
- **Groq Dev:** `UPSTREAM_BASE_URL=https://api.groq.com/openai/v1`, `openai/gpt-oss-20b` (**~$0.16/1k Requests**, ~31,600 reqs/$5, ~1,000 tok/s) or `openai/gpt-oss-120b` (**~$0.31/1k Requests**, ~16,100 reqs/$5, ~500 tok/s). Best visual streaming **Rehydration** feel + optional ZDR toggle. *Caveat:* console spend limits are postpaid (not strictly prepaid HTTP `402`), and avoid Groq's Free tier (100 RPD cap breaks quickly on a public demo).
- **Mistral Prepaid:** `UPSTREAM_BASE_URL=https://api.mistral.ai/v1`, `mistral-small-latest` / Mistral Small 4 (**~$0.21/1k Requests**, ~23,800 reqs/$5). Strongest direct hard-cap controls (prepaid HTTP `402` + per-key cap). *Caveat:* test Indonesian fluency and **Placeholder** preservation before committing.

> **Recommended Fallback Pattern (No Code Change Needed Today):** Use **Recommendation 1 (OpenRouter prepaid $5 cap)** with `google/gemini-3.1-flash-lite` or `deepseek/deepseek-v4-flash` as primary, keeping **Recommendation 2 (Gemini Direct Prepay)** or **Recommendation 3 (Groq Dev)** as a standby env-var swap if OpenRouter experiences upstream routing degradation. Pair whichever **Upstream Provider** you pick with IronVeil's per-**Tenant** **Token Budget** and public-demo IP/session rate limiting (defense in depth).

---

## 7. Pre-Launch Smoke Test Checklist (Before Going Public)

Before turning on the Live E2E X-Ray demo, run one live smoke test against the chosen **Upstream Provider** + model (this research did not execute paid API calls):

1. Send a streaming **Request** containing 3–4 Indonesian **Personal Data** entities (masked to `<IV_PERSON_1>`, `<IV_NIK_1>`, `<IV_PHONE_1>`) and 1 redacted **Secret** (`<REDACTED_SECRET_1>`) with `stream: true`, `max_tokens: 300`, and no `stream_options` (letting IronVeil inject `include_usage: true`).
2. Confirm HTTP `200`, `content-type: text/event-stream`, clean `data: [DONE]`, and zero HTTP `400` rejections from injected `stream_options`.
3. Confirm IronVeil's **Audit Record** logs non-zero `prompt_tokens` and `completion_tokens` (proving `extract_token_usage()` matched top-level `chunk["usage"]`).
4. Confirm the model outputs all `<IV_ENTITY_N>` **Placeholders** and `<REDACTED_SECRET_N>` markers verbatim in natural Bahasa Indonesia so streaming **Rehydration** succeeds with zero mangled tags.
5. Verify actual cost per call against the provider's billing dashboard (checking specifically for hidden thinking-token charges on Gemini Flash-Lite).

---

## 8. Primary Sources

- **Google Gemini API:**
  - Pricing: <https://ai.google.dev/gemini-api/docs/pricing>
  - OpenAI compatibility (`stream_options.include_usage`): <https://ai.google.dev/gemini-api/docs/openai>
  - Terms (Free vs Paid data usage): <https://ai.google.dev/gemini-api/terms>
  - Rate limits dashboard: <https://aistudio.google.com/rate-limit>
  - Deprecations: <https://ai.google.dev/gemini-api/docs/deprecations>
  - Prepay Billing & Project Spend Caps announcements: <https://blog.google/technology/developers/> (Google AI Studio billing/spend-cap docs via `ai.google.dev` & Google Cloud Billing)
- **Groq:**
  - Rate limits: <https://console.groq.com/docs/rate-limits>
  - Models & pricing: <https://console.groq.com/docs/models>
  - OpenAI compatibility & unsupported params: <https://console.groq.com/docs/openai>
  - Data controls / retention / ZDR: <https://console.groq.com/docs/your-data>
  - Spend limits: <https://console.groq.com/docs/spend-limits>
- **OpenRouter:**
  - Pricing & platform fees: <https://openrouter.ai/pricing>
  - Free models router (`openrouter/free`): <https://openrouter.ai/docs/guides/routing/routers/free-models>
  - Rate limits & per-key credit limits (`GET /api/v1/key`): <https://openrouter.ai/docs/api-reference/limits>
  - Usage accounting & streaming SSE: <https://openrouter.ai/docs/api-reference/overview>
  - Privacy, data retention & ZDR routing: <https://openrouter.ai/docs/guides/privacy>
- **DeepSeek:**
  - Models, peak/off-peak pricing & cache rates: <https://api-docs.deepseek.com/quick_start/pricing>
  - Concurrency limits & `user_id` isolation: <https://api-docs.deepseek.com/quick_start/rate_limit>
  - Chat Completions (`stream_options.include_usage`): <https://api-docs.deepseek.com/api/create-chat-completion>
  - Error codes (HTTP `402 Insufficient Balance`): <https://api-docs.deepseek.com/quick_start/error_codes>
- **Reference Benchmarks:**
  - OpenAI pricing, rate limits & privacy: <https://platform.openai.com/docs/pricing>, <https://platform.openai.com/docs/guides/rate-limits>, <https://openai.com/enterprise-privacy>
  - Cerebras pricing, rate limits & ZDR: <https://inference-docs.cerebras.ai/support/rate-limits>, <https://www.cerebras.ai/pricing>
  - Mistral pricing, rate limits, streaming & billing hard caps: <https://mistral.ai/pricing>, <https://docs.mistral.ai/api/endpoint/chat>
- **IronVeil Codebase References:**
  - `src/ironveil/upstream/client.py`, `src/ironveil/proxy/proxy.py`, `src/ironveil/streaming/sse.py`, `src/ironveil/streaming/rehydrator.py`, `src/ironveil/ratelimit/budget.py`, `docs/adr/0003-generic-openai-upstream-proxy.md`, `docs/adr/0007-pass-through-model-selection-and-token-only-budgets.md`, `docs/adr/0008-fail-open-token-budget-accounting.md`, `GLOSSARY.md`
