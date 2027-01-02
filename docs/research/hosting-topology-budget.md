# Ultra-Low-Cost Hosting Topology & Budget Analysis ($0–$5/mo)

> **Research Ticket:** [#45](https://github.com/Mettyoutan/ironveil/issues/45) (Wayfinder AFK research for Map #44 — *Public Showcase Website & Deep Interactive Studio*)
> **Date verified:** January 2027 (reflecting 2026 provider plan & pricing updates)
> **Target workload:** `<= 10` concurrent public showcase users, strict **$0–$5/month** target budget, Python 3.12 + FastAPI + two local CPU ONNX INT8 models + RAM-only Redis 7 + PostgreSQL 16 + static React/Vite/Tailwind frontend (`web/`).

---

## Executive Summary

1. **Conventional free-tier PaaS hosts are mathematically ruled out.** Render Free (`512 MB`), Koyeb Free (`512 MB`), Railway Free (`0.5 GB`), and Fly.io's `$5/mo` credit tier (`256–512 MB` always-on) all OOM on IronVeil's two local ONNX INT8 `mDeBERTa-v3-base` models alone (`644.91 MB` on disk; `~1.2–1.8 GB` RSS in memory). Scaling those PaaS hosts to `2 GB RAM` jumps to **$10.71–$25.00/mo**, exceeding the budget.
2. **Hugging Face Spaces Docker SDK is no longer a $0 option.** While the `cpu-basic` machine itself (`2 vCPU`, `16 GB RAM`, `50 GB` non-persistent disk) carries `$0/hr` compute billing, creating and running compute-backed **Docker Spaces** now requires a paid plan (**Hugging Face PRO at $9/mo** for personal accounts, or Team/Enterprise for orgs). Free personal accounts are restricted to Static Spaces and limited ZeroGPU Gradio Spaces.
3. **Two primary topologies survive the $0–$5/mo bar cleanly:**
   - **$0/mo Champion:** **Cloudflare Pages** (`web/` + free Turnstile & WAF) + **Oracle Cloud Always Free `VM.Standard.A1.Flex`** (`2 OCPU`, `12 GB RAM`, ARM64 — reduced from the older 4 OCPU / 24 GB allowance) running FastAPI + ONNX + RAM-only Redis 7 + PostgreSQL 16 via Docker Compose. Upgrade to PAYG (still `$0` within Always Free limits) to avoid 7-day idle reclamation and reduce `Out of host capacity` errors.
   - **~$4.54–$4.77/mo Pragmatic VPS (zero cloud-capacity lottery):** **Cloudflare Pages** + **OVHcloud VPS-1** (`2 vCores`, `4 GB RAM`, `40 GB NVMe`, unlimited traffic at `500 Mbps`, ex-tax/GST) running the same single-node Docker Compose stack. (Note: **Hetzner Cloud CX23** rose to **€5.99/mo ex-VAT** in 2026 and **CAX11** to **€6.49/mo ex-VAT**, pushing them slightly past a strict `$5/mo` cap.)
4. **Co-host Redis 7 for the Ephemeral Vault whenever possible.** IronVeil disables Redis disk persistence (`--save "" --appendonly no` in [`docker-compose.yml`](../../docker-compose.yml)) so raw **Personal Data** never touches disk. **Upstash Redis** offers **durable persisted storage** — suitable for **Token Budget** counters, but strictly weaker than RAM-only Redis for the **Ephemeral Vault**.

---

## Baseline Workload Footprint

Confirmed from [`BENCHMARKS.md`](../../BENCHMARKS.md), [`pyproject.toml`](../../pyproject.toml), and [`docker-compose.yml`](../../docker-compose.yml):

| Component | Exact Repo Baseline | Estimated Disk / Memory | Key Constraint |
| :--- | :--- | :--- | :--- |
| **Layer 2 Neural NER** | `Metiutan/ironveil-mdeberta-v3-ner-v2` (ONNX INT8, `token_classification`) | **`322.17 MB`** weights; local CPU `p95 = 70.86–128.75 ms` | Loaded in-process via `onnxruntime 1.32.0` (`CPUExecutionProvider`) |
| **Prompt Injection Guardrail** | `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` (opset-14 linear-weight `QUInt8`) | **`322.74 MB`** weights; local CPU `p95 = 38.00–71.96 ms` | Loaded in-process; keeps attention `MatMul` in FP32 |
| **Python 3.12 + FastAPI + Presidio** | `fastapi`, `uvicorn[standard]`, `presidio-analyzer`, `asyncpg`, `redis`, `onnxruntime` | `~200–350 MB` base RSS (before ONNX sessions) | **Must run `--workers 1`** to avoid duplicating `~1.2–1.8 GB` model RSS |
| **Redis 7 (Ephemeral Vault & Token Budget)** | `redis:7-alpine` with `--save "" --appendonly no` | `~20–64 MB` RSS for `<= 10` concurrent users | RAM-only requirement for **Ephemeral Vault**; **Token Budget** counters fail open on restart (ADR-0008) |
| **PostgreSQL 16 (Tenants & Audit Records)** | `postgres:16-alpine` | `~80–200 MB` RSS tuned for low concurrency | Stores **Tenants**, **Virtual Keys** (hashed), and **Personal Data**-free **Audit Records** |
| **Frontend (`web/`)** | React + Vite + Tailwind static site + build-time prerender SEO | Static HTML/CSS/JS bundle (`< 10 MB`) | Needs custom domain, TLS, OpenGraph prerender HTML, CORS/edge protection |

**Total combined backend weights:** `322.17 MB + 322.74 MB = 644.91 MB` on disk (`~1.2–1.8 GB` RSS for FastAPI + both ONNX Runtime sessions alone; `~1.5–2.2 GB` RSS with OS + Docker + Redis + Postgres co-hosted).

---

## 1. Backend Hosts Capable of >= 1.5–2 GB RAM

### A. Free-Tier & Special Compute Candidates

| Host / Plan | Price | vCPU / RAM / Disk | Sleep / Cold Start | Key Constraints & IronVeil Fit | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Oracle Cloud Always Free (`VM.Standard.A1.Flex`, ARM64)** | **$0/mo** | **2 OCPU, 12 GB RAM** (`1,500 OCPU-hr + 9,000 GB-hr/mo`), `200 GB` total Block Volume (min `47 GB`/boot) | Always-on (no request sleep); **idle reclamation risk** | Current official Always Free allocation is **2 OCPU / 12 GB** (reduced from the legacy 4 OCPU / 24 GB). Idle instances (`<20%` CPU, network, *and* memory 95th percentile over 7 days) can be reclaimed. Frequent `Out of host capacity` errors on free accounts. Upgrading to **PAYG** exempts from reclamation, improves capacity priority, and stays **$0** while within Always Free limits. Verify ARM64 wheels for `onnxruntime`/`presidio-analyzer`. | [Oracle Always Free Resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) |
| **Oracle Cloud Always Free (`VM.Standard.E2.1.Micro`, AMD)** | **$0/mo** | 2× VMs, each `1/8 OCPU`, **`1 GB RAM`** | Always-on (idle reclamation applies) | **Not viable for IronVeil backend.** `1 GB` RAM cannot hold both ONNX INT8 models (`~1.2–1.8 GB` RSS) without heavy swap thrashing or OOM. Suitable only for ancillary tooling (e.g., reverse proxy/monitoring). | [Oracle Always Free Resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) |
| **Hugging Face Spaces (Docker SDK, `cpu-basic`)** | **$9/mo** *(requires PRO account; `$0/hr` hardware)* | `2 vCPU`, **`16 GB RAM`**, `50 GB` **non-persistent** disk | Sleeps after **48 h** of no traffic; wakes on next request (cold start); configurable via `set_space_sleep_time()` | **Disqualified from $0–$5/mo budget.** Free personal accounts can only create Static Spaces and limited ZeroGPU Gradio Spaces; running **Docker Spaces** requires **PRO ($9/mo)** (or Team `$20`/user/mo). Also note: Docker SDK defaults to `app_port: 7860`, supports streaming/SSE, and supports custom domains **only** on `public` or `protected` Spaces (PRO+); `private` Spaces block unauthenticated cross-origin embeds/CORS. Non-persistent disk means Postgres cannot safely live inside the container. | [Spaces Overview](https://huggingface.co/docs/hub/spaces-overview) · [Docker SDK](https://huggingface.co/docs/hub/spaces-sdks-docker) · [Spaces Settings](https://huggingface.co/docs/hub/spaces-settings) · [HF Pricing](https://huggingface.co/pricing) |

### B. Low-Cost VPS Options (~$3.50–$6.50/mo)

> Note: Prices below exclude applicable VAT/GST/regional taxes unless noted. FX rates between EUR and USD fluctuate.

| Provider & Plan | Monthly Price | vCPU / RAM / Storage | Bandwidth / Transfer | Fits IronVeil (`<= $5/mo`)? | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OVHcloud VPS-1** | **~$4.54–$4.77/mo** (ex. GST/tax) | `2 vCores`, **`4 GB RAM`**, `40 GB NVMe` | Unlimited (`500 Mbps` public) | **YES — best strict `<= $5/mo` VPS.** `4 GB RAM` comfortably co-hosts FastAPI + 2 ONNX INT8 models + RAM-only Redis 7 + Postgres 16 with generous headroom. | [OVHcloud VPS](https://www.ovhcloud.com/en/vps/) |
| **Netcup VPS 250 (G11s)** | **~€4.00–€5.00/mo** (depends on term/VAT) | `2 shared vCores`, **`2 GB RAM`**, `64 GB SSD/NVMe` | Large/generous traffic | **Tight fit (`2 GB RAM`).** Requires `SessionOptions` memory tuning + swap + possibly offloading Postgres (Neon) or Redis (Upstash). Multi-month contract terms lower price. | [Netcup VPS](https://www.netcup.com/en/server/vps) |
| **Netcup VPS 500** | ~€8.00–€9.50/mo (flex/standard) | `4 shared vCores`, `4 GB RAM`, `128 GB SSD/NVMe` | Large/generous traffic | **Over $5/mo** on standard monthly terms (occasional promo/annual drops hover near €5). | [Netcup VPS](https://www.netcup.com/en/server/vps) |
| **Hetzner Cloud CX23** *(replaced CX22)* | **€5.99/mo** ex-VAT (`€0.0096/hr`) *(+€0.50/mo if IPv4 added separately)* | `2 shared vCPU` (x86), **`4 GB RAM`**, `40 GB NVMe` | `20 TB` (EU locations; `€1/TB` overage) | **Slightly over $5/mo** after Hetzner's 2026 price adjustments (April/June 2026). Cost-optimized tiers also see periodic stock unavailability. IPv6 is free; Primary IPv4 is `€0.50/mo`. | [Hetzner Cloud](https://www.hetzner.com/cloud/) · [Hetzner Billing FAQ](https://docs.hetzner.com/cloud/billing/faq/) |
| **Hetzner Cloud CAX11** | **€6.49/mo** ex-VAT (`€0.0104/hr`) | `2 shared vCPU` (Ampere ARM64), **`4 GB RAM`**, `40 GB NVMe` | `20 TB` (EU locations) | **Slightly over $5/mo** (same 2026 pricing & stock caveats as CX23; requires ARM64 wheel validation). | [Hetzner Cloud](https://www.hetzner.com/cloud/) |
| **Hetzner Cloud CPX11** | €17.99/mo ex-VAT | `2 shared vCPU` (AMD EPYC), `2 GB RAM`, `40 GB NVMe` | `20 TB` (EU) | **NO** — far above budget on current official Regular Performance pricing. | [Hetzner Cloud](https://www.hetzner.com/cloud/) |
| **DigitalOcean Basic Droplet** | `$4/mo` (`512 MiB`) · `$6/mo` (`1 GiB`) · **`$12/mo` (`2 GiB`)** | `1 vCPU`, `10/25/50 GiB SSD` | `500 GiB` / `1 TiB` / `2 TiB` (`$0.01/GiB` overage) | **NO** — `2 GB RAM` is `$12/mo`; `$4/mo` (`512 MiB`) OOMs immediately. | [DigitalOcean Droplets](https://www.digitalocean.com/pricing/droplets) |
| **Vultr Cloud Compute** | `$5/mo` (`1 GB` Regular) · `$6/mo` (`1 GB` HF/HP NVMe) · **`$10/mo` (`2 GB` Regular)** | `1 shared vCore`, `25–55 GB SSD/NVMe` | `1–2 TB` | **NO** — `2 GB RAM` starts at `$10/mo`; `$5/mo` (`1 GB`) is insufficient. *(Pricing verified via public summaries; direct HEAD blocked by bot filter.)* | [Vultr Pricing](https://www.vultr.com/pricing/) |
| **AWS Lightsail (IPv6-only)** | `$3.50/mo` (`512 MB`) · `$5/mo` (`1 GB`) · **`$10/mo` (`2 GB`)** | `2 shared vCPUs`, `20/40/60 GB SSD` | `1/2/3 TB` *(half in Jakarta/Mumbai/Sydney)* | **NO** — `2 GB RAM` is `$10/mo` (IPv6-only) or **`$12/mo`** (with IPv4). Note: stopped instances still accrue billing, and APAC regions get half the transfer allowance. | [AWS Lightsail Pricing](https://aws.amazon.com/lightsail/pricing/) |
| **AWS Lightsail (IPv4)** | `$5/mo` (`512 MB`) · `$7/mo` (`1 GB`) · **`$12/mo` (`2 GB`)** | `2 shared vCPUs`, `20/40/60 GB SSD` | `1/2/3 TB` *(half in Jakarta/Mumbai/Sydney)* | **NO** — `$12/mo` for `2 GB RAM`. | [AWS Lightsail Pricing](https://aws.amazon.com/lightsail/pricing/) |

> **Latency note for Indonesian audience:** EU locations (Hetzner, Netcup, OVH EU) add `~160–220 ms` RTT from Indonesia, whereas OVHcloud Singapore or Oracle Cloud Singapore / Jakarta (if selected as home region on signup) drop RTT to `~15–40 ms` — though free-tier capacity in APAC is often tighter than EU/US.

### C. Explicitly Ruled-Out PaaS Free Tiers (and Why Their $5 Tiers Fail Too)

| PaaS | Free Tier Limits | Sleep / Cold Start | Smallest 2 GB RAM Paid Price | Verdict | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Render** | **`512 MB RAM`**, `~0.1 CPU`, `750 hr/mo` free hours | Spins down after **15 min** idle (`~1 min` wake) | **Standard: `$25/mo`** (`2 GB RAM`, `1 CPU`) *(Starter `$7/mo` is still `512 MB`)* | **Ruled out** — Free tier OOMs; `2 GB` is `5×` budget. | [Render Free Docs](https://render.com/docs/free) · [Render Pricing](https://render.com/pricing) |
| **Fly.io** | **`$5/mo` free credit** on personal org (CC required; max 3 machines, `5 GB` vol). Without CC: `$1` 7-day trial, stops after 5 min idle. | Always-on within credit if sized `<= 512 MB` | **`shared-cpu-2x / 2 GB` = `$13.39/mo`** *(1× / 512 MB = `$3.69/mo`; 1× / 1 GB = `$6.70/mo`; extra RAM `$6/GB-mo`)* | **Ruled out** — `$5/mo` credit only covers `256–512 MB` always-on; `2 GB` is `2.7×` budget. | [Fly.io Pricing](https://fly.io/pricing/) · [Fly.io Pricing Docs](https://docs.fly.io/about/pricing) |
| **Railway** | **`$5/mo` non-rolling credit**, max **`0.5 GB RAM` / `1 vCPU`** per service (no CC) | Serverless sleep after **5–10 min** outbound inactivity | **Hobby (`$5/mo` base credit):** metered at **`$10/GB-mo` RAM + `$20/vCPU-mo` CPU** (`$0.15/GB` vol, `$0.05/GB` egress) → **`2 GB RAM` alone is `~$20/mo`** before CPU | **Ruled out** — Free tier caps at `0.5 GB`; always-on `2 GB` is `4×+` budget. | [Railway Pricing](https://railway.com/pricing) · [Railway Plans Docs](https://docs.railway.com/pricing/plans) |
| **Koyeb** | 1 free instance: **`512 MB RAM`**, `0.1 vCPU`, `2 GB SSD` (Frankfurt / Washington D.C.; no Volumes) | Scale-to-zero after **1 h** idle | **Eco `eMedium` (`2 GB RAM`, `1 eCPU`): `$10.71/mo`** *(note: direct HEAD blocked by bot filter; pricing verified via Koyeb search)* | **Ruled out** — Free tier OOMs; `2 GB` is `>2×` budget. | [Koyeb Pricing](https://www.koyeb.com/pricing) |

---

## 2. Data Stores: Co-Hosted vs Managed Free Tiers

| Option | Price | Limits & Specs | Cold Start / Pause | **Ephemeral Vault** / **Token Budget** Privacy & Persistence Fit | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Co-hosted Redis 7** (`redis:7-alpine`, `--save "" --appendonly no`) | **$0 incremental** | Uses host RAM (`~20–64 MB` RSS for `<= 10` users) | **0 ms** (local Docker network) | **Best match for Ephemeral Vault.** Strictly RAM-only; raw **Personal Data** never written to disk (matches [`docker-compose.yml`](../../docker-compose.yml)). Caveat: restarts clear monthly **Token Budget** counters (acceptable for demo; ADR-0008 fails open). | Repo `docker-compose.yml` |
| **Co-hosted PostgreSQL 16** (`postgres:16-alpine`) | **$0 incremental** | Uses host RAM (`~80–200 MB` tuned) & NVMe/Block Volume | **0 ms** (local Docker network) | **Cleanest single-node setup.** Zero cross-region RTT, no pause risk, full control over backups/retention for **Tenants** & **Audit Records**. | Repo `docker-compose.yml` |
| **Upstash Redis (Free)** | **$0/mo** (no CC) | `1` DB, **`500,000` commands/mo**, `10,000 cmd/s`, **`250 MB` data**, **`10 GB/mo` bandwidth** (`10 MB` max req) | None (always reachable, plus network RTT to cloud region) | **Weakens Ephemeral Vault guarantee.** Upstash provides **durable, persisted, replicated storage** — values may touch persistent media before TTL expiry. Acceptable **only** for **Token Budget** counters (or if explicitly documented as a demo tradeoff to save `~30–60 MB` RAM). | [Upstash Redis Pricing](https://upstash.com/pricing/redis) |
| **Neon Postgres (Free)** | **$0/mo** | Up to `100` projects, **`1 GB` storage/project** (`20 GB` account cap), **`100 CU-hr/mo`** (`0.25 CU` ≈ 1 GB RAM), `5 GB` egress/project | Fixed **scale-to-zero after `5 min` idle**; wakes in **a few hundred ms** | **Good offload option if stuck on a `2 GB` VPS.** Saves `~80–200 MB` RAM locally with acceptable sub-second wake-up latency on first **Request** after idle. | [Neon Pricing](https://neon.com/pricing) · [Neon Plans](https://neon.com/docs/introduction/plans) · [Neon Scale to Zero](https://neon.com/docs/introduction/scale-to-zero) |
| **Supabase Postgres (Free)** | **$0/mo** | `2` active projects, **`500 MB` DB/project**, `5 GB` DB egress (+ `5 GB` cached), no backups | **Pauses after `1 week` of inactivity** (manual unpause required in dashboard!) | **Poor fit for unattended showcase.** A quiet week takes the **Tenant** / **Audit Record** DB offline until manually unpaused. | [Supabase Pricing](https://supabase.com/pricing) · [Supabase Billing Docs](https://supabase.com/docs/guides/platform/billing-on-supabase) |

---

## 3. Frontend Hosting (`web/`, React + Vite + Tailwind Static + Build-Time Prerender)

| Provider | Price | Bandwidth / Traffic | Builds & Limits | Custom Domain / TLS | Commercial / Terms & Edge Security Synergy | Primary Source |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cloudflare Pages** *(Recommended)* | **$0/mo** | **Unlimited** static bandwidth & requests | `500` builds/mo, `1` concurrent build, `20 min` timeout, `20,000` files max, `25 MiB`/file | **`100` custom domains/project**, automatic TLS | Commercial/showcase allowed. **Huge synergy:** proxied custom domains sit behind **free foundational WAF**, DDoS protection, basic rate-limiting rules, and **Cloudflare Turnstile** (`20` widgets, **unlimited challenges** on Free) to protect the live demo endpoint from bot abuse and **Upstream Provider** quota drain. | [Pages Limits](https://developers.cloudflare.com/pages/platform/limits/) · [Turnstile Plans](https://developers.cloudflare.com/turnstile/plans/) · [Cloudflare WAF](https://developers.cloudflare.com/waf/) |
| **Vercel Hobby** | **$0/mo** | **`100 GB`/mo** Fast Data Transfer (hard pause on overage) | `1M` CDN requests/mo, `4 hr` Active CPU; pause on limit breach | Included with automatic TLS | **Strictly non-commercial / personal use only.** Acceptable for a pure open-source portfolio showcase, but violates TOS if IronVeil ever sells paid plans or acts as a commercial marketing site. No bundled Turnstile equivalent. | [Vercel Hobby Plan](https://vercel.com/docs/plans/hobby) · [Vercel Fair Use](https://vercel.com/docs/limits/fair-use-guidelines) |
| **Netlify Free** | **$0/mo** | **Credit-pooled (`300 credits/mo` hard stop):** `20 credits/GB` → **`~15 GB` max** if spent 100% on bandwidth | **`15 credits` / prod deploy** → `~20` prod deploys/mo max if spent 100% on deploys; unlimited Deploy Previews (`0` credits); hard site pause when exhausted | Included with automatic TLS | Risky for an actively iterated showcase — frequent production builds + modest traffic share the same `300`-credit pool and trigger a hard `"Site not available"` cutoff. | [Netlify Pricing](https://www.netlify.com/pricing/) |

---

## 4. Memory Budgeting & ONNX Runtime Tuning (`<= 10` Concurrent Users)

### Current Codebase Finding

Both ONNX loaders currently instantiate `ort.InferenceSession` with **default `SessionOptions`** (no explicit memory arena, memory pattern, or thread caps):
- [`src/ironveil/privacy/ner_token_onnx.py:405`](../../src/ironveil/privacy/ner_token_onnx.py#L405)
- [`src/ironveil/guardrails/prompt_injection.py:225`](../../src/ironveil/guardrails/prompt_injection.py#L225)

Additionally, CPU inference is dispatched via `asyncio.to_thread(...)` in `src/ironveil/api/service.py:178` and `src/ironveil/api/proxy.py:277,319` without a concurrency semaphore bounding simultaneous `session.run()` calls.

### Practical Memory Budget: `2 GB` vs `4 GB` Single-Node VPS

| Component | `2 GB` Tight VPS (tuned) | `4 GB` Recommended VPS (e.g., OVH VPS-1 / Hetzner CX23) | `12 GB` Oracle A1 Free |
| :--- | ---: | ---: | ---: |
| Linux OS + Docker daemon + reverse proxy (Caddy/cloudflared) | `~250–300 MB` | `~300–400 MB` | `~400 MB` |
| Python 3.12 + FastAPI (`--workers 1`) + Presidio | `~250 MB` | `~250–350 MB` | `~350 MB` |
| 2× ONNX INT8 `mDeBERTa-v3-base` (`645 MB` weights + runtime activations) | `~900–1,200 MB` *(arena off)* | `~1,200–1,600 MB` *(default/tuned)* | `~1,500–1,800 MB` *(arena on)* |
| Redis 7 (`--save "" --appendonly no`, `maxmemory 64mb`) | `~40–64 MB` | `~64 MB` | `~128 MB` |
| PostgreSQL 16 (low-RAM config: `shared_buffers=64MB`, `max_connections=20`) | `~0 MB` *(offload to Neon)* or `~100 MB` | `~120–200 MB` | `~256–512 MB` |
| **Headroom (before swap)** | **`~150–450 MB` (fragile)** | **`~1.4–2.1 GB` (healthy)** | **`~8.5+ GB` (abundant)** |
| **Recommended Swap Safety Net** | `2 GB` swapfile (swappiness=10) | `1–2 GB` swapfile | `2 GB` swapfile |

### Recommended `ort.SessionOptions` & Concurrency Guardrails

Per [ONNX Runtime Memory Tuning](https://onnxruntime.ai/docs/performance/tune-performance/memory.html) and [Threading Tuning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html):

1. **Always run Uvicorn with `--workers 1`.** Multiple worker processes duplicate the entire `~1.2–1.8 GB` ONNX model RSS per worker and will OOM even a `4 GB` host on startup.
2. **Bound concurrent CPU inference with an `asyncio.Semaphore` (e.g., `1` or `2`).** With `<= 10` concurrent demo users and local CPU `p95` of `~71–129 ms` (NER) and `~38–72 ms` (Prompt Injection), serializing or limiting to `2` in-flight inferences keeps peak activation memory flat while keeping queue wait sub-second for light bursts.
3. **Configure `ort.SessionOptions` explicitly based on host RAM:**
   - **On `4 GB` / `12 GB` hosts (speed + predictable RSS):**
     ```python
     opts = ort.SessionOptions()
     opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
     opts.intra_op_num_threads = 2  # match physical/shared vCPU count (avoid oversubscription)
     opts.inter_op_num_threads = 1
     opts.enable_cpu_mem_arena = True
     opts.enable_mem_pattern = (
         False  # safer for variable-length chat prompts (avoids arena fragmentation spikes)
     )
     ```
   - **On `2 GB` memory-constrained hosts (RAM-first):**
     ```python
     opts = ort.SessionOptions()
     opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
     opts.intra_op_num_threads = 1
     opts.inter_op_num_threads = 1
     opts.enable_cpu_mem_arena = (
         False  # returns transient allocations to OS instead of retaining high-water mark
     )
     opts.enable_mem_pattern = False  # prevents bloated cached patterns on dynamic prompt lengths
     ```
4. **Pre-download/bake ONNX weights or mount a persistent HF cache volume** so container restarts do not re-download `645 MB` from Hugging Face Hub on every deploy.

*(Note: IronVeil's `src/` files were not modified in this research branch; apply these `SessionOptions` and semaphore tweaks during the deployment implementation issue.)*

---

## 5. Top 3 Recommended Topology Archetypes

### Archetype 1 — **$0/mo Champion: Cloudflare Pages + Oracle Cloud Always Free ARM**
- **Frontend:** Cloudflare Pages (`web/` + build-time prerender SEO) + custom domain/TLS + **Turnstile** + free **WAF** / rate limiting.
- **Backend + Data Stores:** Single Oracle Cloud Always Free `VM.Standard.A1.Flex` (`2 OCPU`, **`12 GB RAM`**, `50–100 GB` Block Volume, ARM64) running Docker Compose: FastAPI (`--workers 1`) + both ONNX INT8 models + RAM-only Redis 7 (`--save "" --appendonly no`) + PostgreSQL 16 + Caddy/Cloudflare Tunnel.
- **Monthly cost:** **`$0.00/mo`**.
- **Caveats:** Must upgrade Oracle account to **PAYG** (remains `$0` while inside Always Free bounds) to bypass 7-day idle reclamation and ease `Out of host capacity` retries; set a `$1` billing budget alert. Validate `aarch64` Python wheels (`onnxruntime`, `presidio-analyzer`, and `gliner` if ever toggled on) during Docker build.

### Archetype 2 — **Strict `<= $5/mo` Reliable VPS: Cloudflare Pages + OVHcloud VPS-1**
- **Frontend:** Cloudflare Pages + Turnstile + free WAF.
- **Backend + Data Stores:** **OVHcloud VPS-1** (`2 vCores`, **`4 GB RAM`**, `40 GB NVMe`, unlimited traffic @ `500 Mbps`) running the identical single-node Docker Compose stack (`--workers 1`, `2 GB` swap safety net, RAM-only Redis 7, Postgres 16).
- **Monthly cost:** **`~$4.54–$4.77/mo`** *(ex-tax/GST)*.
- **Why pick over Archetype 1:** Zero cloud-capacity hunting, no idle-reclamation policy, predictable x86_64 wheels, and Singapore region option for low latency from Indonesia (subject to regional stock/pricing check).

### Archetype 3 — **Stretch Budget (`~$6–$7/mo`): Cloudflare Pages + Hetzner Cloud CX23 / CAX11**
- **Frontend:** Cloudflare Pages + Turnstile + free WAF.
- **Backend + Data Stores:** **Hetzner Cloud CX23** (`€5.99/mo` ex-VAT, x86_64, `4 GB RAM`) or **CAX11** (`€6.49/mo` ex-VAT, ARM64, `4 GB RAM`), plus `€0.50/mo` if a Primary IPv4 address is added (IPv6-only behind Cloudflare Tunnel avoids the IPv4 fee).
- **Monthly cost:** **`~€5.99–€6.99/mo`** *(ex-VAT; exceeds strict `$5/mo` ceiling)*.
- **Caveats:** EU datacenter latency (`~160–220 ms` RTT from Indonesia) and periodic Hetzner stock unavailability on cost-optimized tiers post-2026 price hikes.

*(Optional fallback if forced onto a `2 GB RAM` VPS such as Netcup VPS 250 `~€4–€5/mo`: offload **PostgreSQL 16** to **Neon Free** (`0` idle cost, few-hundred-ms wake after `5 min`) to reclaim `~120–200 MB` RAM, while keeping **Redis 7** co-hosted in RAM so the **Ephemeral Vault** stays strictly non-persistent.)*

---

## Sources

- [IronVeil `BENCHMARKS.md`](../../BENCHMARKS.md), [`GLOSSARY.md`](../../GLOSSARY.md), [`docker-compose.yml`](../../docker-compose.yml), [`pyproject.toml`](../../pyproject.toml)
- [Hugging Face Spaces Overview](https://huggingface.co/docs/hub/spaces-overview)
- [Hugging Face Spaces Docker SDK](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Hugging Face Spaces Settings](https://huggingface.co/docs/hub/spaces-settings)
- [Hugging Face Spaces Config Reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Hugging Face Pricing](https://huggingface.co/pricing)
- [Oracle Cloud Always Free Resources](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)
- [Hetzner Cloud Pricing](https://www.hetzner.com/cloud/)
- [Hetzner Cloud Billing FAQ (IPv4 pricing)](https://docs.hetzner.com/cloud/billing/faq/)
- [OVHcloud VPS](https://www.ovhcloud.com/en/vps/)
- [Netcup VPS](https://www.netcup.com/en/server/vps)
- [DigitalOcean Droplets Pricing](https://www.digitalocean.com/pricing/droplets)
- [Vultr Pricing](https://www.vultr.com/pricing/)
- [AWS Lightsail Pricing](https://aws.amazon.com/lightsail/pricing/)
- [Render Free Tier Docs](https://render.com/docs/free)
- [Render Pricing](https://render.com/pricing)
- [Fly.io Pricing](https://fly.io/pricing/)
- [Fly.io Pricing Docs](https://docs.fly.io/about/pricing)
- [Railway Pricing](https://railway.com/pricing)
- [Railway Plans Docs](https://docs.railway.com/pricing/plans)
- [Koyeb Pricing](https://www.koyeb.com/pricing)
- [Upstash Redis Pricing](https://upstash.com/pricing/redis)
- [Neon Pricing](https://neon.com/pricing)
- [Neon Plans Docs](https://neon.com/docs/introduction/plans)
- [Neon Scale to Zero Docs](https://neon.com/docs/introduction/scale-to-zero)
- [Supabase Pricing](https://supabase.com/pricing)
- [Supabase Billing Docs](https://supabase.com/docs/guides/platform/billing-on-supabase)
- [Cloudflare Pages Limits](https://developers.cloudflare.com/pages/platform/limits/)
- [Cloudflare Turnstile Plans](https://developers.cloudflare.com/turnstile/plans/)
- [Cloudflare WAF](https://developers.cloudflare.com/waf/)
- [Vercel Hobby Plan Docs](https://vercel.com/docs/plans/hobby)
- [Vercel Fair Use Guidelines](https://vercel.com/docs/limits/fair-use-guidelines)
- [Netlify Pricing](https://www.netlify.com/pricing/)
- [ONNX Runtime Memory Tuning](https://onnxruntime.ai/docs/performance/tune-performance/memory.html)
- [ONNX Runtime Threading Tuning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
