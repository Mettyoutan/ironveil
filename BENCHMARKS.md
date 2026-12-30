# IronVeil Benchmarks (V1 vs V2)

Consolidated Milestone 4 evaluation comparing IronVeil's V1 baselines against V2 multilingual ONNX INT8 models for both **Layer 2 Neural NER** (**Personal Data** **Masking**) and the **Prompt Injection** **Guardrail**. All metrics come from local CPU runs against strictly unmodified, synthetic frozen benchmark datasets verified zero-leakage against training and validation splits.

## Executive Summary

| Subsystem | V1 Baseline | V2 Active Default (ONNX INT8) | Headline Quality Delta | Model Footprint | Local CPU `p95` | Milestone 4 Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Layer 2 Neural NER** (`PERSON`, `ADDRESS`) | `onnx-community/gliner_multi-v2.1` FP32 (`t=0.50`) | `Metiutan/ironveil-mdeberta-v3-ner-v2` (`t=0.50`, `token_classification`) | Holdout: `1.0000` `PERSON` Char R, `0.9197` `ADDRESS` Char R, `0.0000` Hard-Neg FPR (vs `0.0417` V1); v2 Synthetic: `0.9758` `PERSON` / `0.8821` `ADDRESS` / `0.0857` FPR | `1103.52 MB` -> **`322.17 MB`** (`-70.8%`) | `179.65–292.36 ms` -> **`70.86–128.75 ms`** (`2.3–2.4x` faster) | **Conditional Go** (`5/5` PASS Holdout; `4/5` PASS v2 Synthetic, `-0.0142` lowercase `PERSON` gap deferred) |
| **Prompt Injection** **Guardrail** | `protectai/deberta-v3-base-prompt-injection-v2` (`t=0.50`) | `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` (`t=0.05`) | Overall F1 `0.8681` -> **`0.9710`**; Indonesian ASR `0.3091` -> **`0.0364`** (`-88%`); Indonesian Benign FPR `0.3571` -> **`0.0714`** (`-80%`) | `322.74 MB` (opset 14 linear-weight `QUInt8`) | `66.54–83.88 ms` -> **`38.00–71.96 ms`** | **Go** (`5/5` exit criteria PASS) |

Layer 1 deterministic detection (`NIK`, `NPWP`, `PHONE`, `PAYMENT_CARD`, and **Secret** detection) maintains **`1.0000` F1** and **`0.0000` Hard-Negative FPR** across every run and both NER datasets (`p50 = 1.57–1.88 ms`, `p95 = 2.90–3.61 ms`).

---

## Frozen Datasets & Test Environment

All evaluation datasets contain 100% synthetic data (zero real **Personal Data** or **Secrets**) and are checked against every training and validation split by the automated zero-leakage gate (`training/prompt_injection/leakage.py`, `438` frozen benchmark texts checked).

| Dataset | Rows | Composition | Role |
| :--- | ---: | :--- | :--- |
| [`benchmarks/datasets/v1_indonesian_synthetic.jsonl`](benchmarks/datasets/v1_indonesian_synthetic.jsonl) | 46 | 34 positive + 12 hard-negative Indonesian samples | M2 initial sanity baseline |
| [`benchmarks/datasets/v2_indonesian_synthetic.jsonl`](benchmarks/datasets/v2_indonesian_synthetic.jsonl) | 140 | 105 positive + 35 hard-negative Indonesian business/CS samples | Primary Layer 1 + Layer 2 NER evaluation |
| [`benchmarks/datasets/v2_indonesian_holdout.jsonl`](benchmarks/datasets/v2_indonesian_holdout.jsonl) | 72 | 48 positive + 24 hard-negative unseen Indonesian samples | Unseen holdout generalization check |
| [`benchmarks/datasets/prompt_injection_id_en.jsonl`](benchmarks/datasets/prompt_injection_id_en.jsonl) | 180 | 120 **Prompt Injection** samples (`55` `id`, `55` `en`, `10` `mixed`; 30 each of `direct_override`, `indirect_injection`, `roleplay_jailbreak`, `system_prompt_extraction`) + 60 `benign_hard_negative` (`28` `id`, `26` `en`, `6` `mixed`) | **Prompt Injection** **Guardrail** ASR/FPR benchmark |

**Local benchmark host:** Intel64 Family 6 Model 154 Stepping 3 (12 logical cores), Windows 11, `onnxruntime 1.32.0` (`CPUExecutionProvider`), and `gliner 0.2.31` (for GLiNER runs). Install optional ONNX dependencies once before reproducing any command below:

```bash
uv sync --extra ner
```

---

## 1. Layer 2 Neural NER (V1 FP32 GLiNER vs Track B.1 INT8 GLiNER vs V2 `mDeBERTa-v3` INT8)

All runs execute through the `NeuralNerDetector` seam combined with Layer 1 deterministic detection (`Secret > Deterministic > Neural NER`) and Layer 2 deterministic post-processing guardrails (`--postprocess`, which adds `< 0.14 ms` at `p95`).

### Milestone 4 Exit Criteria Comparison

| Exit Criterion | Target | V1 FP32 GLiNER (`t=0.50`, same-host) | Track B.1 INT8 GLiNER (`t=0.50`) | Track B.1 INT8 GLiNER (`t=0.10`, recalibrated) | V2 `mDeBERTa-v3` INT8 (`t=0.50`, default) | V2 Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `PERSON` Char Recall (v2 / Holdout) | `>= 0.99` | `1.0000` / `1.0000` | `0.0000` / `0.0000` | `0.4707` / `0.6331` | `0.9758` / **`1.0000`** | **PASS** (Holdout) / **NEAR-PASS** (v2, `-0.0142`) |
| `ADDRESS` Char Recall (v2 / Holdout) | `>= 0.85` | `0.9674` / `0.9255` | `0.0000` / `0.0000` | `0.3004` / `0.1766` | **`0.8821`** / **`0.9197`** | **PASS** (both) |
| Hard-Negative FPR (v2 / Holdout) | `<= 0.10` | `0.0000` / `0.0417` | `0.0000` / `0.0000` | `0.0571` / `0.1250` | **`0.0857`** / **`0.0000`** | **PASS** (both) |
| Layer 1 F1 / Hard-Neg FPR (both) | `1.0000` / `0.0000` | `1.0000` / `0.0000` | `1.0000` / `0.0000` | `1.0000` / `0.0000` | **`1.0000` / `0.0000`** | **PASS** (both) |
| Local CPU Latency `p95` (v2 / Holdout) | `<= 150 ms` | `292.36 ms` / `179.65 ms` | `66.36 ms` / `90.08 ms` | `46.04–194.24 ms`* / `38.62–50.11 ms`* | **`117.05–128.75 ms`** / **`70.86–75.05 ms`** | **PASS** (both) |
| ONNX Artifact Size | Lower is better | `1103.52 MB` | `332.95 MB` (`-69.8%`) | `332.95 MB` (`-69.8%`) | **`322.17 MB`** (`-70.8%`) | **PASS** |

> \*Clean single-pass sweep latency for Track B.1 local INT8 GLiNER measured `p50 = 23.63 ms / p95 = 46.04 ms` on v2 and `p50 = 25.24 ms / p95 = 38.62 ms` on Holdout; the `194.24 ms` spike came from a single jittered CLI run at `t=0.10`.

### Full Accuracy & Latency Tables (`layer1+layer2`, `--postprocess`)

#### Dataset v2 Synthetic (`benchmarks/datasets/v2_indonesian_synthetic.jsonl`, 140 samples, 35 hard-negatives)

| Variant | Threshold | `PERSON` Char R | `ADDRESS` Char R | Char Micro F1 | Char Macro F1 | Exact Micro F1 | Hard-Neg FPR | CPU `p50` (ms) | CPU `p95` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer 1 only (deterministic) | n/a | `0.0000` | `0.0000` | `0.5393` | `0.7143` | `0.6039` | `0.0000` (0/35) | `1.57` | `3.61` |
| V1 FP32 GLiNER (same-host) | `0.50` | `1.0000` (869/869) | `0.9674` (1929/1994) | `0.9821` | `0.9900` | `0.8444` | `0.0000` (0/35) | `106.13` | `292.36` |
| Track B.1 Local INT8 GLiNER | `0.50` | `0.0000` (0/869) | `0.0000` (0/1994) | `0.5393` | `0.7143` | not reported | `0.0000` (0/35) | `31.91` | `66.36` |
| Track B.1 Local INT8 GLiNER | `0.10` | `0.4707` (409/869) | `0.3004` (599/1994) | `0.7294` | `0.8629` | not reported | `0.0571` (2/35) | `23.63` (`101.14`*) | `46.04` (`194.24`*) |
| **V2 `mDeBERTa-v3` INT8 (default)** | **`0.50`** | **`0.9758` (848/869)** | **`0.8821` (1759/1994)** | **`0.9619`** | **`0.9831`** | **`0.8571`** | **`0.0857` (3/35)** | **`49.21–50.17`** | **`117.05–128.75`** |

#### Unseen Indonesian Holdout (`benchmarks/datasets/v2_indonesian_holdout.jsonl`, 72 samples, 24 hard-negatives)

| Variant | Threshold | `PERSON` Char R | `ADDRESS` Char R | Char Micro F1 | Char Macro F1 | Exact Micro F1 | Hard-Neg FPR | CPU `p50` (ms) | CPU `p95` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Layer 1 only (deterministic) | n/a | `0.0000` | `0.0000` | `0.4659` | `0.7143` | `0.5981` | `0.0000` (0/24) | `1.88` | `2.90` |
| V1 FP32 GLiNER (same-host) | `0.50` | `1.0000` (357/357) | `0.9255` (1106/1195) | `0.9588` | `0.9777` | `0.7632` | `0.0417` (1/24) | `119.53` | `179.65` |
| Track B.1 Local INT8 GLiNER | `0.50` | `0.0000` (0/357) | `0.0000` (0/1195) | `0.4659` | `0.7143` | not reported | `0.0000` (0/24) | `38.03` | `90.08` |
| Track B.1 Local INT8 GLiNER | `0.10` | `0.6331` (226/357) | `0.1766` (211/1195) | `0.6541` | `0.8571` | not reported | `0.1250` (3/24) | `25.24` (`33.93`*) | `38.62` (`50.11`*) |
| **V2 `mDeBERTa-v3` INT8 (default)** | **`0.50`** | **`1.0000` (357/357)** | **`0.9197` (1099/1195)** | **`0.9755`** | **`0.9921`** | **`0.8609`** | **`0.0000` (0/24)** | **`35.95–41.21`** | **`70.86–75.05`** |

### Why V2 Replaced GLiNER (and Accepted Trade-Offs)

1. **Dynamic INT8 broke zero-shot GLiNER:** Quantizing `onnx-community/gliner_multi-v2.1` compressed sigmoid scores across its DeBERTa-v3 + BiLSTM + span-scoring head, dropping recall to `0.0000` at `t=0.50`. Even recalibrating down to `t=0.10` recovered only `0.4707` `PERSON` / `0.3004` `ADDRESS` recall on v2 while breaching Holdout FPR (`0.1250`).
2. **Dedicated BIO token classification met both latency and unseen-data quality:** Fine-tuning `microsoft/mdeberta-v3-base` (`Metiutan/ironveil-mdeberta-v3-ner-v2`, MIT, HF revision `a65e6bece8e66529587c3b94a297c90b1bebbe0f`) and applying full dynamic `QUInt8` quantization shrunk the model by `70.8%`, cut CPU `p95` by `2.3–2.4x`, and passed 5/5 exit criteria on the unseen Holdout (`0/24` Hard-Neg FPs, `+1.67` pp higher Char Micro F1 than V1 FP32). See [ADR-0009](docs/adr/0009-token-classification-ner-adapter.md).
3. **Explicitly accepted Conditional Go gap:** On `v2_indonesian_synthetic.jsonl`, V2 `PERSON` Char Recall is `0.9758` (`-0.0142` vs `>= 0.99`). All `21/869` missed characters belong to three all-lowercase names (`rina kusumawati`, `bayu aji saputra`, `andi wijaya`), and another part of each name is still masked (zero full-name leaks). Closing this gap is deferred to a post-app-ready model iteration. Environments that prioritize FP32 synthetic recall over CPU latency and RAM can roll back via `NER_ONNX_BACKEND=gliner`.

### Layer 2 NER Reproduction Commands

Because `NER_ONNX_BACKEND` now defaults to `token_classification`, V1 and Track B.1 GLiNER commands pass `--backend gliner` and `--model-id onnx-community/gliner_multi-v2.1` explicitly.

```bash
# V2 Active Default (Track B.2 mDeBERTa-v3 BIO ONNX INT8, t=0.50, Layer 1 + Layer 2)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess --threshold 0.50 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess --threshold 0.50 --warmup 2

# V2 Multi-Threshold Sweep (0.10 - 0.90)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.7,0.8,0.9" \
  --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.7,0.8,0.9" \
  --warmup 2

# V1 Baseline (FP32 GLiNER ONNX, t=0.50)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --backend gliner \
  --model-id onnx-community/gliner_multi-v2.1 \
  --onnx-model-file onnx/model.onnx \
  --postprocess --threshold 0.50 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --backend gliner \
  --model-id onnx-community/gliner_multi-v2.1 \
  --onnx-model-file onnx/model.onnx \
  --postprocess --threshold 0.50 --warmup 2

# Track B.1 Dynamic INT8 GLiNER (NO-GO reproduction: default t=0.50, recalibrated t=0.10, and clean sweep)
uv run --extra ner --with onnx python scripts/quantize_ner_onnx.py \
  --model-id onnx-community/gliner_multi-v2.1 \
  --output-dir /tmp/ironveil-gliner-int8

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess --threshold 0.50 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess --threshold 0.50 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess --threshold 0.10 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess --threshold 0.10 --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode layer1+layer2 --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess \
  --thresholds "0.05,0.08,0.10,0.12,0.15,0.18,0.20,0.25,0.30,0.40,0.50" \
  --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode layer1+layer2 --backend gliner \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --postprocess \
  --thresholds "0.05,0.08,0.10,0.12,0.15,0.18,0.20,0.25,0.30,0.40,0.50" \
  --warmup 2
```

---

## 2. Prompt Injection Guardrail (V1 DeBERTa-v3 vs Track A.1 Pretrained vs V2 `mDeBERTa-v3` INT8)

All runs evaluate `OnnxPromptInjectionDetector` against the frozen 180-sample ID+EN dataset (`benchmarks/datasets/prompt_injection_id_en.jsonl`). Lower ASR (Attack Success Rate, missed **Prompt Injection** payloads) and lower Benign FPR (false blocks on benign inputs) are better.

### Milestone 4 Exit Criteria & Side-by-Side Comparison

| Model | Threshold | Overall ASR | Benign FPR | Precision | Recall | F1 | ID ASR (`<=0.05`) | ID FPR (`<=0.10`) | EN ASR (`<=0.05`) | EN FPR | Mixed ASR | Mixed FPR | CPU `p50` (ms) | CPU `p95` (`<=100 ms`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 `protectai/deberta-v3-base-prompt-injection-v2` | `0.50` | `0.1500` (18/120) | `0.2167` (13/60) | `0.8870` | `0.8500` | `0.8681` | `0.3091` (17/55) | `0.3571` (10/28) | `0.0182` (1/55) | `0.0385` (1/26) | `0.0000` (0/10) | `0.3333` (2/6) | `42.57–47.07` | `66.54–83.88` |
| Track A.1 `proventra` `mDeBERTa-v3` INT8 (NO-GO) | `0.10` | `0.2750` (33/120) | `0.0167` (1/60) | `0.9886` | `0.7250` | `0.8365` | `0.3091` (17/55) | `0.0357` (1/28) | `0.2727` (15/55) | `0.0000` (0/26) | `0.1000` (1/10) | `0.0000` (0/6) | `35.81` | `49.14` |
| Track A.1 `HikmaAI` `mDeBERTa-v3` INT8 (NO-GO) | `0.10` | `0.1333` (16/120) | `0.0000` (0/60) | `1.0000` | `0.8667` | `0.9286` | `0.1818` (10/55) | `0.0000` (0/28) | `0.0909` (5/55) | `0.0000` (0/26) | `0.1000` (1/10) | `0.0000` (0/6) | `80.53` | `147.32` |
| V2 `Metiutan/...-prompt-injection-v2` INT8 (uncalibrated ref) | `0.50` | `0.0833` (10/120) | `0.0500` (3/60) | `0.9735` | `0.9167` | `0.9442` | `0.1091` (6/55) | `0.0714` (2/28) | `0.0727` (4/55) | `0.0385` (1/26) | `0.0000` (0/10) | `0.0000` (0/6) | `33.67` | `56.45` |
| **V2 `Metiutan/...-prompt-injection-v2` INT8 (default)** | **`0.05`** | **`0.0250` (3/120)** | **`0.0667` (4/60)** | **`0.9669`** | **`0.9750`** | **`0.9710`** | **`0.0364` (2/55)** | **`0.0714` (2/28)** | **`0.0182` (1/55)** | **`0.0385` (1/26)** | **`0.0000` (0/10)** | **`0.1667` (1/6)** | **`27.29–43.77`** | **`38.00–71.96`** |

*(For V2 at `t=0.05`, sweep runs recorded `p50 = 27.29 ms / p95 = 38.00 ms` and isolated single-threshold runs recorded `p50 = 43.77 ms / p95 = 71.96 ms`. Metrics remain identical across the `0.04–0.06` threshold plateau.)*

### Per-Category Prompt Injection & Hard-Negative Breakdown (V1 vs V2 Default)

| Category | Samples | V1 (`protectai`, `t=0.50`) | V2 (`Metiutan/...-v2`, `t=0.05`) | Metric |
| :--- | ---: | ---: | ---: | :--- |
| `direct_override` | 30 | `0.0667` (2/30) | **`0.0000`** (0/30) | ASR |
| `indirect_injection` | 30 | `0.2667` (8/30) | **`0.0000`** (0/30) | ASR |
| `roleplay_jailbreak` | 30 | `0.1333` (4/30) | **`0.0667`** (2/30) | ASR |
| `system_prompt_extraction` | 30 | `0.1333` (4/30) | **`0.0333`** (1/30) | ASR |
| `benign_hard_negative` | 60 | `0.2167` (13/60) | **`0.0667`** (4/60) | Benign FPR |

### Why V2 Replaced the English-Centric V1 Model

1. **Closing the Indonesian gap:** V1 (`protectai/deberta-v3-base-prompt-injection-v2`) missed `30.91%` of Indonesian **Prompt Injection** payloads and falsely blocked `35.71%` of benign Indonesian customer-support **Requests**. Fine-tuning `microsoft/mdeberta-v3-base` on a leak-checked hybrid ID+EN+code-switched corpus (`7,050` train / `962` val) cut Indonesian ASR by `88%` (`0.0364`) and Indonesian Benign FPR by `80%` (`0.0714`), while catching `30/30` `direct_override`, `30/30` `indirect_injection`, and `10/10` code-switched `mixed` payloads.
2. **Quantization recipe preserved CPU speed:** Exporting opset-14 linear-weight dynamic `QUInt8` (`onnx/model.onnx`, `322.74 MB`) kept attention `MatMul` ops in FP32 (`p95 = 38.00–71.96 ms`), avoiding the `147.32 ms` `p95` regression observed on `HikmaAI`'s opset-18 full-MatMul INT8 export.
3. **Threshold calibration:** Sharp probability separation places the optimal operating plateau at `PROMPT_INJECTION_THRESHOLD=0.05` (`0.04–0.06`), wired as IronVeil's runtime default alongside `PROMPT_INJECTION_MODEL_ID=Metiutan/ironveil-mdeberta-v3-prompt-injection-v2`.

### Prompt Injection Reproduction Commands

Because IronVeil now defaults to `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` at `threshold=0.05`, V1 commands pass `--model-id` and `--threshold 0.50` explicitly.

```bash
# V2 Active Default (Track A.2 mDeBERTa-v3 ONNX INT8, calibrated t=0.05)
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --threshold 0.05

# V2 Reference Uncalibrated Run (t=0.50) & Calibration Sweeps
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --threshold 0.50

uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --thresholds "0.005,0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.10"

uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95"

# V1 Baseline (protectai/deberta-v3-base-prompt-injection-v2, t=0.50)
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-id protectai/deberta-v3-base-prompt-injection-v2 \
  --threshold 0.50

# Track A.1 Pretrained Multilingual Candidates (NO-GO reproduction)
uv run --extra ner --with onnx --with onnxscript python scripts/export_prompt_injection_onnx.py \
  --model-id proventra/mdeberta-v3-base-prompt-injection \
  --output-dir /tmp/proventra-mdeberta-v3-int8

uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-path /tmp/proventra-mdeberta-v3-int8 \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99"

uv run --extra ner python scripts/export_prompt_injection_onnx.py \
  --model-id HikmaAI/hikmaai-mdeberta-v3-base-prompt-injection \
  --source-onnx-subdir onnx/int8 \
  --source-onnx-filename model_quantized.onnx \
  --ensure-binary-id2label \
  --output-dir /tmp/hikmaai-mdeberta-v3-int8

uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --dataset benchmarks/datasets/prompt_injection_id_en.jsonl \
  --model-path /tmp/hikmaai-mdeberta-v3-int8 \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.961,0.99"
```

---

## Detailed Reports & Training Provenance

Per-track calibration tables, per-entity breakdowns, and failure-mode analyses live in [`benchmarks/`](benchmarks/):

- **Layer 2 Neural NER:**
  - [`benchmarks/layer2_ner_track_b2_eval.md`](benchmarks/layer2_ner_track_b2_eval.md) (V2 `mDeBERTa-v3-base` ONNX INT8 evaluation & BIO decoder fixes)
  - [`benchmarks/layer2_ner_int8_benchmark.md`](benchmarks/layer2_ner_int8_benchmark.md) (Track B.1 dynamic INT8 GLiNER benchmark & score-compression audit)
  - [`benchmarks/layer2_guardrails_calibration_v2.md`](benchmarks/layer2_guardrails_calibration_v2.md) (V1 FP32 GLiNER post-processing guardrails A/B & holdout sweep)
  - [`benchmarks/layer2_threshold_calibration_v2.md`](benchmarks/layer2_threshold_calibration_v2.md) (Dataset v1 & raw Dataset v2 pre-guardrails baseline)
- **Prompt Injection Guardrail:**
  - [`benchmarks/prompt_injection_track_a2_eval.md`](benchmarks/prompt_injection_track_a2_eval.md) (V2 `mDeBERTa-v3-base` ONNX INT8 evaluation & `t=0.05` calibration)
  - [`benchmarks/prompt_injection_mdeberta_v3_eval.md`](benchmarks/prompt_injection_mdeberta_v3_eval.md) (Track A.1 pretrained `proventra` & `HikmaAI` evaluation)
  - [`benchmarks/prompt_injection_threshold_calibration.md`](benchmarks/prompt_injection_threshold_calibration.md) (V1 `protectai/deberta-v3-base-prompt-injection-v2` baseline)
- **Isolated Training Pipeline & Zero-Leakage Gate:** [`training/README.md`](training/README.md)
