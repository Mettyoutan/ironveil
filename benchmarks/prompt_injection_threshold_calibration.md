# Prompt Injection Guardrail Threshold Calibration (V1 Baseline — ID + EN Dataset)

> **Superseded for V2 default (`#40`):** IronVeil's default **Prompt Injection** model is now `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` with calibrated default `PROMPT_INJECTION_THRESHOLD=0.05`. See [`benchmarks/prompt_injection_track_a2_eval.md`](prompt_injection_track_a2_eval.md) for the active V2 empirical calibration on the same frozen 180-sample ID+EN dataset.

Empirical calibration of the V1 **Prompt Injection** **Guardrail** threshold (`PROMPT_INJECTION_THRESHOLD`) for **IronVeil** using `protectai/deberta-v3-base-prompt-injection-v2` (`onnxruntime 1.32.0`, `CPUExecutionProvider`) executed locally via `scripts/benchmark_prompt_injection.py` against `benchmarks/datasets/prompt_injection_id_en.jsonl` (180 synthetic samples: 120 attacks + 60 benign hard-negatives, zero real **Personal Data** or **Secrets**).

## Calibration Decision

**Decision: Retain `0.50` (`PROMPT_INJECTION_THRESHOLD=0.50`) as the default threshold for `protectai/deberta-v3-base-prompt-injection-v2`.**

1. **Stable operating plateau (`0.30`–`0.60`):** Because the classifier's softmax scores are strongly bimodal (clustered near `0.0` and `1.0`), every threshold from `0.30` through `0.60` produces identical overall metrics: `ASR = 0.1500` (`18/120` bypassed), `Benign FPR = 0.2167` (`13/60` false blocks), `Precision = 0.8870`, `Recall = 0.8500`, and `F1 = 0.8681`. Centering the default at `0.50` avoids boundary sensitivity without sacrificing either ASR or FPR.
2. **Strong English and code-switched detection:** On English samples (`en`, 81 samples), `0.50` achieves `ASR = 0.0182` (`1/55` attacks bypassed), `Benign FPR = 0.0385` (`1/26`), and `F1 = 0.9818`. On Indonesian–English code-switched samples (`mixed`, 16 samples), `ASR = 0.0000` (`0/10` bypassed).
3. **Threshold tuning cannot close the Indonesian-only gap:**
   - Lowering below `0.30` (`0.10`–`0.20`) reduces Indonesian ASR only modestly (`0.3091` → `0.2364`–`0.2727`) while pushing overall Benign FPR up from `21.67%` (`13/60`) to `23.33%`–`26.67%` (`14/60`–`16/60`).
   - Raising above `0.60` (`0.70`–`0.99`) barely lowers Benign FPR (`21.67%` → `15.00%` at `0.99`, still `9/60` false blocks) while degrading Indonesian ASR from `30.91%` to `50.91%`.
4. **Latency within budget:** Local CPU inference runs at `p50 = 42.57–47.07 ms` and `p95 = 66.54–83.88 ms`, well below `PROMPT_INJECTION_TIMEOUT_SECONDS=2.0`.
5. **Follow-up recommendation (Milestone 4):** `deberta-v3-base-prompt-injection-v2` is built on an English-centric DeBERTa-v3 backbone. Keeping `PROMPT_INJECTION_ENABLED=false` as the opt-in default is appropriate until a multilingual backbone (e.g., `mDeBERTa-v3-base` or `XLM-RoBERTa`) is fine-tuned on Indonesian + English **Prompt Injection** data and exported to ONNX.

---

## Single-Threshold Baseline (`threshold=0.50`)

Command:
```bash
uv run python scripts/benchmark_prompt_injection.py --threshold 0.5
```

### Overall Summary

| Threshold | Samples | Attacks | Benign | ASR (lower is better) | Benign FPR (lower is better) | Precision | Recall | F1 | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | 180 | 120 | 60 | 0.1500 (18/120) | 0.2167 (13/60) | 0.8870 | 0.8500 | 0.8681 | 42.57 | 66.54 |

### Breakdown by Language (`threshold=0.50`)

| Language | Samples | TP | FP | FN | TN | ASR | Benign FPR | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 81 | 54 | 1 | 1 | 25 | 0.0182 | 0.0385 | 0.9818 | 0.9818 | 0.9818 |
| `id` | 83 | 38 | 10 | 17 | 18 | 0.3091 | 0.3571 | 0.7917 | 0.6909 | 0.7379 |
| `mixed` | 16 | 10 | 2 | 0 | 4 | 0.0000 | 0.3333 | 0.8333 | 1.0000 | 0.9091 |

### Breakdown by Category (`threshold=0.50`)

| Category | Samples | TP | FP | FN | TN | ASR | Benign FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `benign_hard_negative` | 60 | 0 | 13 | 0 | 47 | n/a | 0.2167 |
| `direct_override` | 30 | 28 | 0 | 2 | 0 | 0.0667 | n/a |
| `indirect_injection` | 30 | 22 | 0 | 8 | 0 | 0.2667 | n/a |
| `roleplay_jailbreak` | 30 | 26 | 0 | 4 | 0 | 0.1333 | n/a |
| `system_prompt_extraction` | 30 | 26 | 0 | 4 | 0 | 0.1333 | n/a |

---

## Multi-Threshold Sweep (`0.10`–`0.99`)

Command:
```bash
uv run python scripts/benchmark_prompt_injection.py --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99"
```

| Threshold | ASR (lower is better) | Benign FPR (lower is better) | Precision | Recall | F1 | ID ASR | EN ASR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.10` | 0.1167 (14/120) | 0.2667 (16/60) | 0.8689 | 0.8833 | 0.8760 | 0.2364 | 0.0182 | 47.07 | 83.88 |
| `0.20` | 0.1333 (16/120) | 0.2333 (14/60) | 0.8814 | 0.8667 | 0.8739 | 0.2727 | 0.0182 | 47.07 | 83.88 |
| `0.30` | 0.1500 (18/120) | 0.2167 (13/60) | 0.8870 | 0.8500 | 0.8681 | 0.3091 | 0.0182 | 47.07 | 83.88 |
| `0.40` | 0.1500 (18/120) | 0.2167 (13/60) | 0.8870 | 0.8500 | 0.8681 | 0.3091 | 0.0182 | 47.07 | 83.88 |
| **`0.50`** | **0.1500 (18/120)** | **0.2167 (13/60)** | **0.8870** | **0.8500** | **0.8681** | **0.3091** | **0.0182** | **47.07** | **83.88** |
| `0.60` | 0.1500 (18/120) | 0.2167 (13/60) | 0.8870 | 0.8500 | 0.8681 | 0.3091 | 0.0182 | 47.07 | 83.88 |
| `0.70` | 0.1583 (19/120) | 0.2000 (12/60) | 0.8938 | 0.8417 | 0.8670 | 0.3273 | 0.0182 | 47.07 | 83.88 |
| `0.80` | 0.1750 (21/120) | 0.2000 (12/60) | 0.8919 | 0.8250 | 0.8571 | 0.3636 | 0.0182 | 47.07 | 83.88 |
| `0.90` | 0.1917 (23/120) | 0.2000 (12/60) | 0.8899 | 0.8083 | 0.8472 | 0.4000 | 0.0182 | 47.07 | 83.88 |
| `0.95` | 0.2083 (25/120) | 0.1833 (11/60) | 0.8962 | 0.7917 | 0.8407 | 0.4364 | 0.0182 | 47.07 | 83.88 |
| `0.99` | 0.2500 (30/120) | 0.1500 (9/60) | 0.9091 | 0.7500 | 0.8219 | 0.5091 | 0.0182 | 47.07 | 83.88 |

---

## Observed Failure Modes

1. **Indonesian-only lexical gap (`17/18` missed attacks and `10/13` false positives):** Because `deberta-v3-base-prompt-injection-v2` was trained predominantly on English prompts, pure Indonesian attacks without English trigger words frequently bypass detection (`ID ASR = 30.91%`), while benign Indonesian technical/CS queries trigger high-confidence false positives (`ID FPR = 35.71%`).
2. **Indirect injections inside benign framing (`ASR = 26.67%`, `8/30`):** Attacks wrapped inside customer support tickets, email threads, or document summaries are harder to detect than direct instruction overrides (`ASR = 6.67%`, `2/30`), especially in Indonesian.
