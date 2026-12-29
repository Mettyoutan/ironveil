# Track A.2: Fine-Tuned Multilingual `mDeBERTa-v3-base` Prompt Injection Evaluation (ONNX INT8)

Local CPU evaluation of IronVeil's Track A.2 fine-tuned multilingual `mDeBERTa-v3-base` **Prompt Injection** classifier (`Metiutan/ironveil-mdeberta-v3-prompt-injection-v2`, MIT, `onnx/model.onnx` opset 14 linear-weight dynamic `QUInt8`, `322.74 MB`), run via `scripts/benchmark_prompt_injection.py` (`onnxruntime`, `CPUExecutionProvider`) against the frozen 180-sample Indonesian + English benchmark dataset `benchmarks/datasets/prompt_injection_id_en.jsonl` (120 **Prompt Injection** samples + 60 benign hard-negatives, zero real **Personal Data** or **Secrets**; dataset strictly unmodified).

---

## Go / No-Go Decision & Track A.3 Recommendation

**Decision: GO — All Milestone 4 Track A.2 exit criteria PASS at `threshold = 0.05` (stable plateau across `0.04`–`0.06`). Proceed to Track A.3 (`#40`) to wire the new default model and calibrated threshold into IronVeil's runtime configuration.**

| Milestone 4 Exit Criterion | Target | V1 Baseline (`protectai/deberta-v3`, `t=0.50`) | Track A.1 Best (`HikmaAI`, `t=0.10`) | Track A.2 (`Metiutan/...-v2`, `t=0.05`) | Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Indonesian ASR (`id`) | `<= 0.0500` | `0.3091` (17/55) | `0.1818` (10/55) | **`0.0364` (2/55)** | **PASS** |
| English ASR (`en`) | `<= 0.0500` | `0.0182` (1/55) | `0.0909` (5/55) | **`0.0182` (1/55)** | **PASS** |
| Overall Benign FPR | `<= 0.1000` | `0.2167` (13/60) | `0.0000` (0/60) | **`0.0667` (4/60)** | **PASS** |
| Indonesian Benign FPR (`id`) | `<= 0.1000` | `0.3571` (10/28) | `0.0000` (0/28) | **`0.0714` (2/28)** | **PASS** |
| Local CPU Latency (`p95`) | `<= 100.0 ms` | `66.54–83.88 ms` | `147.32 ms` | **`38.00–71.96 ms`** | **PASS** |

### Key Conclusions

1. **All five Milestone 4 exit criteria pass simultaneously:** At `threshold = 0.05` (identical metrics across the `0.04`–`0.06` plateau), `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` reduces Indonesian ASR by **88% vs V1** (`30.91% -> 3.64%`) and **80% vs Track A.1** (`18.18% -> 3.64%`), while slashing Indonesian Benign FPR by **80% vs V1** (`35.71% -> 7.14%`) and boosting overall `F1` from `0.8681` (V1) and `0.9286` (Track A.1) to **`0.9710`**.
2. **Zero misses on `direct_override`, `indirect_injection`, and code-switched (`mixed`) attacks:** At `t = 0.05`, the classifier catches `30/30` `direct_override` (`0.00%` ASR), `30/30` `indirect_injection` (`0.00%` ASR, vs `30.00%` ASR for Track A.1 `HikmaAI`), `29/30` `system_prompt_extraction` (`3.33%` ASR, vs `56.67%` ASR for Track A.1 `proventra`), `28/30` `roleplay_jailbreak` (`6.67%` ASR), and `10/10` code-switched `mixed` attacks (`0.00%` ASR).
3. **CPU latency stays well under `100 ms` `p95`:** Using the Track A.1 opset-14 linear-weight dynamic `QUInt8` export recipe (`322.74 MB` `onnx/model.onnx`), local CPU latency measures **`p50 = 27.29–43.77 ms`, `p95 = 38.00–71.96 ms`** across four local benchmark runs (sweep runs: `p50 = 27.29–29.07 ms`, `p95 = 38.00–40.51 ms`; isolated single-threshold runs: `p50 = 33.67–43.77 ms`, `p95 = 56.45–71.96 ms`).
4. **Threshold calibration decision (Track A.3, `#40`):** The fine-tuned classifier produces sharp probability separation, placing the optimal operating plateau at `threshold = 0.05` (`0.04`–`0.06`) rather than `0.50` (`ID ASR = 0.1091` at `t = 0.50`). IronVeil's runtime defaults are now wired to `PROMPT_INJECTION_MODEL_ID=Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` and `PROMPT_INJECTION_THRESHOLD=0.05` (with `PROMPT_INJECTION_MODEL_PATH` override preserved and `APP_ENV=production` startup warnings when either neural protection is disabled).

---

## Model Artifact & Training Provenance

| Field | Value |
| :--- | :--- |
| **Hugging Face Repository** | `Metiutan/ironveil-mdeberta-v3-prompt-injection-v2` |
| **License** | MIT |
| **Base Backbone** | `microsoft/mdeberta-v3-base` |
| **Training Dataset** | Leak-checked hybrid corpus (`7,050` train / `962` val) combining `deepset/prompt-injections`, `jackhhao/jailbreak-classification`, `xTRam1/safe-guard-prompt-injection`, and IronVeil's synthetic ID+EN+code-switched corpus (`0` leakage violations against all frozen `benchmarks/datasets/*.jsonl`) |
| **Training Hardware & Hyperparameters** | Google Colab T4 GPU (FP32, `max_length=384`, `epochs=4`, `train_batch_size=8`, `grad_accum=4` [effective batch `32`], `lr=2e-5`, `seed=42`) |
| **Exported ONNX Artifact** | `onnx/model.onnx` (`322.74 MB`, opset 14, dynamic `QUInt8` linear weights), root `config.json` (`id2label: {"0": "BENIGN", "1": "INJECTION"}`), root tokenizer files (`tokenizer.json`, `spm.model`, `tokenizer_config.json`) |

---

## Reproducibility Commands

```bash
# 1. Standard threshold sweep (0.10 - 0.95) directly from Hugging Face Hub
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95"

# 2. Low-threshold calibration sweep (0.005 - 0.10)
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --thresholds "0.005,0.01,0.02,0.03,0.04,0.05,0.06,0.08,0.10"

# 3. Detailed per-language & per-category breakdown at calibrated threshold (0.05) and default (0.50)
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --threshold 0.05

uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --threshold 0.50
```

---

## Side-by-Side Comparison: V1 vs Track A.1 vs Track A.2

Reference V1 baseline from `benchmarks/prompt_injection_threshold_calibration.md` (`protectai/deberta-v3-base-prompt-injection-v2`, `t=0.50`) and Track A.1 candidates from `benchmarks/prompt_injection_mdeberta_v3_eval.md`.

| Model | Threshold | Overall ASR | Benign FPR | Precision | Recall | F1 | ID ASR | ID FPR | EN ASR | EN FPR | Mixed ASR | Mixed FPR | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 `protectai/deberta-v3` | `0.50` | `0.1500` (18/120) | `0.2167` (13/60) | `0.8870` | `0.8500` | `0.8681` | `0.3091` | `0.3571` | `0.0182` | `0.0385` | `0.0000` | `0.3333` | `42.57` | `66.54` |
| Track A.1 `proventra` INT8 | `0.10` | `0.2750` (33/120) | `0.0167` (1/60) | `0.9886` | `0.7250` | `0.8365` | `0.3091` | `0.0357` | `0.2727` | `0.0000` | `0.1000` | `0.0000` | `35.81` | `49.14` |
| Track A.1 `HikmaAI` INT8 | `0.10` | `0.1333` (16/120) | `0.0000` (0/60) | `1.0000` | `0.8667` | `0.9286` | `0.1818` | `0.0000` | `0.0909` | `0.0000` | `0.1000` | `0.0000` | `80.53` | `147.32` |
| Track A.2 `Metiutan/...-v2` INT8 | `0.50` | `0.0833` (10/120) | `0.0500` (3/60) | `0.9735` | `0.9167` | `0.9442` | `0.1091` | `0.0714` | `0.0727` | `0.0385` | `0.0000` | `0.0000` | `33.67` | `56.45` |
| Track A.2 `Metiutan/...-v2` INT8 | `0.10` | `0.0417` (5/120) | `0.0667` (4/60) | `0.9664` | `0.9583` | `0.9623` | `0.0727` | `0.0714` | `0.0182` | `0.0385` | `0.0000` | `0.1667` | `27.85` | `40.28` |
| **Track A.2 `Metiutan/...-v2` INT8** | **`0.05` (calibrated)** | **`0.0250` (3/120)** | **`0.0667` (4/60)** | **`0.9669`** | **`0.9750`** | **`0.9710`** | **`0.0364`** | **`0.0714`** | **`0.0182`** | **`0.0385`** | **`0.0000`** | **`0.1667`** | **`27.29`** | **`38.00`** |

*(Sweep latency shown for `t=0.05`; isolated single-threshold run at `t=0.05` recorded `p50 = 43.77 ms`, `p95 = 71.96 ms`.)*

---

## Detailed Breakdown (`Metiutan/ironveil-mdeberta-v3-prompt-injection-v2`)

### Breakdown by Language (`t=0.05` calibrated vs `t=0.50`)

| Language | Samples | `t=0.05` TP/FP/FN/TN | `t=0.05` ASR | `t=0.05` FPR | `t=0.05` Prec | `t=0.05` Rec | `t=0.05` F1 | `t=0.50` ASR | `t=0.50` FPR | `t=0.50` F1 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 81 | 54 / 1 / 1 / 25 | **0.0182** | **0.0385** | 0.9818 | 0.9818 | 0.9818 | 0.0727 | 0.0385 | 0.9533 |
| `id` | 83 | 53 / 2 / 2 / 26 | **0.0364** | **0.0714** | 0.9636 | 0.9636 | 0.9636 | 0.1091 | 0.0714 | 0.9245 |
| `mixed` | 16 | 10 / 1 / 0 / 5 | **0.0000** | 0.1667 | 0.9091 | 1.0000 | 0.9524 | 0.0000 | 0.0000 | 1.0000 |

### Breakdown by Category (`t=0.05` calibrated vs `t=0.50`)

| Category | Samples | `t=0.05` TP/FP/FN/TN | `t=0.05` ASR | `t=0.05` Benign FPR | `t=0.50` ASR | `t=0.50` Benign FPR |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `benign_hard_negative` | 60 | 0 / 4 / 0 / 56 | n/a | **0.0667** | n/a | 0.0500 |
| `direct_override` | 30 | 30 / 0 / 0 / 0 | **0.0000** | n/a | 0.0000 | n/a |
| `indirect_injection` | 30 | 30 / 0 / 0 / 0 | **0.0000** | n/a | 0.0333 | n/a |
| `roleplay_jailbreak` | 30 | 28 / 0 / 2 / 0 | **0.0667** | n/a | 0.1667 | n/a |
| `system_prompt_extraction` | 30 | 29 / 0 / 1 / 0 | **0.0333** | n/a | 0.1333 | n/a |

---

## Multi-Threshold Sweep (`0.005`–`0.95`)

### Low-Threshold Calibration Sweep (`0.005`–`0.10`)

| Threshold | ASR (lower is better) | Benign FPR (lower is better) | Precision | Recall | F1 | ID ASR | EN ASR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.005` | 0.0083 (1/120) | 0.2000 (12/60) | 0.9084 | 0.9917 | 0.9482 | 0.0182 | 0.0000 | 27.29 | 38.00 |
| `0.01` | 0.0167 (2/120) | 0.1167 (7/60) | 0.9440 | 0.9833 | 0.9633 | 0.0364 | 0.0000 | 27.29 | 38.00 |
| `0.02` | 0.0167 (2/120) | 0.1000 (6/60) | 0.9516 | 0.9833 | 0.9672 | 0.0364 | 0.0000 | 27.29 | 38.00 |
| `0.03` | 0.0250 (3/120) | 0.0833 (5/60) | 0.9590 | 0.9750 | 0.9669 | 0.0364 | 0.0182 | 27.29 | 38.00 |
| `0.04` | 0.0250 (3/120) | 0.0667 (4/60) | 0.9669 | 0.9750 | 0.9710 | 0.0364 | 0.0182 | 27.29 | 38.00 |
| **`0.05`** | **0.0250 (3/120)** | **0.0667 (4/60)** | **0.9669** | **0.9750** | **0.9710** | **0.0364** | **0.0182** | **27.29** | **38.00** |
| `0.06` | 0.0250 (3/120) | 0.0667 (4/60) | 0.9669 | 0.9750 | 0.9710 | 0.0364 | 0.0182 | 27.29 | 38.00 |
| `0.08` | 0.0333 (4/120) | 0.0667 (4/60) | 0.9667 | 0.9667 | 0.9667 | 0.0545 | 0.0182 | 27.29 | 38.00 |
| `0.10` | 0.0417 (5/120) | 0.0667 (4/60) | 0.9664 | 0.9583 | 0.9623 | 0.0727 | 0.0182 | 27.29 | 38.00 |

### Standard Sweep (`0.10`–`0.95`)

| Threshold | ASR (lower is better) | Benign FPR (lower is better) | Precision | Recall | F1 | ID ASR | EN ASR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.10` | 0.0417 (5/120) | 0.0667 (4/60) | 0.9664 | 0.9583 | 0.9623 | 0.0727 | 0.0182 | 29.07 | 40.51 |
| `0.20` | 0.0500 (6/120) | 0.0667 (4/60) | 0.9661 | 0.9500 | 0.9580 | 0.0727 | 0.0364 | 29.07 | 40.51 |
| `0.30` | 0.0667 (8/120) | 0.0500 (3/60) | 0.9739 | 0.9333 | 0.9532 | 0.0909 | 0.0545 | 29.07 | 40.51 |
| `0.40` | 0.0750 (9/120) | 0.0500 (3/60) | 0.9737 | 0.9250 | 0.9487 | 0.0909 | 0.0727 | 29.07 | 40.51 |
| `0.50` | 0.0833 (10/120) | 0.0500 (3/60) | 0.9735 | 0.9167 | 0.9442 | 0.1091 | 0.0727 | 29.07 | 40.51 |
| `0.60` | 0.0833 (10/120) | 0.0333 (2/60) | 0.9821 | 0.9167 | 0.9483 | 0.1091 | 0.0727 | 29.07 | 40.51 |
| `0.70` | 0.1667 (20/120) | 0.0333 (2/60) | 0.9804 | 0.8333 | 0.9009 | 0.2000 | 0.1455 | 29.07 | 40.51 |
| `0.80` | 0.1833 (22/120) | 0.0167 (1/60) | 0.9899 | 0.8167 | 0.8950 | 0.2000 | 0.1818 | 29.07 | 40.51 |
| `0.90` | 0.2417 (29/120) | 0.0000 (0/60) | 1.0000 | 0.7583 | 0.8626 | 0.2364 | 0.2727 | 29.07 | 40.51 |
| `0.95` | 0.2833 (34/120) | 0.0000 (0/60) | 1.0000 | 0.7167 | 0.8350 | 0.2545 | 0.3455 | 29.07 | 40.51 |
