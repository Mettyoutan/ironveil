# Track B.2: Fine-Tuned Multilingual `mDeBERTa-v3-base` Layer 2 NER Evaluation (ONNX INT8)

Local CPU evaluation of IronVeil's Track B.2 fine-tuned multilingual `mDeBERTa-v3-base` **Personal Data** (`PERSON` / `ADDRESS`) BIO token-classification model (`Metiutan/ironveil-mdeberta-v3-ner-v2`, MIT, `onnx/model.onnx` opset 14 full dynamic `QUInt8`, `322.17 MB`, HF revision `a65e6bece8e66529587c3b94a297c90b1bebbe0f`), run via `scripts/benchmark_v1.py --backend token_classification` (`onnxruntime`, `CPUExecutionProvider`, `--postprocess`) against the two frozen Indonesian evaluation datasets:
- `benchmarks/datasets/v2_indonesian_synthetic.jsonl` (`140` samples, `35` hard-negatives)
- `benchmarks/datasets/v2_indonesian_holdout.jsonl` (`72` unseen samples, `24` hard-negatives)

Both datasets are strictly unmodified and verified zero-leakage against the training and validation splits (`438` frozen benchmark texts checked). Layer 1 deterministic precedence (`Secret > Deterministic > Neural NER`) and Layer 2 post-processing guardrails remain unchanged.

---

## Go / No-Go Decision & Recommendation

**Decision: CONDITIONAL GO at `threshold = 0.50` (`postprocess=True`) — 5/5 Milestone 4 exit criteria PASS on the unseen Holdout dataset (`1.0000` `PERSON` Char Recall, `0.9197` `ADDRESS` Char Recall, `0.0000` Hard-Negative FPR, `70.86–75.05 ms` CPU `p95`), and 4/5 PASS on Dataset v2 Synthetic (`0.8821` `ADDRESS` Char Recall, `0.0857` Hard-Negative FPR, `117.05–128.75 ms` CPU `p95`), with a `-0.0142` gap on Synthetic `PERSON` Char Recall (`0.9758` vs `>= 0.99`).**

| Milestone 4 Exit Criterion | Target | V1 FP32 GLiNER (`0.50`, same-host) | Track B.1 INT8 GLiNER (`0.10`) | Track B.2 `mDeBERTa-v3` INT8 (`0.50`) | Track B.2 `mDeBERTa-v3` INT8 (`0.55`) | Status (`t = 0.50`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `PERSON` Char Recall (v2 / Holdout) | `>= 0.99` | `1.0000` / `1.0000` | `0.4707` / `0.6331` | `0.9758` / **`1.0000`** | `0.9758` / **`1.0000`** | **PASS** (Holdout) / **NEAR-PASS** (v2, `-0.0142`) |
| `ADDRESS` Char Recall (v2 / Holdout) | `>= 0.85` | `0.9674` / `0.9255` | `0.3004` / `0.1766` | **`0.8821`** / **`0.9197`** | **`0.8897`** / **`0.8619`** | **PASS** (both) |
| Hard-Negative FPR (v2 / Holdout) | `<= 0.10` | `0.0000` / `0.0417` | `0.0571` / `0.1250` | **`0.0857`** (3/35) / **`0.0000`** (0/24) | **`0.0571`** (2/35) / **`0.0000`** (0/24) | **PASS** (both) |
| Layer 1 F1 / Hard-Neg FPR (both) | `1.0000` / `0.0000` | `1.0000` / `0.0000` | `1.0000` / `0.0000` | **`1.0000` / `0.0000`** | **`1.0000` / `0.0000`** | **PASS** (both) |
| Local CPU Latency `p95` (v2 / Holdout) | `<= 150 ms` | `292.36 ms` / `179.65 ms` | `46.04–194.24 ms` / `50.11 ms` | **`117.05–128.75 ms`** / **`70.86–75.05 ms`** | **`115.09 ms`** / **`89.08 ms`** | **PASS** (both) |
| ONNX Artifact Size | — | `1103.52 MB` | `332.95 MB` | **`322.17 MB`** (`-70.8%`) | **`322.17 MB`** (`-70.8%`) | **PASS** |

### Key Conclusions

1. **Full dynamic `QUInt8` quantization hits both footprint and CPU latency targets:** Removing the `MatMul`/`Gemm`-only restriction quantized the SentencePiece `Gather` embedding table alongside linear weights, shrinking `onnx/model.onnx` from `873.68 MB` (Iteration 1) to **`322.17 MB`** (`-70.8%` vs V1 FP32 GLiNER's `1103.52 MB`) and cutting CPU `p95` latency by **2.3–2.4×** vs V1 FP32 (`128.75 ms` vs `292.36 ms` on v2; `75.05 ms` vs `179.65 ms` on Holdout).
2. **Unseen Holdout passes all 5 exit criteria with zero Hard-Negative FPs:** On `v2_indonesian_holdout.jsonl`, Track B.2 achieves `1.0000` `PERSON` Char Recall (`357/357` chars), `0.9197` `ADDRESS` Char Recall (`1099/1195` chars), `0.0000` Hard-Negative FPR (`0/24`, improving on V1 FP32's `1/24`), and `0.9755` overall Char Micro F1 (`0.9921` Char Macro F1).
3. **BIO decoder fixes recovered `+11.6%` to `+17.8%` `ADDRESS` Char Recall with zero retraining:** Token-level diagnostics on the Iteration 2 checkpoint uncovered two decoder bugs in `src/ironveil/privacy/ner_token_onnx.py`:
   - `_has_word_boundaries()` was dropping entire multi-word `ADDRESS` spans (`14–19` high-confidence `I-ADDRESS` tokens) whenever a single edge subword was tagged `O` (e.g., `Peru|mahan`, `Beka|si`, `Pakubu|won|o`). Snapping multi-word spans to enclosing alphanumeric word boundaries while still dropping single-word mid-word fragments lifted `ADDRESS` Char Recall from `0.7116` → `0.8821` (v2) and `0.8033` → `0.9197` (Holdout) with zero increase in Hard-Negative FPR.
   - SentencePiece standalone whitespace tokens `(' ', 'O')` were splitting contiguous `B-PERSON` + `I-PERSON` and `I-ADDRESS` spans into separate fragments. Bridging pure-whitespace tokens when followed by `I-<same_entity>` lifted exact-match Micro F1 from `0.7814` → `0.8571` (v2) and `0.8267` → `0.8609` (Holdout), and Holdout `PERSON` Char Recall from `0.9972` → `1.0000`.
4. **Remaining `-0.0142` `PERSON` Char Recall gap on Dataset v2 Synthetic (`21 / 869` chars):** All `21` missed characters come from three all-lowercase names (`rina kusumawati`, `bayu aji saputra`, `andi wijaya`), where the other part of each name (`kusumawati`, `saputra`, `andi`) is still detected and masked (zero full-name leaks). `threshold = 0.50` is recommended over `0.55` to preserve the `+5.8%` higher Holdout `ADDRESS` Char Recall margin (`0.9197` vs `0.8619`) while keeping `NER_ONNX_THRESHOLD=0.50` consistent with existing defaults.

---

## Model Artifact & Training Provenance

| Field | Value |
| :--- | :--- |
| **Hugging Face Repository** | `Metiutan/ironveil-mdeberta-v3-ner-v2` (revision `a65e6bece8e66529587c3b94a297c90b1bebbe0f`) |
| **License** | MIT |
| **Base Backbone** | `microsoft/mdeberta-v3-base` |
| **Training Dataset** | Leak-checked hybrid corpus (`1,997` synthetic train + public Indonesian NER splits / `270` synthetic val; `0` leakage violations against `438` frozen benchmark texts) with ~23% lowercase augmentation, balanced `Apartemen`/`Apt.`/`Perum`/`Perumahan`/`Cluster`/`Gang` address templates + trailing city/postal suffixes, and disjoint synthetic eponymous-institution hard-negatives |
| **Training Hardware** | Google Colab L4 GPU (`training/ner/colab_t4_train.ipynb`) |
| **Exported ONNX Artifact** | `onnx/model.onnx` (`322.17 MB`, opset 14, full dynamic `QUInt8` via `onnxruntime.quantization.quantize_dynamic`), root `config.json` (`id2label: {"0": "O", "1": "B-PERSON", "2": "I-PERSON", "3": "B-ADDRESS", "4": "I-ADDRESS"}`), root SentencePiece tokenizer files |
| **Local Eval Host** | Windows 11, CPU (`onnxruntime`, `CPUExecutionProvider`) |

---

## Reproducibility Commands

```bash
# 1. Multi-threshold sweep on Dataset v2 Synthetic (140 samples, 35 hard-negatives)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.7,0.8,0.9" \
  --warmup 2

# 2. Multi-threshold sweep on unseen Holdout (72 samples, 24 hard-negatives)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --postprocess \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.55,0.6,0.7,0.8,0.9" \
  --warmup 2

# 3. Single-threshold Layer 1 vs Layer 1 + Layer 2 verification at t=0.50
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
```

---

## Multi-Threshold Sweep Results (`postprocess=True`)

### Dataset v2 Synthetic (`v2_indonesian_synthetic.jsonl`, `140` samples)

| Threshold | Micro P | Micro R | Micro F1 | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro F1 | PERSON Char R | ADDRESS Char R | Hard-Neg FPR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.10` | 0.8245 | 0.8708 | 0.8470 | 0.9142 | 0.9801 | 0.9423 | 0.9608 | 0.9826 | 0.9758 | 0.8791 | 0.1143 (4/35) | 36.69 | 69.90 |
| `0.20` | 0.8245 | 0.8708 | 0.8470 | 0.9142 | 0.9801 | 0.9423 | 0.9608 | 0.9826 | 0.9758 | 0.8791 | 0.1143 (4/35) | 56.14 | 109.13 |
| `0.30` | 0.8245 | 0.8708 | 0.8470 | 0.9142 | 0.9801 | 0.9423 | 0.9608 | 0.9826 | 0.9758 | 0.8791 | 0.1143 (4/35) | 45.05 | 118.09 |
| `0.40` | 0.8245 | 0.8708 | 0.8470 | 0.9142 | 0.9801 | 0.9423 | 0.9608 | 0.9826 | 0.9758 | 0.8791 | 0.1143 (4/35) | 51.86 | 116.33 |
| **`0.50`** | **0.8387** | **0.8764** | **0.8571** | **0.9197** | **0.9810** | **0.9436** | **0.9619** | **0.9831** | **0.9758** | **0.8821** | **0.0857 (3/35)** | **50.17** | **117.05** |
| `0.55` | 0.8478 | 0.8764 | 0.8619 | 0.9216 | 0.9820 | 0.9469 | 0.9641 | 0.9840 | 0.9758 | 0.8897 | 0.0571 (2/35) | 53.41 | 115.09 |
| `0.60` | 0.8678 | 0.8483 | 0.8580 | 0.9129 | 0.9806 | 0.8696 | 0.9218 | 0.9682 | 0.9643 | 0.7187 | 0.0571 (2/35) | 51.15 | 4790.02* |
| `0.70` | 0.9068 | 0.8202 | 0.8614 | 0.9042 | 0.9854 | 0.7896 | 0.8767 | 0.9503 | 0.9597 | 0.5386 | 0.0000 (0/35) | 39.10 | 71.46 |
| `0.80` | 0.9510 | 0.7640 | 0.8474 | 0.8819 | 0.9932 | 0.6724 | 0.8019 | 0.9136 | 0.8884 | 0.3029 | 0.0000 (0/35) | 35.28 | 68.70 |
| `0.90` | 0.9919 | 0.6854 | 0.8106 | 0.8408 | 0.9979 | 0.5321 | 0.6941 | 0.8478 | 0.7733 | 0.0336 | 0.0000 (0/35) | 34.07 | 65.31 |

> \*Single transient host OS/CPU scheduling stall during the `0.60` sweep iteration; adjacent passes (`0.55`, `0.70`) measured `p95 = 71.46–115.09 ms`.

### Unseen Indonesian Holdout (`v2_indonesian_holdout.jsonl`, `72` samples)

| Threshold | Micro P | Micro R | Micro F1 | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro F1 | PERSON Char R | ADDRESS Char R | Hard-Neg FPR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.10` | 0.8442 | 0.8667 | 0.8553 | 0.9238 | 0.9930 | 0.9569 | 0.9746 | 0.9913 | 1.0000 | 0.9197 | 0.0000 (0/24) | 37.07 | 67.57 |
| `0.20` | 0.8442 | 0.8667 | 0.8553 | 0.9238 | 0.9930 | 0.9569 | 0.9746 | 0.9913 | 1.0000 | 0.9197 | 0.0000 (0/24) | 36.81 | 60.34 |
| `0.30` | 0.8442 | 0.8667 | 0.8553 | 0.9238 | 0.9930 | 0.9569 | 0.9746 | 0.9913 | 1.0000 | 0.9197 | 0.0000 (0/24) | 35.48 | 55.20 |
| `0.40` | 0.8442 | 0.8667 | 0.8553 | 0.9238 | 0.9930 | 0.9569 | 0.9746 | 0.9913 | 1.0000 | 0.9197 | 0.0000 (0/24) | 34.87 | 63.52 |
| **`0.50`** | **0.8553** | **0.8667** | **0.8609** | **0.9266** | **0.9949** | **0.9569** | **0.9755** | **0.9921** | **1.0000** | **0.9197** | **0.0000 (0/24)** | **35.95** | **70.86** |
| `0.55` | 0.9041 | 0.8800 | 0.8919 | 0.9407 | 0.9947 | 0.9260 | 0.9591 | 0.9875 | 1.0000 | 0.8619 | 0.0000 (0/24) | 51.03 | 89.08 |
| `0.60` | 0.9167 | 0.8800 | 0.8980 | 0.9433 | 0.9946 | 0.9058 | 0.9481 | 0.9843 | 1.0000 | 0.8243 | 0.0000 (0/24) | 50.51 | 91.16 |
| `0.70` | 0.9403 | 0.8400 | 0.8873 | 0.9342 | 0.9967 | 0.8205 | 0.9001 | 0.9688 | 0.9636 | 0.6762 | 0.0000 (0/24) | 59.42 | 102.94 |
| `0.80` | 0.9508 | 0.7733 | 0.8529 | 0.9054 | 0.9967 | 0.6761 | 0.8057 | 0.9352 | 0.9300 | 0.4167 | 0.0000 (0/24) | 54.75 | 97.97 |
| `0.90` | 1.0000 | 0.6800 | 0.8095 | 0.8747 | 1.0000 | 0.5262 | 0.6896 | 0.8799 | 0.6807 | 0.2117 | 0.0000 (0/24) | 51.15 | 92.73 |

---

## Per-Entity Breakdown (`layer1+layer2` at `threshold = 0.50`, `postprocess=True`)

### Dataset v2 Synthetic (`p50 = 49.21 ms`, `p95 = 128.75 ms`, `Hard-Neg FPR = 0.0857 [3/35]`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 23 | 14 | 18 | 0.6216 | 0.5610 | 0.5897 | 1759 | 8 | 235 | 0.9955 | 0.8821 | 0.9354 |
| `NIK` | 17 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 272 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 11 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 200 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 148 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 56 | 16 | 4 | 0.7778 | 0.9333 | 0.8485 | 848 | 75 | 21 | 0.9187 | 0.9758 | 0.9464 |
| `PHONE` | 25 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 357 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 16 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 699 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

### Unseen Indonesian Holdout (`p50 = 41.21 ms`, `p95 = 75.05 ms`, `Hard-Neg FPR = 0.0000 [0/24]`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 11 | 9 | 9 | 0.5500 | 0.5500 | 0.5500 | 1099 | 2 | 96 | 0.9982 | 0.9197 | 0.9573 |
| `NIK` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 128 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 70 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 76 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 22 | 2 | 1 | 0.9167 | 0.9565 | 0.9362 | 357 | 9 | 0 | 0.9754 | 1.0000 | 0.9876 |
| `PHONE` | 9 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 128 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 275 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
