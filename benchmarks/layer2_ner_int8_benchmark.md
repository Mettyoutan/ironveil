# Layer 2 Neural NER — Measure-First ONNX INT8 Quantization & CPU Benchmark (Track B.1)

Empirical CPU benchmark and accuracy audit of dynamic INT8 quantization on **IronVeil**'s Layer 2 GLiNER ONNX model (`onnx-community/gliner_multi-v2.1`, `gliner 0.2.31`, `onnxruntime 1.32.0`) across the frozen **Dataset v2** (`140` samples, `35` hard-negatives) and **unseen Indonesian holdout dataset** (`72` samples, `24` hard-negatives).

All benchmarks run through the existing `NeuralNerDetector` (`GlinerOnnxDetector`) boundary without altering Layer 1 deterministic precedence (`Secret > Deterministic > Neural NER`) or Layer 2 post-processing guardrails (`--postprocess`).

---

## Go / No-Go Decision

**Decision: NO-GO on dynamic INT8 GLiNER ONNX — PROCEED to Track B.2 (Conditional Multilingual `mDeBERTa-v3-base` Token-Classification NER Fine-Tuning + ONNX INT8 Export).**

1. **Latency target is met by INT8, missed by FP32:** Dynamic INT8 quantization shrinks model weights by `69.8%` (`1103.52 MB` → `332.95 MB`) and cuts CPU inference latency well below the `p95 <= 150 ms` target (`p50 = 23.6–38.0 ms`, `p95 = 38.6–90.1 ms` on uncontested CPU, vs. `~491 ms/sample` historical FP32 baseline and `179.7–292.4 ms` p95 same-machine FP32).
2. **Severe Personal Data recall collapse under dynamic INT8:** At the calibrated FP32 threshold (`0.50`), both locally quantized INT8 (`quantize_dynamic`, `QInt8`) and upstream `onnx-community/gliner_multi-v2.1` (`onnx/model_int8.onnx`) collapse to **`0.0000` `PERSON` Character Recall** and **`0.0000` `ADDRESS` Character Recall** (100% Layer 2 **Personal Data** leakage).
3. **Threshold re-calibration cannot recover accuracy:** Dynamic INT8 compresses GLiNER's DeBERTa-v3 + BiLSTM + span-scorer sigmoid scores dramatically downward (e.g., `"Budi Santoso"` drops from `0.9642` in FP32 to `0.3268` in local INT8 / `0.3517` in upstream INT8). Even after sweeping `0.05`–`0.50`:
   - At the best FPR-bounded operating point (`threshold=0.10`, local INT8), `PERSON Char R` is only `0.4707` (v2) / `0.6331` (holdout) and `ADDRESS Char R` is only `0.3004` (v2) / `0.1766` (holdout), while Holdout Hard-Neg FPR already breaches `<= 0.10` (`0.1250`, `3/24`).
   - Even at `threshold=0.05` (with Hard-Neg FPR blowing up to `0.2000` v2 / `0.3333` holdout), `PERSON Char R` caps at `0.7112` / `0.7955` and `ADDRESS Char R` caps at `0.4223` / `0.4678`.
4. **Interim production default:** Retain V1 FP32 GLiNER (`onnx/model.onnx`, `threshold=0.50`, `postprocess=True`) until Track B.2 delivers a quantized token-classification model that passes both the accuracy and `p95 <= 150 ms` CPU latency exit criteria.
5. **Layer 1 zero-regression verified:** All 5 Layer 1 **Sensitive Entity** types (`NIK`, `NPWP`, `PHONE`, `PAYMENT_CARD`, `SECRET`) remain at `1.0000` F1 and `0.0000` Hard-Neg FPR across every run on both datasets.

### Milestone 4 Exit-Criteria Verification (`postprocess=True`)

| Exit Criterion | Target | V1 FP32 (`0.50`, same-host) | Local INT8 (`0.50`) | Local INT8 (`0.10`, recalibrated) | INT8 Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PERSON` Char Recall (v2 / Holdout) | `>= 0.99` | `1.0000` / `1.0000` | `0.0000` / `0.0000` | `0.4707` / `0.6331` | **FAIL** |
| `ADDRESS` Char Recall (v2 / Holdout) | `>= 0.85` | `0.9674` / `0.9255` | `0.0000` / `0.0000` | `0.3004` / `0.1766` | **FAIL** |
| Hard-Negative FPR (v2 / Holdout) | `<= 0.10` | `0.0000` / `0.0417` | `0.0000` / `0.0000` | `0.0571` / `0.1250` | **FAIL** (Holdout @ `0.10`) |
| Layer 1 F1 / Hard-Neg FPR (both) | `1.0000` / `0.0000` | `1.0000` / `0.0000` | `1.0000` / `0.0000` | `1.0000` / `0.0000` | **PASS** |
| CPU Latency p95 (v2 / Holdout) | `<= 150 ms` | `292.36 ms` / `179.65 ms` | `66.36 ms` / `90.08 ms` | `194.24 ms`* / `50.11 ms` | **PASS** (clean) / jitter on `0.10` v2 CLI |

> \*Clean single-pass sweep latency for `local_int8` measured `p50 = 23.63 ms / p95 = 46.04 ms` on v2 and `p50 = 25.24 ms / p95 = 38.62 ms` on Holdout; the `194.24 ms` p95 spike in the `t=0.10` CLI run reflects transient host CPU thermal/scheduling jitter.

---

## Environment & Model Artifacts

- **Host CPU:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores), Windows 11, CPU execution provider (`onnxruntime 1.32.0`, `gliner 0.2.31`).
- **Source FP32 model:** `onnx-community/gliner_multi-v2.1` (`onnx/model.onnx`, `1103.52 MB`).
- **Locally generated INT8 model:** Produced via `scripts/quantize_ner_onnx.py` (`onnxruntime.quantization.quantize_dynamic`, `QuantType.QInt8`) into a local non-Git output directory (`onnx/model_int8.onnx`, `332.95 MB`, `-69.8%`).
- **Upstream INT8 cross-check:** `onnx-community/gliner_multi-v2.1` (`onnx/model_int8.onnx`, `332.95 MB`), verified to exhibit the same score compression and recall collapse.
- **Frozen datasets (strictly unmodified):**
  - `benchmarks/datasets/v2_indonesian_synthetic.jsonl` (`140` samples, `35` hard-negatives)
  - `benchmarks/datasets/v2_indonesian_holdout.jsonl` (`72` samples, `24` hard-negatives)

---

## Reproduction Commands

```bash
# 1. Generate local dynamic INT8 quantized GLiNER ONNX model outside Git
uv run --extra ner --with onnx python scripts/quantize_ner_onnx.py \
  --local-files-only \
  --output-dir /tmp/ironveil-gliner-int8

# 2. Benchmark local INT8 at default threshold (0.50) on Dataset v2 and Holdout
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --threshold 0.5 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --threshold 0.5 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx --warmup 2

# 3. Benchmark local INT8 at recalibrated threshold (0.10) on Dataset v2 and Holdout
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --threshold 0.10 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --threshold 0.10 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx --warmup 2

# 4. Same-machine V1 FP32 baseline comparison (threshold 0.50)
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --threshold 0.5 --postprocess \
  --onnx-model-file onnx/model.onnx --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --threshold 0.5 --postprocess \
  --onnx-model-file onnx/model.onnx --warmup 2

# 5. INT8 threshold sweep (0.05–0.50) and upstream INT8 cross-check
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode layer1+layer2 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --thresholds "0.05,0.08,0.10,0.12,0.15,0.18,0.20,0.25,0.30,0.40,0.50" --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode layer1+layer2 --postprocess \
  --model-path /tmp/ironveil-gliner-int8 \
  --onnx-model-file onnx/model_int8.onnx \
  --thresholds "0.05,0.08,0.10,0.12,0.15,0.18,0.20,0.25,0.30,0.40,0.50" --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --threshold 0.10 --postprocess \
  --onnx-model-file onnx/model_int8.onnx --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --threshold 0.10 --postprocess \
  --onnx-model-file onnx/model_int8.onnx --warmup 2
```

---

## Side-by-Side Comparison: V1 FP32 Baseline vs. INT8 GLiNER

### Dataset v2 (`v2_indonesian_synthetic.jsonl`, `140` samples, `35` hard-negatives)

| Variant | Threshold | `PERSON` Char R | `ADDRESS` Char R | Char Micro F1 | Char Macro F1 | Hard-Neg FPR | Layer 1 F1 / FPR | CPU p50 (ms) | CPU p95 (ms) | CPU Mean (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| V1 FP32 Historical Baseline (`layer2_guardrails_calibration_v2.md`) | `0.50` | `1.0000` (`869/869`) | `0.9674` (`1929/1994`) | `0.9821` | `0.9900` | `0.0000` (`0/35`) | `1.0000` / `0.0000` | `518.93` | `863.83` | `560.60`† |
| V1 FP32 Same-Host (`onnx/model.onnx`) | `0.50` | `1.0000` (`869/869`) | `0.9674` (`1929/1994`) | `0.9821` | `0.9900` | `0.0000` (`0/35`) | `1.0000` / `0.0000` | `106.13` | `292.36` | `130.75` |
| **Local INT8 (`onnx/model_int8.onnx`)** | `0.50` | `0.0000` (`0/869`) | `0.0000` (`0/1994`) | `0.5393` | `0.7143` | `0.0000` (`0/35`) | `1.0000` / `0.0000` | `31.91` | `66.36` | `36.90` |
| **Local INT8 (`onnx/model_int8.onnx`)** | `0.10` | `0.4707` (`409/869`) | `0.3004` (`599/1994`) | `0.7294` | `0.8629` | `0.0571` (`2/35`) | `1.0000` / `0.0000` | `101.14` (`23.63`*) | `194.24` (`46.04`*) | `106.12` (`27.67`*) |

### Unseen Indonesian Holdout (`v2_indonesian_holdout.jsonl`, `72` samples, `24` hard-negatives)

| Variant | Threshold | `PERSON` Char R | `ADDRESS` Char R | Char Micro F1 | Char Macro F1 | Hard-Neg FPR | Layer 1 F1 / FPR | CPU p50 (ms) | CPU p95 (ms) | CPU Mean (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| V1 FP32 Historical Baseline (`layer2_guardrails_calibration_v2.md`) | `0.50` | `1.0000` (`357/357`) | `0.9255` (`1106/1195`) | `0.9588` | `0.9777` | `0.0417` (`1/24`) | `1.0000` / `0.0000` | `507.37` | `730.55` | `530.80` |
| V1 FP32 Same-Host (`onnx/model.onnx`) | `0.50` | `1.0000` (`357/357`) | `0.9255` (`1106/1195`) | `0.9588` | `0.9777` | `0.0417` (`1/24`) | `1.0000` / `0.0000` | `119.53` | `179.65` | `122.76` |
| **Local INT8 (`onnx/model_int8.onnx`)** | `0.50` | `0.0000` (`0/357`) | `0.0000` (`0/1195`) | `0.4659` | `0.7143` | `0.0000` (`0/24`) | `1.0000` / `0.0000` | `38.03` | `90.08` | `45.25` |
| **Local INT8 (`onnx/model_int8.onnx`)** | `0.10` | `0.6331` (`226/357`) | `0.1766` (`211/1195`) | `0.6541` | `0.8571` | `0.1250` (`3/24`) | `1.0000` / `0.0000` | `33.93` (`25.24`*) | `50.11` (`38.62`*) | `35.74` (`26.96`*) |

> \*Values in parentheses show the clean single-pass sweep latency for `local_int8` (`p50 = 23.63 ms / p95 = 46.04 ms` on v2; `p50 = 25.24 ms / p95 = 38.62 ms` on Holdout).
>
> †`560.60 ms` is the v2 `--postprocess` end-to-end mean recorded in `benchmarks/layer2_guardrails_calibration_v2.md`; the `~491 ms/sample` figure cited in Issue #37 is the historical sweep-pass average noted in the same report (`~400–580 ms` p50 depending on host thermal/load state).

---

## Diagnostic Evidence: Score Compression & Threshold Sweep (`0.05`–`0.50`)

### Single-Sample Score Comparison (`threshold=0.05`, `--no-postprocess`)

Input: `"Nasabah bernama Budi Santoso tinggal di Jl. Sudirman No. 45, Jakarta Selatan."`

| Span | Entity | FP32 (`model.onnx`) | Local INT8 (`QInt8`) | Upstream INT8 (`model_int8.onnx`) | Upstream UINT8 (`model_uint8.onnx`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Budi Santoso` | `PERSON` | `0.9642` | `0.3268` | `0.3517` | `0.2946` |
| `Jl. Sudirman No. 45` | `ADDRESS` | `0.9694` | `0.1835` | `0.2833` | `0.2479` |
| `Jakarta Selatan` | `ADDRESS` | `0.8512` | `0.2546` | `0.3508` | `0.3294` |
| `Nasabah` (hard-neg role) | `PERSON` | `0.6564` | `0.1026` | `0.0974` | `0.0831` |

All three quantized variants (`QInt8` local, `model_int8.onnx` upstream, `model_uint8.onnx` upstream) exhibit severe logit/probability compression, confirming this is an intrinsic sensitivity of zero-shot GLiNER's DeBERTa-v3 + BiLSTM + span-projection head to post-training dynamic quantization.

### Local INT8 Threshold Sweep (`postprocess=True`)

#### Dataset v2 (`140` samples, `p50 = 23.63 ms`, `p95 = 46.04 ms`, `mean = 27.67 ms`)

| Threshold | `PERSON` Char R | `ADDRESS` Char R | Hard-Neg FPR | Char Micro F1 |
| ---: | ---: | ---: | ---: | ---: |
| `0.05` | `0.7112` | `0.4223` | `0.2000` (`7/35`) | `0.7812` |
| `0.08` | `0.5547` | `0.3325` | `0.1143` (`4/35`) | `0.7452` |
| `0.10` | `0.4707` | `0.3004` | `0.0571` (`2/35`) | `0.7294` |
| `0.12` | `0.4430` | `0.2106` | `0.0571` (`2/35`) | `0.6980` |
| `0.15` | `0.3418` | `0.0617` | `0.0286` (`1/35`) | `0.6267` |
| `0.20` | `0.2417` | `0.0065` | `0.0000` (`0/35`) | `0.5885` |
| `0.30` | `0.1220` | `0.0000` | `0.0000` (`0/35`) | `0.5631` |
| `0.50` | `0.0000` | `0.0000` | `0.0000` (`0/35`) | `0.5393` |

#### Unseen Holdout (`72` samples, `p50 = 25.24 ms`, `p95 = 38.62 ms`, `mean = 26.96 ms`)

| Threshold | `PERSON` Char R | `ADDRESS` Char R | Hard-Neg FPR | Char Micro F1 |
| ---: | ---: | ---: | ---: | ---: |
| `0.05` | `0.7955` | `0.4678` | `0.3333` (`8/24`) | `0.7634` |
| `0.08` | `0.6331` | `0.2837` | `0.1667` (`4/24`) | `0.6944` |
| `0.10` | `0.6331` | `0.1766` | `0.1250` (`3/24`) | `0.6541` |
| `0.12` | `0.5742` | `0.0117` | `0.0833` (`2/24`) | `0.5628` |
| `0.15` | `0.2857` | `0.0000` | `0.0417` (`1/24`) | `0.5142` |
| `0.20` | `0.2325` | `0.0000` | `0.0000` (`0/24`) | `0.5067` |
| `0.30` | `0.0420` | `0.0000` | `0.0000` (`0/24`) | `0.4732` |
| `0.50` | `0.0000` | `0.0000` | `0.0000` (`0/24`) | `0.4659` |

### Upstream `onnx-community/gliner_multi-v2.1` (`onnx/model_int8.onnx`) Cross-Check

- **Dataset v2 (`p50 = 29.65 ms`, `p95 = 65.57 ms`, `mean = 34.92 ms`):**
  - `t=0.50`: `PERSON Char R = 0.0000`, `ADDRESS Char R = 0.0000`, `Hard-Neg FPR = 0.0000 (0/35)`.
  - `t=0.10`: `PERSON Char R = 0.4511`, `ADDRESS Char R = 0.2608`, `Hard-Neg FPR = 0.0286 (1/35)`.
  - `t=0.05`: `PERSON Char R = 0.6928`, `ADDRESS Char R = 0.5286`, `Hard-Neg FPR = 0.2571 (9/35)`.
- **Unseen Holdout (`p50 = 33.01 ms`, `p95 = 51.90 ms`, `mean = 35.08 ms`):**
  - `t=0.50`: `PERSON Char R = 0.0000`, `ADDRESS Char R = 0.0000`, `Hard-Neg FPR = 0.0000 (0/24)`.
  - `t=0.10`: `PERSON Char R = 0.5770`, `ADDRESS Char R = 0.2025`, `Hard-Neg FPR = 0.0417 (1/24)`.
  - `t=0.05`: `PERSON Char R = 0.7843`, `ADDRESS Char R = 0.3531`, `Hard-Neg FPR = 0.2083 (5/24)`.

---

## Next Step: Track B.2 Trigger

Because **both** criteria cannot be satisfied simultaneously by GLiNER ONNX (FP32 passes accuracy but fails `p95 <= 150 ms` CPU latency; dynamic INT8 passes `p95 <= 150 ms` but suffers severe **Personal Data** recall collapse), **Track B.2 is officially triggered**:

- Fine-tune a dedicated multilingual `mDeBERTa-v3-base` token-classification NER model for Indonesian + English `PERSON` and `ADDRESS` spans on Colab T4 (sharing the same encoder ecosystem as Track A).
- Export to ONNX INT8, verify all Milestone 4 exit criteria (`PERSON Char R >= 0.99`, `ADDRESS Char R >= 0.85`, `Hard-Neg FPR <= 0.10`, `Layer 1 = 1.0000 / 0.0000`, `p95 <= 150 ms`) on both frozen datasets, and wire it behind the existing `NeuralNerDetector` protocol.
