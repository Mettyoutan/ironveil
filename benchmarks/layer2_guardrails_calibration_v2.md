# Layer 2 Neural NER Post-Processing Guardrails & Holdout Calibration (v2)

Empirical before-vs-after A/B evaluation and `0.20`–`0.80` confidence threshold re-calibration of **IronVeil**'s Layer 2 GLiNER ONNX post-processing guardrails (`onnx-community/gliner_multi-v2.1`, `gliner 0.2.31`, `onnxruntime 1.32.0`) across **Dataset v2** (`140` samples, `35` hard-negatives) and the **unseen Indonesian holdout dataset** (`72` samples, `24` hard-negatives).

The pre-guardrails baseline report is preserved at [`benchmarks/layer2_threshold_calibration_v2.md`](layer2_threshold_calibration_v2.md).

---

## Calibration Decision

**Decision: Re-confirm and retain `0.5` (`NER_ONNX_THRESHOLD=0.50`) as the default Layer 2 confidence threshold.**

Under IronVeil's safety-first policy (zero **Personal Data** leakage to any **Upstream Provider** with `Hard-Neg FPR <= 0.10`):

1. **All exit criteria pass on both Dataset v2 and Holdout at `0.50`:**
   - `PERSON Char R`: `1.0000` on Dataset v2 (`869/869`) and `1.0000` on Holdout (`357/357`).
   - `ADDRESS Char R`: `0.9674` on Dataset v2 (`+30.3` pp over `0.6640`) and `0.9255` on Holdout (`+32.6` pp over `0.5992`), with `1.0000` `ADDRESS Char P` on both datasets.
   - `Hard-Neg FPR`: `0.0000 (0/35)` on Dataset v2 (down from `34.29%`, `12/35`) and `0.0417 (1/24)` on Holdout (down from `54.17%`, `13/24`).
   - Layer 1 deterministic **Personal Data** & **Secret** detection: `1.0000` F1 on all 5 Layer 1 entity types and `0.0000` Hard-Neg FPR on both datasets (zero regression).
   - Isolated post-processing overhead: `0.13 ms` p95 on Dataset v2 and `0.14 ms` p95 on Holdout (well below `< 2 ms` p95).
2. **Peak overall character-level F1 on Dataset v2:** `0.50` achieves the highest `Char Micro F1` (`0.9821`) and `Char Macro F1` (`0.9900`) across the entire `0.20`–`0.80` sweep on Dataset v2.
3. **No other threshold strictly outperforms `0.50` across both datasets:**
   - Lowering to `0.40` or `0.45` raises Holdout `ADDRESS Char R` (`0.9707` / `0.9448`) while keeping Holdout FPR at `0.0417 (1/24)`, but degrades Dataset v2 `Hard-Neg FPR` from `0.0000 (0/35)` to `0.0571 (2/35)` and lowers Dataset v2 `Char Micro F1` (`0.9785` / `0.9796` vs `0.9821`) and `Char Macro F1` (`0.9873` / `0.9880` vs `0.9900`).
   - Lowering further to `0.35` or below pushes Dataset v2 `Hard-Neg FPR` above the `<= 0.10` bound (`0.1143`, `4/35`).
   - Raising to `0.55`+ steadily erodes `ADDRESS Char R` on both datasets (`0.9137` v2 / `0.8828` holdout at `0.55`; `0.8142` holdout at `0.60`, failing `>= 0.85`) with zero FPR gain until `0.75`, where `PERSON Char R` leaks (`0.9494` v2 / `0.9412` holdout).

### Exit-Criteria Verification Summary (`threshold=0.50`, `postprocess=True`)

| Exit Criterion | Target | Dataset v2 (`140` samples) | Holdout (`72` samples) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `PERSON` Character Recall | `>= 0.99` | `1.0000` (`869/869`) | `1.0000` (`357/357`) | **PASS** |
| `ADDRESS` Character Recall | `>= 0.85` | `0.9674` (`1929/1994`) | `0.9255` (`1106/1195`) | **PASS** |
| Hard-Negative FPR | `<= 0.10` | `0.0000` (`0/35`) | `0.0417` (`1/24`) | **PASS** |
| Layer 1 F1 / Hard-Neg FPR | `1.0000` / `0.0000` | `1.0000` / `0.0000` (`0/35`) | `1.0000` / `0.0000` (`0/24`) | **PASS** |
| Post-Processing Latency (p95) | `< 2.00 ms` | `0.13 ms` (`p50: 0.03 ms`) | `0.14 ms` (`p50: 0.03 ms`) | **PASS** |

---

## Reproduction Commands

```bash
# Dataset v2 — A/B before (Layer 1 + raw Layer 2, postprocess=False) and after (postprocess=True)
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl --mode both --threshold 0.5 --no-postprocess
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl --mode layer1+layer2 --threshold 0.5 --postprocess

# Holdout — A/B before (Layer 1 + raw Layer 2, postprocess=False) and after (postprocess=True)
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl --mode both --threshold 0.5 --no-postprocess
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl --mode layer1+layer2 --threshold 0.5 --postprocess

# Multi-threshold sweeps (0.20–0.80, postprocess=True)
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl --mode layer1+layer2 --postprocess --thresholds "0.2,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8"
uv run python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl --mode layer1+layer2 --postprocess --thresholds "0.2,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8"
```

> [!NOTE]
> **Sweep execution note:** Because local CPU ONNX inference averaged `~491 ms/sample` during this run, the 12-point threshold sweeps below were executed in a single raw ONNX pass per dataset at `threshold=0.20` followed by exact score filtering (`score >= t`), `postprocess_neural_spans(text, spans)`, and `resolve_overlaps(...)` combined with Layer 1 spans. A strict equality check verified that the `0.50` sweep row matches the direct `scripts/benchmark_v1.py --mode layer1+layer2 --threshold 0.5 --postprocess` output **100% identically** on every exact-span, character-level, and hard-negative count for both Dataset v2 and Holdout.

---

## Dataset v2 A/B Results (`v2_indonesian_synthetic.jsonl`, 140 samples, `threshold=0.50`)

### Overall Summary (v2)

| Variant | Samples | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro P | Char Macro R | Char Macro F1 | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer1` | 140 | 1.0000 | 0.4326 | 0.6039 | 0.7143 | 0.7143 | 0.7143 | 1.0000 | 0.3692 | 0.5393 | 0.7143 | 0.7143 | 0.7143 | 0.0000 (0/35) |
| `layer1+layer2` (`--no-postprocess`) | 140 | 0.4188 | 0.6517 | 0.5099 | 0.7839 | 0.8071 | 0.7939 | 0.9119 | 0.8524 | 0.8811 | 0.9558 | 0.9520 | 0.9487 | 0.3429 (12/35) |
| **`layer1+layer2` (`--postprocess`)** | **140** | **0.8352** | **0.8539** | **0.8444** | **0.9237** | **0.9326** | **0.9281** | **0.9786** | **0.9857** | **0.9821** | **0.9855** | **0.9953** | **0.9900** | **0.0000 (0/35)** |

### Per-Entity Breakdown (v2, `layer1+layer2` @ `0.50`, `--postprocess`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 36 | 7 | 5 | 0.8372 | 0.8780 | 0.8571 | 1929 | 0 | 65 | 1.0000 | 0.9674 | 0.9834 |
| `NIK` | 17 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 272 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 11 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 200 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 148 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 39 | 23 | 21 | 0.6290 | 0.6500 | 0.6393 | 869 | 98 | 0 | 0.8987 | 1.0000 | 0.9466 |
| `PHONE` | 25 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 357 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 16 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 699 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

Key A/B deltas on Dataset v2 (`--no-postprocess` -> `--postprocess`):
- `ADDRESS Exact F1`: `0.0000` -> `0.8571` (`36/41` exact matches); `ADDRESS Char R`: `0.6640` -> `0.9674`; `ADDRESS Char P`: `0.9233` -> `1.0000`.
- `PERSON Char P`: `0.7670` -> `0.8987` (`Char FP`: `264` -> `98`) while holding `PERSON Char R = 1.0000`.
- `Hard-Neg FPR`: `0.3429 (12/35)` -> `0.0000 (0/35)`.

---

## Holdout A/B Results (`v2_indonesian_holdout.jsonl`, 72 samples, `threshold=0.50`)

### Overall Summary (Holdout)

| Variant | Samples | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro P | Char Macro R | Char Macro F1 | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer1` | 72 | 1.0000 | 0.4267 | 0.5981 | 0.7143 | 0.7143 | 0.7143 | 1.0000 | 0.3037 | 0.4659 | 0.7143 | 0.7143 | 0.7143 | 0.0000 (0/24) |
| `layer1+layer2` (`--no-postprocess`) | 72 | 0.3050 | 0.5733 | 0.3981 | 0.7536 | 0.7826 | 0.7642 | 0.8270 | 0.7851 | 0.8055 | 0.9214 | 0.9427 | 0.9203 | 0.5417 (13/24) |
| **`layer1+layer2` (`--postprocess`)** | **72** | **0.7532** | **0.7733** | **0.7632** | **0.8843** | **0.8898** | **0.8869** | **0.9575** | **0.9601** | **0.9588** | **0.9700** | **0.9894** | **0.9777** | **0.0417 (1/24)** |

### Per-Entity Breakdown (Holdout, `layer1+layer2` @ `0.50`, `--postprocess`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 15 | 5 | 5 | 0.7500 | 0.7500 | 0.7500 | 1106 | 0 | 89 | 1.0000 | 0.9255 | 0.9613 |
| `NIK` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 128 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 70 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 76 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 11 | 14 | 12 | 0.4400 | 0.4783 | 0.4583 | 357 | 95 | 0 | 0.7898 | 1.0000 | 0.8826 |
| `PHONE` | 9 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 128 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 275 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

Key A/B deltas on Holdout (`--no-postprocess` -> `--postprocess`):
- `ADDRESS Exact F1`: `0.0000` -> `0.7500` (`15/20` exact matches); `ADDRESS Char R`: `0.5992` -> `0.9255`; `ADDRESS Char P`: `0.8742` -> `1.0000`.
- `PERSON Char P`: `0.5758` -> `0.7898` (`Char FP`: `263` -> `95`) while holding `PERSON Char R = 1.0000`.
- `Hard-Neg FPR`: `0.5417 (13/24)` -> `0.0417 (1/24)`.

---

## Multi-Threshold Sweep (`0.20`–`0.80`, `--postprocess`)

### Dataset v2 (`140` samples, `35` hard-negatives)

| Threshold | Micro P | Micro R | Micro F1 | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro F1 | PERSON Char R | ADDRESS Char R | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 0.8298 | 0.8764 | 0.8525 | 0.9394 | 0.9579 | 0.9985 | 0.9778 | 0.9851 | 1.0000 | 0.9965 | 0.1143 (4/35) |
| `0.30` | 0.8289 | 0.8708 | 0.8493 | 0.9366 | 0.9607 | 0.9952 | 0.9776 | 0.9855 | 1.0000 | 0.9890 | 0.1143 (4/35) |
| `0.35` | 0.8280 | 0.8652 | 0.8462 | 0.9328 | 0.9632 | 0.9914 | 0.9771 | 0.9857 | 1.0000 | 0.9804 | 0.1143 (4/35) |
| `0.40` | 0.8315 | 0.8596 | 0.8453 | 0.9308 | 0.9699 | 0.9872 | 0.9785 | 0.9873 | 1.0000 | 0.9709 | 0.0571 (2/35) |
| `0.45` | 0.8361 | 0.8596 | 0.8476 | 0.9315 | 0.9720 | 0.9872 | 0.9796 | 0.9880 | 1.0000 | 0.9709 | 0.0571 (2/35) |
| **`0.50`** | **0.8352** | **0.8539** | **0.8444** | **0.9281** | **0.9786** | **0.9857** | **0.9821** | **0.9900** | **1.0000** | **0.9674** | **0.0000 (0/35)** |
| `0.55` | 0.8278 | 0.8371 | 0.8324 | 0.9206 | 0.9781 | 0.9621 | 0.9700 | 0.9859 | 1.0000 | 0.9137 | 0.0000 (0/35) |
| `0.60` | 0.8305 | 0.8258 | 0.8282 | 0.9165 | 0.9801 | 0.9449 | 0.9622 | 0.9836 | 1.0000 | 0.8746 | 0.0000 (0/35) |
| `0.65` | 0.8081 | 0.7809 | 0.7943 | 0.8946 | 0.9789 | 0.8914 | 0.9331 | 0.9724 | 0.9793 | 0.7618 | 0.0000 (0/35) |
| `0.70` | 0.8144 | 0.7640 | 0.7884 | 0.8889 | 0.9777 | 0.8418 | 0.9047 | 0.9613 | 0.9793 | 0.6489 | 0.0000 (0/35) |
| `0.75` | 0.7791 | 0.7135 | 0.7449 | 0.8577 | 0.9774 | 0.7735 | 0.8636 | 0.9431 | 0.9494 | 0.5065 | 0.0000 (0/35) |
| `0.80` | 0.7834 | 0.6910 | 0.7343 | 0.8448 | 0.9759 | 0.7231 | 0.8307 | 0.9275 | 0.9494 | 0.3917 | 0.0000 (0/35) |

### Holdout (`72` samples, `24` hard-negatives)

| Threshold | Micro P | Micro R | Micro F1 | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro F1 | PERSON Char R | ADDRESS Char R | Hard-Neg FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 0.7975 | 0.8400 | 0.8182 | 0.9200 | 0.9509 | 1.0000 | 0.9749 | 0.9802 | 1.0000 | 1.0000 | 0.1250 (3/24) |
| `0.30` | 0.7949 | 0.8267 | 0.8105 | 0.9141 | 0.9523 | 0.9946 | 0.9730 | 0.9801 | 1.0000 | 0.9900 | 0.0833 (2/24) |
| `0.35` | 0.8052 | 0.8267 | 0.8158 | 0.9155 | 0.9589 | 0.9946 | 0.9764 | 0.9825 | 1.0000 | 0.9900 | 0.0417 (1/24) |
| `0.40` | 0.7922 | 0.8133 | 0.8026 | 0.9083 | 0.9585 | 0.9843 | 0.9712 | 0.9811 | 1.0000 | 0.9707 | 0.0417 (1/24) |
| `0.45` | 0.7662 | 0.7867 | 0.7763 | 0.8940 | 0.9579 | 0.9704 | 0.9641 | 0.9792 | 1.0000 | 0.9448 | 0.0417 (1/24) |
| **`0.50`** | **0.7532** | **0.7733** | **0.7632** | **0.8869** | **0.9575** | **0.9601** | **0.9588** | **0.9777** | **1.0000** | **0.9255** | **0.0417 (1/24)** |
| `0.55` | 0.7500 | 0.7600 | 0.7550 | 0.8823 | 0.9565 | 0.9372 | 0.9467 | 0.9743 | 1.0000 | 0.8828 | 0.0417 (1/24) |
| `0.60` | 0.7200 | 0.7200 | 0.7200 | 0.8625 | 0.9548 | 0.9004 | 0.9268 | 0.9686 | 1.0000 | 0.8142 | 0.0417 (1/24) |
| `0.65` | 0.7183 | 0.6800 | 0.6986 | 0.8465 | 0.9532 | 0.8039 | 0.8722 | 0.9524 | 1.0000 | 0.6343 | 0.0417 (1/24) |
| `0.70` | 0.7206 | 0.6533 | 0.6853 | 0.8347 | 0.9490 | 0.7349 | 0.8283 | 0.9374 | 1.0000 | 0.5054 | 0.0417 (1/24) |
| `0.75` | 0.7121 | 0.6267 | 0.6667 | 0.8224 | 0.9703 | 0.7187 | 0.8258 | 0.9380 | 0.9412 | 0.4929 | 0.0000 (0/24) |
| `0.80` | 0.7143 | 0.6000 | 0.6522 | 0.8073 | 0.9659 | 0.6236 | 0.7579 | 0.9122 | 0.9412 | 0.3155 | 0.0000 (0/24) |

---

## Latency Measurements

### Isolated Post-Processing Overhead (`postprocess_neural_spans`, `threshold=0.50`)

Measured directly around `postprocess_neural_spans(text, spans)` to avoid cross-run CPU scheduling jitter from ONNX Runtime:

| Dataset | Samples | p50 (ms) | p95 (ms) | Mean (ms) | Min (ms) | Max (ms) | Target (`< 2 ms` p95) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Dataset v2 | 140 | 0.0307 | 0.1291 | 0.1098 | 0.0004 | 3.6036 | **PASS** |
| Holdout | 72 | 0.0284 | 0.1359 | 0.0776 | 0.0004 | 2.6795 | **PASS** |

### End-to-End CPU Inference Latency (`scripts/benchmark_v1.py`, `threshold=0.50`)

| Dataset | Mode | p50 (ms) | p95 (ms) | Mean (ms) |
| :--- | :--- | ---: | ---: | ---: |
| Dataset v2 | `layer1` | 1.57 | 3.61 | 1.88 |
| Dataset v2 | `layer1+layer2` (`--no-postprocess`) | 396.41 | 925.11 | 366.72 |
| Dataset v2 | `layer1+layer2` (`--postprocess`) | 518.93 | 863.83 | 560.60 |
| Holdout | `layer1` | 1.88 | 2.90 | 1.92 |
| Holdout | `layer1+layer2` (`--no-postprocess`) | 583.63 | 894.59 | 611.20 |
| Holdout | `layer1+layer2` (`--postprocess`) | 507.37 | 730.55 | 530.80 |

End-to-end latency on this local CPU is dominated by GLiNER ONNX Runtime inference (`~400–580 ms` p50, varying with host CPU thermal/load state); deterministic post-processing adds `< 0.14 ms` at p95 (`< 0.03%` of total latency).

---

## Remaining Failure Modes (Baseline for Milestone 4 Fine-Tuning)

Diagnostic inspection at `threshold=0.50` (`--postprocess`) confirms **zero full `ADDRESS` misses** and **zero `PERSON` character leakage** on both datasets, leaving three narrow residual patterns for future Indonesian NER fine-tuning:

1. **Multi-clause compound Indonesian role phrases (`1/24` Holdout Hard-Neg FP):**
   - `holdout-hn-role-03`: `"Dokter jaga dan perawat ruang observasi"` (`score=0.7356`, tagged `PERSON`). Single-noun and short-phrase role guards eliminated `12/12` v2 and `12/13` holdout hard-negatives, while long coordinated role phrases remain a natural target for fine-tuning rather than brittle regex expansion.
2. **Trailing city/postal-code segments dropped by raw GLiNER (`5/41` v2 addresses, `65/1994` chars; `5/20` holdout addresses, `89/1195` chars):**
   - Core street, housing complex, house/unit number, and RT/RW identifiers are fully masked (`ADDRESS Char P = 1.0000` on both datasets). The missed characters are primarily trailing `, <City> [PostalCode]` tails that raw GLiNER scored below `0.50` (e.g., `, Bandung 40131`, `, Semarang 50249`, `, Tangerang Selatan`, `, Jakarta Selatan 12410`, `, Sleman, Yogyakarta`) plus one unpunctuated lowercase RT/RW gap (`rt 06` in `unstruct-addr-partial-01`).
3. **Honorific prefixes and informal chat greetings in `PERSON` spans (`98` FP chars on v2; `95` FP chars on Holdout):**
   - Zero-shot GLiNER still includes Indonesian honorifics (`Pak`, `Bu`, `Ibu`, `Bapak`, `Dr.`, `dr`) inside `PERSON` spans, plus isolated casual chat terms (`halo min`, `bro` on v2; `halo cs` on Holdout). This preserves **Masking** safety (`1.0000` `PERSON Char R`) while keeping exact-span `PERSON` F1 below character-level F1 (`0.6393` vs `0.9466` on v2; `0.4583` vs `0.8826` on Holdout).
