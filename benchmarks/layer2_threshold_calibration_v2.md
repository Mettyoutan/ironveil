# Layer 2 Neural NER Threshold Calibration (Dataset v2)

Empirical calibration of the default Layer 2 GLiNER ONNX confidence threshold (`NER_ONNX_THRESHOLD`) for **IronVeil** using `onnx-community/gliner_multi-v2.1` (`gliner 0.2.31`, `onnxruntime 1.32.0`) executed locally via `scripts/benchmark_v1.py`, without modifying Layer 2 detector logic or `PrivacyEngine` **Masking** behavior.

## Calibration Decision

**Decision: Retain `0.5` (`NER_ONNX_THRESHOLD=0.50`) as the default Layer 2 confidence threshold.**

Under IronVeil's safety-first policy (prioritizing high `PERSON` and `ADDRESS` character-level recall so **Personal Data** does not leak to an **Upstream Provider**, while targeting `<= ~10%` hard-negative FPR):

1. **Peak overall character-level F1:** `0.50` achieves the highest `Char Micro F1` (`0.8811`) and `Char Macro F1` (`0.9487`) across the full `0.20`–`0.80` sweep on Dataset v2.
2. **Zero `PERSON` character leakage:** `0.50` maintains `1.0000` `PERSON` character-level recall (`869/869` chars masked); `PERSON` recall begins leaking at `0.65` (`0.9793`) and drops further at `0.75`–`0.80` (`0.9494`).
3. **No single threshold satisfies both safety and `<= ~10%` FPR:**
   - Lowering below `0.50` (`0.20`–`0.45`) recovers only `+1.4` to `+7.3` percentage points of `ADDRESS` character recall (`0.6780`–`0.7367`) while driving Hard-Neg FPR up from `34.29%` (`12/35`) to `42.86%`–`62.86%` (`15/35`–`22/35`).
   - Raising above `0.50` (`0.55`–`0.75`) steadily erodes `ADDRESS` character recall (`0.6384` down to `0.3922`) while still failing the `<= ~10%` FPR bound (`25.71%` down to `14.29%`).
   - Reaching `<= ~10%` FPR requires `0.80` (`0.0286`, `1/35`), where `ADDRESS` character recall collapses to `0.3270` and `PERSON` recall leaks (`0.9494`).
4. **Follow-up detector spec warranted:** Because zero-shot multilingual GLiNER exhibits structural Indonesian domain gaps that threshold tuning alone cannot resolve, a follow-up Layer 2 detector spec is needed (e.g., Milestone 4 fine-tuning on Indonesian business/**Personal Data** corpora plus targeted post-processing).

---

## Dataset v1 Baseline (`v1_indonesian_synthetic.jsonl`, 46 samples, `threshold=0.50`)

Command:
```bash
python scripts/benchmark_v1.py --dataset benchmarks/datasets/v1_indonesian_synthetic.jsonl --mode both --threshold 0.5
```

### Overall Summary (v1)

| Mode | Samples | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro P | Char Macro R | Char Macro F1 | Hard-Neg FPR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer1` | 46 | 1.0000 | 0.5769 | 0.7317 | 0.7143 | 0.7143 | 0.7143 | 1.0000 | 0.5914 | 0.7432 | 0.7143 | 0.7143 | 0.7143 | 0.0000 (0/12) | 0.30 | 0.48 |
| `layer1+layer2` | 46 | 0.6875 | 0.8462 | 0.7586 | 0.8393 | 0.8571 | 0.8476 | 0.9572 | 0.9850 | 0.9709 | 0.9708 | 0.9911 | 0.9804 | 0.0833 (1/12) | 34.94 | 53.92 |

### Per-Entity Breakdown (v1, `layer1+layer2` @ `0.50`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 0 | 18 | 8 | 0.0000 | 0.0000 | 0.0000 | 240 | 24 | 16 | 0.9091 | 0.9375 | 0.9231 |
| `NIK` | 6 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 96 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 6 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 105 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 57 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 14 | 2 | 0 | 0.8750 | 1.0000 | 0.9333 | 180 | 23 | 0 | 0.8867 | 1.0000 | 0.9399 |
| `PHONE` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 114 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 7 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 259 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

---

## Dataset v2 Baseline (`v2_indonesian_synthetic.jsonl`, 140 samples, `threshold=0.50`)

Command:
```bash
python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl --mode both --threshold 0.5
```

### Overall Summary (v2)

| Mode | Samples | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro P | Char Macro R | Char Macro F1 | Hard-Neg FPR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer1` | 140 | 1.0000 | 0.4326 | 0.6039 | 0.7143 | 0.7143 | 0.7143 | 1.0000 | 0.3692 | 0.5393 | 0.7143 | 0.7143 | 0.7143 | 0.0000 (0/35) | 0.35 | 0.72 |
| `layer1+layer2` | 140 | 0.4188 | 0.6517 | 0.5099 | 0.7839 | 0.8071 | 0.7939 | 0.9119 | 0.8524 | 0.8811 | 0.9558 | 0.9520 | 0.9487 | 0.3429 (12/35) | 41.01 | 78.77 |

### Per-Entity Breakdown (v2, `layer1+layer2` @ `0.50`)

| Entity Type | TP | FP | FN | Precision | Recall | F1 | Char TP | Char FP | Char FN | Char P | Char R | Char F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ADDRESS` | 0 | 120 | 41 | 0.0000 | 0.0000 | 0.0000 | 1324 | 110 | 670 | 0.9233 | 0.6640 | 0.7725 |
| `NIK` | 17 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 272 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `NPWP` | 11 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 200 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PAYMENT_CARD` | 8 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 148 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `PERSON` | 39 | 41 | 21 | 0.4875 | 0.6500 | 0.5571 | 869 | 264 | 0 | 0.7670 | 1.0000 | 0.8681 |
| `PHONE` | 25 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 357 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `SECRET` | 16 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 699 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |

---

## Dataset v2 Multi-Threshold Sweep (`0.20`–`0.80`)

Command:
```bash
python scripts/benchmark_v1.py --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl --mode layer1+layer2 --thresholds "0.2,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8"
```

| Threshold | Micro P | Micro R | Micro F1 | Macro F1 | Char Micro P | Char Micro R | Char Micro F1 | Char Macro F1 | PERSON Char R | ADDRESS Char R | Hard-Neg FPR | p50 (ms) | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.20` | 0.3614 | 0.6517 | 0.4649 | 0.7853 | 0.8550 | 0.8843 | 0.8694 | 0.9420 | 1.0000 | 0.7367 | 0.6286 (22/35) | 57.66 | 114.59 |
| `0.30` | 0.3754 | 0.6517 | 0.4764 | 0.7866 | 0.8679 | 0.8755 | 0.8717 | 0.9429 | 1.0000 | 0.7166 | 0.5714 (20/35) | 56.54 | 112.81 |
| `0.35` | 0.3893 | 0.6517 | 0.4874 | 0.7891 | 0.8818 | 0.8663 | 0.8740 | 0.9444 | 1.0000 | 0.6956 | 0.4857 (17/35) | 56.54 | 117.71 |
| `0.40` | 0.3973 | 0.6517 | 0.4936 | 0.7911 | 0.8902 | 0.8608 | 0.8752 | 0.9458 | 1.0000 | 0.6830 | 0.4286 (15/35) | 56.83 | 114.84 |
| `0.45` | 0.4070 | 0.6517 | 0.5011 | 0.7928 | 0.8981 | 0.8586 | 0.8779 | 0.9470 | 1.0000 | 0.6780 | 0.4286 (15/35) | 57.44 | 116.22 |
| **`0.50`** | **0.4188** | **0.6517** | **0.5099** | **0.7939** | **0.9119** | **0.8524** | **0.8811** | **0.9487** | **1.0000** | **0.6640** | **0.3429 (12/35)** | **55.83** | **116.29** |
| `0.55` | 0.4328 | 0.6517 | 0.5202 | 0.7950 | 0.9187 | 0.8412 | 0.8782 | 0.9476 | 1.0000 | 0.6384 | 0.2571 (9/35) | 56.67 | 112.79 |
| `0.60` | 0.4496 | 0.6517 | 0.5321 | 0.7974 | 0.9232 | 0.8290 | 0.8736 | 0.9462 | 1.0000 | 0.6108 | 0.2571 (9/35) | 56.01 | 118.33 |
| `0.65` | 0.4733 | 0.6461 | 0.5463 | 0.7972 | 0.9326 | 0.7955 | 0.8586 | 0.9398 | 0.9793 | 0.5436 | 0.2286 (8/35) | 58.38 | 121.95 |
| `0.70` | 0.5088 | 0.6461 | 0.5693 | 0.7978 | 0.9465 | 0.7713 | 0.8500 | 0.9357 | 0.9793 | 0.4885 | 0.1429 (5/35) | 55.72 | 124.22 |
| `0.75` | 0.5616 | 0.6404 | 0.5984 | 0.7975 | 0.9527 | 0.7233 | 0.8223 | 0.9217 | 0.9494 | 0.3922 | 0.1429 (5/35) | 58.29 | 117.41 |
| `0.80` | 0.6196 | 0.6404 | 0.6298 | 0.8017 | 0.9663 | 0.6946 | 0.8083 | 0.9154 | 0.9494 | 0.3270 | 0.0286 (1/35) | 58.26 | 116.43 |

---

## Failure Modes on Dataset v2 (Input for Follow-Up Layer 2 Detector Spec)

Diagnostic inspection at `threshold=0.50` shows **0/41 full `ADDRESS` misses** and **100% `PERSON` character recall**, but identifies four structural failure modes in zero-shot `gliner_multi-v2.1` that prevent a single confidence threshold from achieving both high recall and `<= ~10%` hard-negative FPR:

1. **Generic Indonesian role/occupation nouns tagged as `PERSON` (high confidence `0.51–0.85`):**
   - Accounts for 6/12 hard-negative samples (7 spans: `pemohon` 0.541, `nasabah` 0.510, `PIC` 0.755, `Seluruh karyawan tetap` 0.650, `kandidat terpilih` 0.761, and two spans in `hn-role-08`: `Koordinator gudang` 0.768 and `penanggung jawab logistik` 0.624), plus `Peserta` (0.800) alongside `Denpasar` in `hn-branch-05` and non-hard-negative FPs (`Kurir` 0.848, `satpam` 0.617, `resepsionis` 0.575, `rumah sy` 0.806).
   - Scores overlap with or exceed legitimate `ADDRESS` spans, so raising the threshold cannot filter them without breaking address protection.
2. **Indonesian housing/apartment prefixes dropped from `ADDRESS` spans (`670/1994` chars missed, `ADDRESS Char R = 0.6640`):**
   - GLiNER tags trailing fragments (`Blok C4`, `No. 12`, `Unit 19A`, city, postal code) while omitting complex prefixes such as `Perumahan Griya Asri`, `Cluster Taman Anggrek`, `Perum Bukit Indah`, `Komplek Puri Kencana Blok M`, `Apartemen Kalibata City Tower`, and `Apt. Taman Rasuna Tower 7`, and fragments street/RT-RW/city segments at delimiters.
   - Raising the threshold to suppress hard-negative FPs sharply degrades `ADDRESS` character recall (`0.6640` at `0.50` -> `0.4885` at `0.70` -> `0.3270` at `0.80`).
3. **Standalone city/branch mentions, person-named institutions, and numeric IDs (remaining 6/12 hard-negative samples):**
   - 4 standalone location/branch/facility samples (`Cikarang` 0.520, `Denpasar` 0.611, `kantor pusat Jakarta` 0.665, `terminal tiga` 0.634), 1 institutional name containing a person's name (`Dr. Soetomo` at `0.838` in `hn-org-06`, which survives even at `0.80`), and 1 16-digit non-NIK tracking ID (`hn-id-resi-01`, `0.658`) misclassified as `ADDRESS` (`6 + 4 + 1 + 1 = 12/35` hard-negative samples).
4. **Indonesian honorifics included in `PERSON` span boundaries (`Exact R = 0.6500` vs `Char R = 1.0000`):**
   - GLiNER routinely includes prefixes (`Pak`, `Bu`, `Ibu`, `Bapak`, `Dr.`, `dr`) inside `PERSON` spans (e.g., `Pak Bambang Hermanto` instead of `Bambang Hermanto`). This preserves privacy (zero character leakage) but lowers exact-span precision and recall.

### Candidate Directions for Follow-Up Detector Spec
- Fine-tune an Indonesian-aware NER/GLiNER model (Milestone 4) on Indonesian business text with explicit negative examples for generic role nouns, standalone branch/city mentions, and person-named institutions, plus full Indonesian residential address formats (`Perumahan`, `Cluster`, `Apartemen`, `RT/RW`).
- Evaluate lightweight deterministic post-processing/guardrails on Layer 2 outputs (e.g., rejecting pure-digit `ADDRESS` spans, merging adjacent `ADDRESS` fragments separated by `, `/space, and filtering known generic Indonesian role nouns when uncapitalized/standalone).
