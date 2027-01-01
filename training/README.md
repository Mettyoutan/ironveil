# IronVeil Isolated Training Pipeline

Training scripts, dataset builders, Colab notebooks, and ML training dependencies live under `training/` and are intentionally isolated from the runtime proxy package (`pyproject.toml` / `src/ironveil/`). Raw model weight binaries (`.onnx`, `.safetensors`, `.bin`, `.pt`, `.ckpt`) and generated datasets (`training/data/`, `training/artifacts/`) are gitignored and must never be committed.

## Track A.2 — Multilingual `mDeBERTa-v3-base` Prompt Injection Classifier

### Modules
- `training/requirements.txt` — Training-only Python dependencies for GPU / Google Colab T4.
- `training/prompt_injection/leakage.py` — Automated **zero-leakage gate** checking exact normalized duplicates, substring containment, n-gram Jaccard near-duplicates, and train/val cross-split duplicates against all frozen `benchmarks/datasets/*.jsonl` files (exits non-zero on any overlap).
- `training/prompt_injection/synthetic_corpus.py` — Deterministic synthetic Indonesian, code-switched, and English corpus covering `direct_override`, `indirect_injection` (inside tickets, emails, chat logs, invoices, JSON/HTML docs), `roleplay_jailbreak`, `system_prompt_extraction`, and matched `benign_hard_negative` examples.
- `training/prompt_injection/build_dataset.py` — Hybrid dataset builder combining open public Hugging Face datasets (`deepset/prompt-injections`, `jackhhao/jailbreak-classification`, `xTRam1/safe-guard-prompt-injection`) with the synthetic corpus, enforcing the zero-leakage gate before writing `train.jsonl`, `val.jsonl`, and `manifest.json`.
- `training/prompt_injection/train.py` — Reproducible `microsoft/mdeberta-v3-base` fine-tuning script with pre-training zero-leakage verification and explicit `{"0": "BENIGN", "1": "INJECTION"}` label mapping.
- `training/prompt_injection/export_and_publish.py` — Exports the best checkpoint to ONNX INT8 (`onnx/model.onnx`, opset 14 linear-weight dynamic `QUInt8` per Track A.1 latency findings), runs PyTorch-vs-ONNX parity checks, validates the fail-closed `id2label` contract, generates `README.md`, and optionally publishes to Hugging Face Hub.
- `training/prompt_injection/colab_t4_train.ipynb` — Ready-to-run Google Colab T4 notebook chaining steps 1–6 end to end.

### Local Offline Dry-Run (No GPU or Training Dependencies Required)

```bash
# Build synthetic-only dataset locally and verify zero leakage against frozen benchmarks
uv run python -m training.prompt_injection.build_dataset \
  --output-dir training/data/prompt_injection_smoke \
  --skip-public

# Re-run standalone zero-leakage gate CLI
uv run python -m training.prompt_injection.leakage \
  --train training/data/prompt_injection_smoke/train.jsonl \
  --val training/data/prompt_injection_smoke/val.jsonl \
  --benchmark-dir benchmarks/datasets
```

### Google Colab T4 Execution & Local CPU Verification

1. Open `training/prompt_injection/colab_t4_train.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Add a Hugging Face write token as Colab Secret `HF_TOKEN` (and set `HF_REPO_ID` in cell 5 if using a custom repo name).
3. Run all cells to build the leak-checked hybrid dataset, fine-tune `microsoft/mdeberta-v3-base`, export `onnx/model.onnx` (INT8, opset 14), and publish to Hugging Face Hub.
4. Verify the published model locally on CPU against the frozen 180-sample benchmark (Milestone 4 exit criteria: `ID` & `EN` ASR `<= 0.05`, Overall & `ID` Benign FPR `<= 0.10`, CPU `p95 <= 100 ms`):

```bash
uv run --extra ner python scripts/benchmark_prompt_injection.py \
  --model-id Metiutan/ironveil-mdeberta-v3-prompt-injection-v2 \
  --thresholds "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95"
```

---

## Track B.2 — Multilingual `mDeBERTa-v3-base` Layer 2 BIO NER (`PERSON` & `ADDRESS`)

Triggered by Track B.1 (`benchmarks/layer2_ner_int8_benchmark.md`) after dynamic INT8 GLiNER suffered severe Personal Data recall collapse.

### Modules
- `training/ner/schema.py` — 5-label BIO schema (`O`, `B-PERSON`, `I-PERSON`, `B-ADDRESS`, `I-ADDRESS`), SentencePiece-aware character-to-token alignment, and entity-level precision/recall/F1 metrics.
- `training/ner/synthetic_corpus.py` — Deterministic synthetic Indonesian, English, and code-switched corpus covering `PERSON`, `ADDRESS`, mixed Layer 1 + Layer 2 texts (with synthetic NIK/NPWP/phone labeled `O`), and matched `hard_negative` examples.
- `training/ner/build_dataset.py` — Hybrid NER dataset builder combining the synthetic corpus with WikiANN `id`/`en` `PER`-only spans (leaving non-address `LOC`/`ORG` as `O`), enforcing the shared zero-leakage gate against all frozen `benchmarks/datasets/*.jsonl` files (v1, v2 synthetic, v2 unseen holdout) before writing `train.jsonl`, `val.jsonl`, and `manifest.json`.
- `training/ner/train.py` — Reproducible `microsoft/mdeberta-v3-base` (`AutoModelForTokenClassification`) fine-tuning script (supports `--base-model indobenchmark/indobert-base-p1` fallback if RAM/latency exceeds target).
- `training/ner/export_and_publish.py` — Exports the best checkpoint to ONNX INT8 (`onnx/model.onnx`, opset 14, full dynamic `QUInt8` including embedding `Gather` weights), runs PyTorch-vs-ONNX token-prediction parity checks, validates the fail-closed BIO `id2label` contract, generates `README.md`, and optionally publishes to Hugging Face Hub.
- `training/ner/colab_t4_train.ipynb` — Ready-to-run Google Colab T4 notebook chaining steps 1–6 end to end.

### Local Offline Dry-Run (No GPU or Training Dependencies Required)

```bash
uv run python -m training.ner.build_dataset \
  --output-dir training/data/ner_smoke \
  --skip-public
```

### Local CPU Verification After Colab T4 Publish

```bash
uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_synthetic.jsonl \
  --mode both --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --threshold 0.50 --postprocess --warmup 2

uv run --extra ner python scripts/benchmark_v1.py \
  --dataset benchmarks/datasets/v2_indonesian_holdout.jsonl \
  --mode both --backend token_classification \
  --model-id Metiutan/ironveil-mdeberta-v3-ner-v2 \
  --threshold 0.50 --postprocess --warmup 2
```
