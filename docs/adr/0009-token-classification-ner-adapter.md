# Token-Classification ONNX Adapter for Layer 2 Neural NER

IronVeil introduces `TokenClassificationNerOnnxDetector` as a second adapter behind the existing `NeuralNerDetector` protocol—selected via `NER_ONNX_BACKEND=token_classification`—to run a fine-tuned multilingual `mDeBERTa-v3-base` BIO token-classification ONNX INT8 model (`O`, `B-PERSON`, `I-PERSON`, `B-ADDRESS`, `I-ADDRESS`). Track B.1 (`benchmarks/layer2_ner_int8_benchmark.md`) demonstrated empirically that FP32 GLiNER ONNX (`onnx-community/gliner_multi-v2.1`) exceeds the `p95 <= 150 ms` CPU latency target (`179.7–292.4 ms` same-host p95), whereas dynamic INT8 GLiNER suffers severe sigmoid score compression (`0.0000` `PERSON`/`ADDRESS` recall at `threshold=0.50`, unrecoverable even after re-sweeping `0.05–0.50`). A dedicated encoder-only BIO token classifier avoids GLiNER's BiLSTM and span-projection quantization sensitivity, shares the same `mDeBERTa-v3-base` backbone and opset-14 dynamic `QUInt8` export pipeline as the **Prompt Injection** **Guardrail**, and preserves Layer 1 deterministic precedence (`Secret > Deterministic > Neural NER`), existing post-processing guardrails, and **Fail-Closed** (`HTTP 503`) invariants.

## Considered Options

- **Retain GLiNER ONNX FP32 only:** Meets accuracy exit criteria (`PERSON Char R = 1.0000`, `ADDRESS Char R = 0.9255–0.9674`), but fails the `p95 <= 150 ms` CPU latency target and requires a `1.1 GB` weight file.
- **Quantization-Aware Training (QAT) on GLiNER:** Preserves a single adapter, but requires re-implementing span-based zero-shot QAT over GLiNER's custom BiLSTM + span-scoring graph with higher training complexity and fragile ONNX export.
- **IndoBERT (`indobenchmark/indobert-base-p1`) as primary backbone:** Smaller vocabulary than `mDeBERTa-v3-base`, but degrades on English and ID–EN code-switched enterprise **Requests**; retained as the documented fallback in `training/ner/train.py` (`--base-model`) only if `mDeBERTa-v3-base` exceeds local CPU RAM or `p95 <= 150 ms` latency.

## Consequences

- `GlinerOnnxDetector` (`NER_ONNX_BACKEND=gliner`) remains the interim default until the fine-tuned `mDeBERTa-v3-base` ONNX INT8 checkpoint is published and verified against both frozen v2 (`140` samples) and unseen Indonesian holdout (`72` samples) benchmarks (`PERSON Char R >= 0.99`, `ADDRESS Char R >= 0.85`, `Hard-Neg FPR <= 0.10`, `Layer 1 = 1.0000 / 0.0000`, CPU `p95 <= 150 ms`).
- `TokenClassificationNerOnnxDetector` enforces **Fail-Closed** `config.json` BIO `id2label` validation at load time and latches `is_ready() == False` on runtime inference errors so `/ready` returns `HTTP 503` and **Personal Data** never bypasses Layer 2 inspection.
- Both adapters share the same `NeuralNerDetector` protocol, `postprocess_neural_spans()` guardrails, and `scripts/benchmark_v1.py` (`--backend`) evaluation seam without changing the **Privacy Engine** or HTTP proxy contracts.
