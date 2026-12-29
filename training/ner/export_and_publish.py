"""Export fine-tuned BIO NER checkpoint to ONNX INT8 and publish to Hugging Face Hub.

Produces the exact repository layout expected by IronVeil's TokenClassificationNerOnnxDetector:
  - onnx/model.onnx          (opset 14 linear-weight dynamic QUInt8 quantization)
  - config.json              (verified BIO id2label for O, PERSON, ADDRESS)
  - tokenizer files          (tokenizer.json / tokenizer_config.json / spm.model)
  - README.md                (model card with provenance & IronVeil configuration)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ironveil.privacy.ner_token_onnx import _resolve_bio_id2label
from training.ner.schema import ID2LABEL, LABEL2ID
from training.prompt_injection._io import require_module

DEFAULT_ONNX_SUBPATH = Path("onnx") / "model.onnx"
DEFAULT_BASE_MODEL = "microsoft/mdeberta-v3-base"

_NER_PARITY_PROBES: tuple[tuple[str, str], ...] = (
    ("mixed", "Nasabah Arif Budiman berdomisili di Jl. Kenanga No. 14, Jakarta Pusat."),
    ("hard_negative", "Tim admin PT Nusantara Teknologi melakukan audit kepatuhan sistem."),
)


def validate_exported_ner_artifact_dir(artifact_dir: Path) -> dict[int, str]:
    """Fail-closed validation of exported BIO NER ONNX INT8 directory layout before publishing."""
    onnx_file = artifact_dir / DEFAULT_ONNX_SUBPATH
    if not onnx_file.is_file() or onnx_file.stat().st_size == 0:
        raise FileNotFoundError(
            f"Exported ONNX artifact missing or empty: {onnx_file} "
            "(IronVeil expects onnx/model.onnx)."
        )

    id2label = _resolve_bio_id2label(artifact_dir / "config.json")

    if not (artifact_dir / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"Missing tokenizer_config.json in {artifact_dir}")
    if not (artifact_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Missing fast tokenizer file tokenizer.json in {artifact_dir} "
            "(required for offset_mapping in TokenClassificationNerOnnxDetector)."
        )
    return id2label


def build_ner_model_card(
    *,
    repo_id: str,
    base_model: str = DEFAULT_BASE_MODEL,
    train_summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a Hugging Face Hub model card (README.md) for the exported NER ONNX INT8 artifact."""
    val_section = ""
    if train_summary and isinstance(train_summary.get("best_val_metrics"), Mapping):
        metrics = train_summary["best_val_metrics"]
        val_section = (
            "\n## Validation Metrics (Held-out Split)\n\n"
            "| Metric | Value |\n"
            "| :--- | ---: |\n"
            f"| Micro Entity F1 | `{float(metrics.get('f1', 0.0)):.4f}` |\n"
            f"| PERSON Recall | `{float(metrics.get('person_recall', 0.0)):.4f}` |\n"
            f"| ADDRESS Recall | `{float(metrics.get('address_recall', 0.0)):.4f}` |\n"
            f"| Micro Precision | `{float(metrics.get('precision', 0.0)):.4f}` |\n"
            f"| Micro Recall | `{float(metrics.get('recall', 0.0)):.4f}` |\n"
        )

    return f"""---
license: mit
language:
  - id
  - en
base_model: {base_model}
tags:
  - token-classification
  - ner
  - onnx
  - int8
  - mdeberta-v3
  - ironveil
  - privacy
---

# {repo_id}

Multilingual (Indonesian, English, and ID–EN code-switched) BIO token-classification NER model
for `PERSON` and `ADDRESS` **Personal Data**, fine-tuned from `{base_model}` for
[IronVeil](https://github.com/Mettyoutan/ironveil) and exported to ONNX INT8
(`onnx/model.onnx`, opset 14, linear-weight dynamic `QUInt8`).

## Artifact Layout

- `onnx/model.onnx` — Dynamically quantized INT8 ONNX model (`QUInt8`, opset 14).
- `config.json` — Explicit 5-label BIO `id2label`
  (`O`, `B-PERSON`, `I-PERSON`, `B-ADDRESS`, `I-ADDRESS`).
- Fast tokenizer files (`tokenizer.json`, `tokenizer_config.json`, `spm.model`, etc.).
{val_section}
## Usage in IronVeil

```bash
NER_ONNX_ENABLED=true
NER_ONNX_BACKEND=token_classification
NER_ONNX_MODEL_ID={repo_id}
NER_ONNX_THRESHOLD=0.50
```

Air-gapped deployments can download this repository once and point `NER_ONNX_MODEL_PATH`
to the local directory instead.
"""


def export_ner_checkpoint_to_onnx_int8(
    *,
    checkpoint_dir: Path,
    output_dir: Path,
    opset: int = 14,
    max_length: int = 384,
    min_token_agreement: float = 0.90,
) -> dict[str, Any]:
    """Export a PyTorch token-classification checkpoint to opset 14 dynamic QUInt8 ONNX."""
    torch = require_module("torch")
    np = require_module("numpy")
    transformers = require_module("transformers")
    require_module("onnx")
    ort = require_module("onnxruntime")
    ort_quant = require_module("onnxruntime.quantization")

    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = output_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(checkpoint_dir), use_fast=True)
    model = transformers.AutoModelForTokenClassification.from_pretrained(str(checkpoint_dir))
    model.eval()
    model.to("cpu")

    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID
    model.config.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    sample_inputs = tokenizer(
        _NER_PARITY_PROBES[0][1],
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    input_names = [
        k for k in ("input_ids", "attention_mask", "token_type_ids") if k in sample_inputs
    ]
    dummy_args = tuple(sample_inputs[k] for k in input_names)
    dynamic_axes: dict[str, dict[int, str]] = {
        name: {0: "batch_size", 1: "sequence_length"} for name in input_names
    }
    dynamic_axes["logits"] = {0: "batch_size", 1: "sequence_length"}

    final_onnx = output_dir / DEFAULT_ONNX_SUBPATH
    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "model_fp32.onnx"
        torch.onnx.export(
            model,
            dummy_args,
            str(fp32_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
        fp32_size_mb = fp32_path.stat().st_size / (1024 * 1024)

        ort_quant.quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(final_onnx),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=ort_quant.QuantType.QUInt8,
        )

    int8_size_mb = final_onnx.stat().st_size / (1024 * 1024)

    # PyTorch vs ONNX INT8 token-prediction parity check
    session = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    ort_input_names = {inp.name for inp in session.get_inputs()}

    parity_results: list[dict[str, Any]] = []
    for probe_name, text in _NER_PARITY_PROBES:
        pt_enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        with torch.no_grad():
            pt_logits = model(**pt_enc).logits[0].cpu().numpy()
        pt_preds = np.argmax(pt_logits, axis=-1)

        np_enc = tokenizer(text, return_tensors="np", truncation=True, max_length=max_length)
        feeds = {
            name: np.asarray(val, dtype=np.int64)
            for name, val in np_enc.items()
            if name in ort_input_names
        }
        ort_logits = np.asarray(session.run(None, feeds)[0])[0]
        ort_preds = np.argmax(ort_logits, axis=-1)

        agreement = float(np.mean(pt_preds == ort_preds))
        parity_results.append(
            {
                "probe": probe_name,
                "token_count": int(len(pt_preds)),
                "token_agreement": round(agreement, 4),
            }
        )
        if agreement < min_token_agreement:
            raise ValueError(
                f"ONNX INT8 parity check failed on probe '{probe_name}': "
                f"token agreement {agreement:.4f} < {min_token_agreement:.4f}."
            )

    validated_id2label = validate_exported_ner_artifact_dir(output_dir)
    return {
        "onnx_file": str(final_onnx),
        "opset": opset,
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "id2label": {str(k): v for k, v in validated_id2label.items()},
        "parity": parity_results,
    }


def publish_ner_artifact_to_hub(
    *,
    artifact_dir: Path,
    repo_id: str,
    private: bool = False,
    token: str | None = None,
) -> str:
    """Validate and upload the exported NER ONNX INT8 artifact directory to Hugging Face Hub."""
    validate_exported_ner_artifact_dir(artifact_dir)
    hf_hub = require_module("huggingface_hub")
    resolved_token = token or os.environ.get("HF_TOKEN")
    if not resolved_token:
        raise ValueError("HF_TOKEN is required to publish to Hugging Face Hub.")

    api = hf_hub.HfApi(token=resolved_token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(artifact_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload IronVeil Track B.2 BIO NER ONNX INT8 model",
    )
    return f"https://huggingface.co/{repo_id}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export fine-tuned BIO NER checkpoint to ONNX INT8 and optionally publish to HF Hub."
        )
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, default="Metiutan/ironveil-mdeberta-v3-ner-v2")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-summary", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--min-token-agreement", type=float, default=0.90)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--private", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = export_ner_checkpoint_to_onnx_int8(
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
            opset=args.opset,
            max_length=args.max_length,
            min_token_agreement=args.min_token_agreement,
        )
        train_summary: dict[str, Any] | None = None
        if args.train_summary is not None and args.train_summary.is_file():
            train_summary = json.loads(args.train_summary.read_text(encoding="utf-8"))

        card = build_ner_model_card(
            repo_id=args.repo_id,
            base_model=args.base_model,
            train_summary=train_summary,
        )
        (args.output_dir / "README.md").write_text(card, encoding="utf-8")

        if args.push_to_hub:
            url = publish_ner_artifact_to_hub(
                artifact_dir=args.output_dir,
                repo_id=args.repo_id,
                private=args.private,
            )
            report["hub_url"] = url
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
