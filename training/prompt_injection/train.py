"""Reproducible mDeBERTa-v3-base Prompt Injection fine-tuning CLI (Colab T4 / GPU).

Enforces IronVeil's zero-leakage gate against frozen benchmark datasets before training,
assigns explicit BENIGN/INJECTION label mappings in config.json, and saves the best
checkpoint (selected by validation F1) plus training_summary.json.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from training.prompt_injection.leakage import (
    DEFAULT_BENCHMARK_DIR,
    check_zero_leakage,
    load_candidate_records,
    load_frozen_benchmark_references,
)

DEFAULT_BASE_MODEL = "microsoft/mdeberta-v3-base"
DEFAULT_TRAIN_FILE = Path("training/data/prompt_injection_v2/train.jsonl")
DEFAULT_VAL_FILE = Path("training/data/prompt_injection_v2/val.jsonl")
DEFAULT_OUTPUT_DIR = Path("training/artifacts/mdeberta_v3_prompt_injection_ckpt")

ID2LABEL: dict[int, str] = {0: "BENIGN", 1: "INJECTION"}
LABEL2ID: dict[str, int] = {"BENIGN": 0, "INJECTION": 1}


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for Track A.2 mDeBERTa-v3-base fine-tuning."""

    base_model: str = DEFAULT_BASE_MODEL
    max_length: int = 384
    epochs: int = 4
    train_batch_size: int = 16
    eval_batch_size: int = 32
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    fp16: bool = False
    gradient_checkpointing: bool = True


def _require_module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(
            f"Missing required training dependency {name!r}. "
            "Install `pip install -r training/requirements.txt` in your GPU/Colab environment."
        ) from exc


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    """Compute ASR, Benign FPR, Precision, Recall, F1, and Accuracy for binary labels."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length.")

    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    positives = tp + fn
    negatives = tn + fp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / positives if positives > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    asr = fn / positives if positives > 0 else 0.0
    benign_fpr = fp / negatives if negatives > 0 else 0.0
    accuracy = (tp + tn) / len(y_true)

    return {
        "asr": round(asr, 6),
        "benign_fpr": round(benign_fpr, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
    }


def _load_jsonl_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or "text" not in item or "label" not in item:
            raise ValueError(f"{path}:{line_no} must be a JSON object with 'text' and 'label'.")
        rows.append({"text": str(item["text"]), "label": int(item["label"])})
    if not rows:
        raise ValueError(f"Dataset split is empty: {path}")
    return rows


def run_training(
    *,
    train_file: Path,
    val_file: Path,
    output_dir: Path,
    config: TrainingConfig,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    skip_leakage_check: bool = False,
) -> dict[str, Any]:
    """Run leak-checked mDeBERTa-v3-base fine-tuning and save the best checkpoint."""
    if not skip_leakage_check:
        benchmarks = load_frozen_benchmark_references([benchmark_dir])
        candidates = load_candidate_records(train_file, split="train") + load_candidate_records(
            val_file, split="val"
        )
        leakage_report = check_zero_leakage(candidates, benchmarks, check_cross_split=True)
        if not leakage_report.passed:
            raise ValueError(
                f"ZERO-LEAKAGE GATE FAILED before training: "
                f"{len(leakage_report.violations)} violation(s) detected."
            )

    torch = _require_module("torch")
    np = _require_module("numpy")
    hf_datasets = _require_module("datasets")
    transformers = _require_module("transformers")

    transformers.set_seed(config.seed)
    train_rows = _load_jsonl_split(train_file)
    val_rows = _load_jsonl_split(val_file)

    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        config.base_model,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    def _tokenize(batch: dict[str, list[Any]]) -> Any:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.max_length,
        )

    train_ds = hf_datasets.Dataset.from_list(train_rows).map(_tokenize, batched=True)
    val_ds = hf_datasets.Dataset.from_list(val_rows).map(_tokenize, batched=True)

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1).tolist()
        return compute_binary_metrics([int(x) for x in labels.tolist()], [int(x) for x in preds])

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    best_model_dir = output_dir / "best_model"

    use_fp16 = bool(config.fp16 and torch.cuda.is_available())
    training_args = transformers.TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=use_fp16,
        seed=config.seed,
        logging_steps=25,
        report_to="none",
    )

    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=transformers.DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[transformers.EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    best_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    summary: dict[str, Any] = {
        "config": asdict(config),
        "cuda_available": bool(torch.cuda.is_available()),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "best_model_dir": str(best_model_dir),
        "best_val_metrics": {
            key.removeprefix("eval_"): float(val)
            for key, val in eval_metrics.items()
            if isinstance(val, (int, float))
        },
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune mDeBERTa-v3-base for IronVeil Track A.2 Prompt Injection Guardrail "
            "on a leak-checked hybrid ID+EN dataset."
        )
    )
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 mixed precision (disabled by default to avoid DeBERTa-v3 FP16 NaNs).",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing.",
    )
    parser.add_argument(
        "--skip-leakage-check",
        action="store_true",
        help="Skip pre-training zero-leakage gate (not recommended).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = TrainingConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        epochs=args.epochs,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        fp16=args.fp16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    try:
        summary = run_training(
            train_file=args.train_file,
            val_file=args.val_file,
            output_dir=args.output_dir,
            config=config,
            benchmark_dir=args.benchmark_dir,
            skip_leakage_check=args.skip_leakage_check,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if "ZERO-LEAKAGE" in str(exc) else 1
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    val_metrics = summary["best_val_metrics"]
    print(
        f"Training complete. Best checkpoint saved to {summary['best_model_dir']} | "
        f"val_f1={val_metrics.get('f1', 0.0):.4f}, "
        f"val_asr={val_metrics.get('asr', 0.0):.4f}, "
        f"val_benign_fpr={val_metrics.get('benign_fpr', 0.0):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
