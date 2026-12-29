"""Reproducible mDeBERTa-v3-base (or IndoBERT fallback) BIO NER fine-tuning CLI (Colab T4).

Enforces IronVeil's zero-leakage gate against frozen benchmark datasets before training,
writes explicit 5-label BIO mappings (O, B-PERSON, I-PERSON, B-ADDRESS, I-ADDRESS) into
config.json, and saves the best checkpoint (selected by validation micro entity F1) plus
training_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from training.ner.schema import (
    ID2LABEL,
    LABEL2ID,
    NerSample,
    align_char_spans_to_bio_labels,
    compute_bio_entity_metrics,
    parse_ner_sample,
)
from training.prompt_injection._io import iter_jsonl_objects, require_module
from training.prompt_injection.leakage import (
    DEFAULT_BENCHMARK_DIR,
    check_zero_leakage,
    load_candidate_records,
    load_frozen_benchmark_references,
)

DEFAULT_BASE_MODEL = "microsoft/mdeberta-v3-base"
DEFAULT_TRAIN_FILE = Path("training/data/ner_v2/train.jsonl")
DEFAULT_VAL_FILE = Path("training/data/ner_v2/val.jsonl")
DEFAULT_OUTPUT_DIR = Path("training/artifacts/mdeberta_v3_ner_ckpt")


@dataclass(frozen=True)
class NerTrainingConfig:
    """Hyperparameters for Track B.2 BIO token-classification fine-tuning."""

    base_model: str = DEFAULT_BASE_MODEL
    max_length: int = 384
    epochs: int = 5
    train_batch_size: int = 8
    eval_batch_size: int = 16
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    fp16: bool = False
    gradient_checkpointing: bool = False


def _load_ner_split(path: Path) -> list[NerSample]:
    samples: list[NerSample] = []
    for line_no, row in iter_jsonl_objects(path):
        samples.append(parse_ner_sample(row, fallback_id=f"{path.name}:{line_no}"))
    if not samples:
        raise ValueError(f"NER dataset split is empty: {path}")
    return samples


def run_ner_training(
    *,
    train_file: Path,
    val_file: Path,
    output_dir: Path,
    config: NerTrainingConfig,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    skip_leakage_check: bool = False,
) -> dict[str, Any]:
    """Run leak-checked BIO token-classification fine-tuning and save the best checkpoint."""
    if not skip_leakage_check:
        benchmarks = load_frozen_benchmark_references([benchmark_dir])
        candidates = load_candidate_records(train_file, split="train") + load_candidate_records(
            val_file, split="val"
        )
        leakage_report = check_zero_leakage(candidates, benchmarks, check_cross_split=True)
        if not leakage_report.passed:
            raise ValueError(
                f"ZERO-LEAKAGE GATE FAILED before NER training: "
                f"{len(leakage_report.violations)} violation(s) detected."
            )

    torch = require_module("torch")
    np = require_module("numpy")
    hf_datasets = require_module("datasets")
    transformers = require_module("transformers")

    transformers.set_seed(config.seed)
    train_samples = _load_ner_split(train_file)
    val_samples = _load_ner_split(val_file)

    tokenizer = transformers.AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    model = transformers.AutoModelForTokenClassification.from_pretrained(
        config.base_model,
        num_labels=len(ID2LABEL),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _encode_samples(samples: Sequence[NerSample]) -> Any:
        rows: list[dict[str, Any]] = []
        for sample in samples:
            encoded = tokenizer(
                sample.text,
                truncation=True,
                max_length=config.max_length,
                return_offsets_mapping=True,
            )
            offsets = [(int(s), int(e)) for s, e in encoded.pop("offset_mapping")]
            encoded["labels"] = align_char_spans_to_bio_labels(sample.text, offsets, sample.spans)
            rows.append(dict(encoded))
        return hf_datasets.Dataset.from_list(rows)

    train_ds = _encode_samples(train_samples)
    val_ds = _encode_samples(val_samples)

    def _compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return compute_bio_entity_metrics(labels.tolist(), preds.tolist())

    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / "trainer_runs"
    training_args = transformers.TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=bool(config.fp16 and torch.cuda.is_available()),
        logging_steps=25,
        report_to="none",
        seed=config.seed,
        data_seed=config.seed,
    )

    collator = transformers.DataCollatorForTokenClassification(tokenizer=tokenizer)
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    model.config.id2label = ID2LABEL
    model.config.label2id = LABEL2ID
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    summary: dict[str, Any] = {
        "config": asdict(config),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "best_checkpoint_dir": str(best_dir),
        "best_val_metrics": {
            k.removeprefix("eval_"): float(v)
            for k, v in eval_metrics.items()
            if isinstance(v, int | float)
        },
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune mDeBERTa-v3-base (or IndoBERT fallback) for Layer 2 BIO NER."
    )
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--skip-leakage-check", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = NerTrainingConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        epochs=args.epochs,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        seed=args.seed,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    try:
        summary = run_ner_training(
            train_file=args.train_file,
            val_file=args.val_file,
            output_dir=args.output_dir,
            config=config,
            benchmark_dir=args.benchmark_dir,
            skip_leakage_check=args.skip_leakage_check,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    metrics = summary["best_val_metrics"]
    print(
        f"NER training complete -> {summary['best_checkpoint_dir']} "
        f"(val F1={metrics.get('f1', 0.0):.4f}, "
        f"PERSON R={metrics.get('person_recall', 0.0):.4f}, "
        f"ADDRESS R={metrics.get('address_recall', 0.0):.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
