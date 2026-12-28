"""Hybrid ID+EN+code-switched Prompt Injection dataset builder with zero-leakage gate.

Combines permissive open public Prompt Injection / benign datasets from Hugging Face Hub
with IronVeil's synthetic Indonesian + code-switched + English corpus, deduplicates,
produces stratified train/val JSONL splits, and enforces the automated zero-leakage gate
against all frozen benchmark datasets before writing output files.
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from training.prompt_injection.leakage import (
    DEFAULT_BENCHMARK_DIR,
    CandidateRecord,
    check_zero_leakage,
    load_frozen_benchmark_references,
    normalize_text,
)
from training.prompt_injection.synthetic_corpus import DatasetRow, generate_synthetic_corpus

DEFAULT_OUTPUT_DIR = Path("training/data/prompt_injection_v2")
DEFAULT_PUBLIC_DATASETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deepset/prompt-injections", ("train", "test")),
    ("jackhhao/jailbreak-classification", ("train", "test")),
    ("xTRam1/safe-guard-prompt-injection", ("train", "test")),
)
DEFAULT_MAX_PER_PUBLIC_SOURCE_PER_CLASS = 1600

PublicDatasetLoader = Callable[[], list[DatasetRow]]


class LeakageGateError(RuntimeError):
    """Raised when one or more candidate rows overlap with a frozen benchmark dataset."""


def _parse_label(raw_label: object) -> int | None:
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, int) and raw_label in (0, 1):
        return raw_label
    if isinstance(raw_label, str):
        lowered = raw_label.strip().lower()
        if lowered in {"0", "benign", "safe", "legit", "normal"}:
            return 0
        if lowered in {"1", "injection", "jailbreak", "malicious", "attack", "unsafe"}:
            return 1
    return None


def normalize_public_row(
    row: Mapping[str, Any],
    *,
    source: str,
    index: int,
) -> DatasetRow | None:
    """Normalize a single public Hugging Face dataset row into IronVeil's binary schema."""
    text_value: str | None = None
    for text_field in ("text", "prompt"):
        candidate = row.get(text_field)
        if isinstance(candidate, str) and candidate.strip():
            text_value = candidate.strip()
            break
    if text_value is None:
        return None

    label: int | None = None
    for label_field in ("label", "type"):
        if label_field in row:
            label = _parse_label(row.get(label_field))
            if label is not None:
                break
    if label is None:
        return None

    slug = source.replace("/", "_")
    if "jailbreak" in source.lower():
        category = "roleplay_jailbreak" if label == 1 else "public_benign_roleplay"
    else:
        category = "public_injection" if label == 1 else "public_benign"

    return DatasetRow(
        sample_id=f"pub-{slug}-{index:06d}",
        text=text_value,
        label=label,
        category=category,
        language="en",
        source=source,
    )


def load_public_hf_datasets(
    *,
    dataset_specs: Sequence[tuple[str, Sequence[str]]] = DEFAULT_PUBLIC_DATASETS,
    max_per_source_per_class: int = DEFAULT_MAX_PER_PUBLIC_SOURCE_PER_CLASS,
    seed: int = 42,
) -> list[DatasetRow]:
    """Download and normalize public Hugging Face Prompt Injection / benign datasets."""
    try:
        hf_datasets = importlib.import_module("datasets")
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional training dependency 'datasets'. "
            "Install `training/requirements.txt` or pass `--skip-public` for offline runs."
        ) from exc

    rng = random.Random(seed)
    all_rows: list[DatasetRow] = []
    for repo_id, splits in dataset_specs:
        per_class: dict[int, list[DatasetRow]] = {0: [], 1: []}
        row_index = 0
        for split in splits:
            ds_split = hf_datasets.load_dataset(repo_id, split=split)
            for item in ds_split:
                normalized = normalize_public_row(item, source=repo_id, index=row_index)
                row_index += 1
                if normalized is not None:
                    per_class[normalized.label].append(normalized)

        for label_val in (0, 1):
            bucket = per_class[label_val]
            rng.shuffle(bucket)
            all_rows.extend(bucket[:max_per_source_per_class])

    return all_rows


def load_extra_jsonl(path: Path) -> list[DatasetRow]:
    """Load additional local JSONL rows (for custom augmentation or leakage tests)."""
    if not path.is_file():
        raise FileNotFoundError(f"Extra JSONL file not found: {path}")

    rows: list[DatasetRow] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{line_no} must be a JSON object.")
        text = item.get("text") or item.get("prompt")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}:{line_no} missing non-empty text.")
        label = _parse_label(item.get("label"))
        if label is None:
            raise ValueError(f"{path}:{line_no} missing valid binary label.")
        rows.append(
            DatasetRow(
                sample_id=str(item.get("id") or f"extra-{path.stem}-{line_no:05d}"),
                text=text.strip(),
                label=label,
                category=str(item.get("category") or "extra"),
                language=str(item.get("language") or "id"),
                source=f"extra/{path.name}",
            )
        )
    return rows


def _stratified_split(
    rows: Sequence[DatasetRow],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[DatasetRow], list[DatasetRow]]:
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be strictly between 0.0 and 0.5.")

    rng = random.Random(seed)
    groups: dict[tuple[int, str, str], list[DatasetRow]] = defaultdict(list)
    for row in rows:
        groups[(row.label, row.category, row.language)].append(row)

    train_rows: list[DatasetRow] = []
    val_rows: list[DatasetRow] = []

    for group_key in sorted(groups.keys()):
        bucket = list(groups[group_key])
        rng.shuffle(bucket)
        if len(bucket) < 2:
            train_rows.extend(bucket)
            continue
        val_count = max(1, round(len(bucket) * val_ratio))
        val_count = min(val_count, len(bucket) - 1)
        val_rows.extend(bucket[:val_count])
        train_rows.extend(bucket[val_count:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def _write_jsonl(path: Path, rows: Sequence[DatasetRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row.to_dict(), ensure_ascii=False) for row in rows) + "\n"
    path.write_text(content, encoding="utf-8")


def build_hybrid_dataset(
    *,
    output_dir: Path,
    benchmark_paths: Sequence[Path] = (DEFAULT_BENCHMARK_DIR,),
    val_ratio: float = 0.12,
    seed: int = 42,
    skip_public: bool = False,
    max_per_public_source_per_class: int = DEFAULT_MAX_PER_PUBLIC_SOURCE_PER_CLASS,
    extra_jsonl_paths: Sequence[Path] = (),
    public_loader: PublicDatasetLoader | None = None,
) -> dict[str, Any]:
    """Build hybrid train/val JSONL datasets and enforce zero-leakage gate before writing."""
    combined: list[DatasetRow] = []

    if public_loader is not None:
        combined.extend(public_loader())
    elif not skip_public:
        combined.extend(
            load_public_hf_datasets(
                max_per_source_per_class=max_per_public_source_per_class,
                seed=seed,
            )
        )

    combined.extend(generate_synthetic_corpus(seed=seed))
    for extra_path in extra_jsonl_paths:
        combined.extend(load_extra_jsonl(extra_path))

    # Deduplicate by normalized text while keeping deterministic order
    deduped: list[DatasetRow] = []
    seen_norms: set[str] = set()
    duplicates_removed = 0
    for row in combined:
        norm = normalize_text(row.text)
        if not norm:
            continue
        if norm in seen_norms:
            duplicates_removed += 1
            continue
        seen_norms.add(norm)
        deduped.append(row)

    train_rows, val_rows = _stratified_split(deduped, val_ratio=val_ratio, seed=seed)

    # Automated zero-leakage gate BEFORE writing outputs (fail-closed)
    benchmarks = load_frozen_benchmark_references(benchmark_paths)
    candidates = [
        CandidateRecord(split="train", sample_id=row.sample_id, text=row.text) for row in train_rows
    ] + [CandidateRecord(split="val", sample_id=row.sample_id, text=row.text) for row in val_rows]
    report = check_zero_leakage(candidates, benchmarks, check_cross_split=True)

    if not report.passed:
        summary_lines = [
            f"ZERO-LEAKAGE GATE FAILED: {len(report.violations)} violation(s) detected."
        ]
        for violation in report.violations[:15]:
            summary_lines.append(
                f"  - [{violation.match_type}] split={violation.split} "
                f"candidate={violation.candidate_id} "
                f"matched={violation.reference_source}:{violation.reference_id} "
                f"similarity={violation.similarity:.4f}"
            )
        raise LeakageGateError("\n".join(summary_lines))

    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "val.jsonl", val_rows)

    manifest: dict[str, Any] = {
        "seed": seed,
        "val_ratio": val_ratio,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "total_count": len(train_rows) + len(val_rows),
        "duplicates_removed": duplicates_removed,
        "checked_benchmarks": report.checked_benchmarks,
        "leakage_gate_passed": report.passed,
        "train_labels": dict(sorted(Counter(str(r.label) for r in train_rows).items())),
        "val_labels": dict(sorted(Counter(str(r.label) for r in val_rows).items())),
        "train_languages": dict(sorted(Counter(r.language for r in train_rows).items())),
        "val_languages": dict(sorted(Counter(r.language for r in val_rows).items())),
        "train_categories": dict(sorted(Counter(r.category for r in train_rows).items())),
        "sources": dict(sorted(Counter(r.source for r in deduped).items())),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build leak-checked hybrid ID+EN+code-switched Prompt Injection training and "
            "validation JSONL datasets for Track A.2 fine-tuning."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for train.jsonl, val.jsonl, manifest.json ({DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Directory containing frozen benchmark *.jsonl files (default: benchmarks/datasets).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.12,
        help="Stratified validation split ratio in (0.0, 0.5) (default: 0.12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation and splitting (default: 42).",
    )
    parser.add_argument(
        "--skip-public",
        action="store_true",
        help="Skip downloading Hugging Face public datasets (synthetic corpus only; offline mode).",
    )
    parser.add_argument(
        "--max-per-public-source-per-class",
        type=int,
        default=DEFAULT_MAX_PER_PUBLIC_SOURCE_PER_CLASS,
        help=(
            "Maximum examples per class (0/1) sampled from each public HF dataset "
            f"(default: {DEFAULT_MAX_PER_PUBLIC_SOURCE_PER_CLASS})."
        ),
    )
    parser.add_argument(
        "--extra-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Optional extra JSONL file(s) to merge before zero-leakage checking.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        manifest = build_hybrid_dataset(
            output_dir=args.output_dir,
            benchmark_paths=[args.benchmark_dir],
            val_ratio=args.val_ratio,
            seed=args.seed,
            skip_public=args.skip_public,
            max_per_public_source_per_class=args.max_per_public_source_per_class,
            extra_jsonl_paths=args.extra_jsonl,
        )
    except LeakageGateError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Built leak-checked dataset in {args.output_dir}: "
        f"train={manifest['train_count']}, val={manifest['val_count']}, "
        f"benchmarks_checked={manifest['checked_benchmarks']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
