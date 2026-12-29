"""Build leak-checked hybrid Indonesian + English NER dataset (train/val JSONL + manifest).

Combines IronVeil's deterministic synthetic PERSON/ADDRESS/hard-negative corpus with
optional public Hugging Face NER datasets (WikiANN `id`/`en` PER-only spans, leaving
non-address LOC/ORG as O to prevent Hard-Neg FPR inflation), and enforces the automated
zero-leakage gate against all frozen benchmarks/datasets/*.jsonl files before writing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from training.ner.schema import NerLanguage, NerSample, NerSpan, validate_ner_spans
from training.ner.synthetic_corpus import generate_synthetic_ner_corpus
from training.prompt_injection._io import require_module
from training.prompt_injection.leakage import (
    DEFAULT_BENCHMARK_DIR,
    CandidateRecord,
    check_zero_leakage,
    load_frozen_benchmark_references,
    normalize_text,
)

DEFAULT_OUTPUT_DIR = Path("training/data/ner_v2")


def _tokens_and_bio_to_per_sample(
    *,
    sample_id: str,
    tokens: Sequence[str],
    ner_tags: Sequence[int],
    tag_names: Sequence[str],
    language: str,
    source: str,
) -> NerSample | None:
    """Convert a WikiANN/IndoNLU token+BIO row into a NerSample keeping only PER -> PERSON."""
    if not tokens or len(tokens) != len(ner_tags) or len(tokens) < 4:
        return None

    parts: list[str] = []
    token_offsets: list[tuple[int, int]] = []
    cursor = 0
    for idx, tok in enumerate(tokens):
        cleaned = str(tok).strip()
        if not cleaned:
            return None
        if idx > 0:
            parts.append(" ")
            cursor += 1
        start = cursor
        end = start + len(cleaned)
        parts.append(cleaned)
        token_offsets.append((start, end))
        cursor = end

    text = "".join(parts)
    if len(text) < 20 or len(text) > 400:
        return None

    spans: list[NerSpan] = []
    cur_start: int | None = None
    cur_end: int = 0

    for (t_start, t_end), tag_idx in zip(token_offsets, ner_tags, strict=True):
        if tag_idx < 0 or tag_idx >= len(tag_names):
            return None
        tag = str(tag_names[tag_idx]).upper()
        if tag in ("B-PER", "B-PERSON"):
            if cur_start is not None:
                spans.append(
                    NerSpan(
                        entity_type="PERSON",
                        start=cur_start,
                        end=cur_end,
                        text=text[cur_start:cur_end],
                    )
                )
            cur_start = t_start
            cur_end = t_end
        elif tag in ("I-PER", "I-PERSON"):
            if cur_start is None:
                cur_start = t_start
            cur_end = t_end
        else:
            if cur_start is not None:
                spans.append(
                    NerSpan(
                        entity_type="PERSON",
                        start=cur_start,
                        end=cur_end,
                        text=text[cur_start:cur_end],
                    )
                )
                cur_start = None

    if cur_start is not None:
        spans.append(
            NerSpan(
                entity_type="PERSON",
                start=cur_start,
                end=cur_end,
                text=text[cur_start:cur_end],
            )
        )

    if not spans:
        return None

    validated = validate_ner_spans(text, spans, sample_id=sample_id)
    lang: NerLanguage = "en" if language == "en" else "id"
    return NerSample(
        sample_id=sample_id,
        text=text,
        spans=validated,
        language=lang,
        category="public_per",
        source=source,
    )


def _load_public_indonlu_per(
    *,
    max_samples: int = 1500,
    seed: int = 42,
) -> list[NerSample]:
    """Load IndoNLU `nerp` PER-only samples if available in the active datasets environment."""
    if max_samples <= 0:
        return []
    hf_datasets = require_module("datasets")
    rng = random.Random(seed)
    try:
        ds = hf_datasets.load_dataset("indonlp/indonlu", "nerp", split="train")
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"Note: Skipping IndoNLU nerp public dataset ({type(exc).__name__}); "
            "using WikiANN + synthetic corpus.",
            file=sys.stderr,
        )
        return []

    tag_feature = ds.features["ner_tags"].feature
    tag_names = list(getattr(tag_feature, "names", []))
    if not tag_names:
        return []

    samples: list[NerSample] = []
    for idx, row in enumerate(ds):
        sample = _tokens_and_bio_to_per_sample(
            sample_id=f"indonlu_nerp_{idx:06d}",
            tokens=row["tokens"],
            ner_tags=row["ner_tags"],
            tag_names=tag_names,
            language="id",
            source="indonlu:nerp",
        )
        if sample is not None:
            samples.append(sample)

    rng.shuffle(samples)
    return samples[:max_samples]


def _load_public_wikiann_per(
    *,
    max_id_samples: int = 2000,
    max_en_samples: int = 600,
    seed: int = 42,
) -> list[NerSample]:
    """Load WikiANN `id` and `en` PER-only samples (non-address LOC/ORG mapped to O)."""
    hf_datasets = require_module("datasets")
    rng = random.Random(seed)
    collected: list[NerSample] = []

    for lang_code, limit in (("id", max_id_samples), ("en", max_en_samples)):
        if limit <= 0:
            continue
        ds = hf_datasets.load_dataset("wikiann", lang_code, split="train")
        tag_feature = ds.features["ner_tags"].feature
        tag_names = list(getattr(tag_feature, "names", []))
        if not tag_names:
            continue

        lang_samples: list[NerSample] = []
        for idx, row in enumerate(ds):
            sample = _tokens_and_bio_to_per_sample(
                sample_id=f"wikiann_{lang_code}_{idx:06d}",
                tokens=row["tokens"],
                ner_tags=row["ner_tags"],
                tag_names=tag_names,
                language=lang_code,
                source=f"wikiann:{lang_code}",
            )
            if sample is not None:
                lang_samples.append(sample)

        rng.shuffle(lang_samples)
        collected.extend(lang_samples[:limit])

    return collected


def _stratified_split(
    samples: Sequence[NerSample],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[NerSample], list[NerSample]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[NerSample]] = defaultdict(list)
    for sample in samples:
        buckets[(sample.category, sample.language)].append(sample)

    train: list[NerSample] = []
    val: list[NerSample] = []
    for key in sorted(buckets):
        items = buckets[key]
        rng.shuffle(items)
        val_count = max(1, int(round(len(items) * val_ratio))) if len(items) >= 2 else 0
        val.extend(items[:val_count])
        train.extend(items[val_count:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _write_jsonl(path: Path, samples: Sequence[NerSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json_dict(), ensure_ascii=False) + "\n")


def build_ner_dataset(
    *,
    output_dir: Path,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
    val_ratio: float = 0.12,
    seed: int = 42,
    skip_public: bool = False,
    max_public_id: int = 2000,
    max_public_en: int = 600,
    extra_samples: Sequence[NerSample] = (),
) -> dict[str, Any]:
    """Assemble, deduplicate, leak-check, and write train/val NER JSONL splits."""
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be in (0.0, 0.5).")

    raw_samples: list[NerSample] = list(generate_synthetic_ner_corpus(seed=seed))
    if not skip_public:
        raw_samples.extend(_load_public_indonlu_per(max_samples=max_public_id, seed=seed))
        raw_samples.extend(
            _load_public_wikiann_per(
                max_id_samples=max_public_id,
                max_en_samples=max_public_en,
                seed=seed,
            )
        )
    raw_samples.extend(extra_samples)

    # Deduplicate by normalized text before splitting
    deduped: list[NerSample] = []
    seen_norms: set[str] = set()
    for sample in raw_samples:
        norm = normalize_text(sample.text)
        if not norm or norm in seen_norms:
            continue
        seen_norms.add(norm)
        deduped.append(sample)

    train_samples, val_samples = _stratified_split(deduped, val_ratio=val_ratio, seed=seed)

    # Automated zero-leakage gate against ALL frozen benchmarks (v1, v2 synthetic, v2 holdout)
    benchmarks = load_frozen_benchmark_references([benchmark_dir])
    candidates = [
        CandidateRecord(split="train", sample_id=s.sample_id, text=s.text) for s in train_samples
    ] + [CandidateRecord(split="val", sample_id=s.sample_id, text=s.text) for s in val_samples]

    leakage_report = check_zero_leakage(candidates, benchmarks, check_cross_split=True)
    if not leakage_report.passed:
        raise ValueError(
            f"ZERO-LEAKAGE GATE FAILED: {len(leakage_report.violations)} violation(s) "
            f"against {leakage_report.checked_benchmarks} frozen benchmark records."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "train.jsonl", train_samples)
    _write_jsonl(output_dir / "val.jsonl", val_samples)

    def _split_stats(rows: Sequence[NerSample]) -> dict[str, Any]:
        entity_counts: Counter[str] = Counter()
        for row in rows:
            for span in row.spans:
                entity_counts[span.entity_type] += 1
        return {
            "total": len(rows),
            "by_category": dict(sorted(Counter(r.category for r in rows).items())),
            "by_language": dict(sorted(Counter(r.language for r in rows).items())),
            "by_source": dict(sorted(Counter(r.source for r in rows).items())),
            "entity_spans": dict(sorted(entity_counts.items())),
        }

    manifest: dict[str, Any] = {
        "seed": seed,
        "val_ratio": val_ratio,
        "skip_public": skip_public,
        "benchmark_dir": str(benchmark_dir),
        "zero_leakage_gate": {
            "passed": True,
            "checked_candidates": leakage_report.checked_candidates,
            "checked_benchmarks": leakage_report.checked_benchmarks,
            "violations": 0,
        },
        "train": _split_stats(train_samples),
        "val": _split_stats(val_samples),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build leak-checked Indonesian + English Layer 2 NER dataset (PERSON & ADDRESS) "
            "and verify zero overlap with frozen benchmarks/datasets/*.jsonl."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-public",
        action="store_true",
        help="Generate synthetic-only dataset offline without downloading public HF datasets.",
    )
    parser.add_argument("--max-public-id", type=int, default=2000)
    parser.add_argument("--max-public-en", type=int, default=600)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = build_ner_dataset(
            output_dir=args.output_dir,
            benchmark_dir=args.benchmark_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            skip_public=args.skip_public,
            max_public_id=args.max_public_id,
            max_public_en=args.max_public_en,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"NER dataset built at {args.output_dir}: "
        f"train={manifest['train']['total']}, val={manifest['val']['total']}, "
        f"zero_leakage=PASSED ({manifest['zero_leakage_gate']['checked_benchmarks']} benchmarks)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
