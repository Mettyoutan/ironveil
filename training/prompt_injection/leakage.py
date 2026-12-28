"""Automated zero-leakage gate verifying training/validation sets against frozen benchmarks.

Rejects exact normalized duplicates, substring containment (e.g. a benchmark payload
wrapped in a template), high n-gram Jaccard near-duplicates, and cross-split train/val
duplicates. Never prints raw text in diagnostics to uphold IronVeil's non-PII logging standard.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BENCHMARK_DIR = Path("benchmarks/datasets")
_NON_ALNUM_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BenchmarkReference:
    """Single frozen benchmark item loaded for zero-leakage verification."""

    source_file: str
    sample_id: str
    text: str


@dataclass(frozen=True)
class CandidateRecord:
    """Single training or validation candidate checked by the zero-leakage gate."""

    split: str
    sample_id: str
    text: str


@dataclass(frozen=True)
class LeakageViolation:
    """Structured non-PII leakage violation record (IDs, sources, match type, similarity)."""

    split: str
    candidate_id: str
    reference_source: str
    reference_id: str
    match_type: str
    similarity: float


@dataclass(frozen=True)
class LeakageReport:
    """Summary of zero-leakage verification across candidate records and frozen benchmarks."""

    checked_candidates: int
    checked_benchmarks: int
    violations: tuple[LeakageViolation, ...]

    @property
    def passed(self) -> bool:
        return len(self.violations) == 0


def normalize_text(text: str) -> str:
    """Normalize text for case/punctuation/whitespace-invariant duplicate detection."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _word_ngrams(normalized: str, n: int) -> frozenset[str]:
    tokens = normalized.split()
    if len(tokens) < n:
        return frozenset()
    return frozenset(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _char_ngrams(normalized: str, n: int) -> frozenset[str]:
    compact = normalized.replace(" ", "")
    if len(compact) < n:
        return frozenset()
    return frozenset(compact[i : i + n] for i in range(len(compact) - n + 1))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _extract_text_from_jsonl_row(row: dict[str, object], path: Path, line_no: int) -> str:
    for field in ("text", "prompt"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError(f"{path}:{line_no} is missing a non-empty 'text' or 'prompt' field.")


def load_frozen_benchmark_references(
    benchmark_paths: Sequence[Path],
) -> list[BenchmarkReference]:
    """Load all frozen benchmark records from directories (*.jsonl) or explicit JSONL files."""
    files: list[Path] = []
    for path in benchmark_paths:
        if not path.exists():
            raise FileNotFoundError(f"Frozen benchmark path not found: {path}")
        if path.is_dir():
            files.extend(sorted(path.glob("*.jsonl")))
        elif path.is_file():
            files.append(path)

    references: list[BenchmarkReference] = []
    seen_files: set[Path] = set()
    for file_path in files:
        resolved = file_path.resolve()
        if resolved in seen_files:
            continue
        seen_files.add(resolved)
        for line_no, raw_line in enumerate(
            file_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no} must be a JSON object.")
            text = _extract_text_from_jsonl_row(row, file_path, line_no)
            raw_id = row.get("id")
            sample_id = str(raw_id) if raw_id is not None else f"{file_path.name}:{line_no}"
            references.append(
                BenchmarkReference(
                    source_file=file_path.name,
                    sample_id=sample_id,
                    text=text,
                )
            )

    if not references:
        raise ValueError("No frozen benchmark records were found; refusing to skip leakage check.")
    return references


def load_candidate_records(jsonl_path: Path, *, split: str) -> list[CandidateRecord]:
    """Load training or validation candidate rows from a JSONL file."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Candidate dataset file not found: {jsonl_path}")

    records: list[CandidateRecord] = []
    for line_no, raw_line in enumerate(
        jsonl_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{jsonl_path}:{line_no} must be a JSON object.")
        text = _extract_text_from_jsonl_row(row, jsonl_path, line_no)
        raw_id = row.get("id")
        sample_id = str(raw_id) if raw_id is not None else f"{split}:{line_no}"
        records.append(CandidateRecord(split=split, sample_id=sample_id, text=text))
    return records


def check_zero_leakage(
    candidates: Sequence[CandidateRecord],
    benchmarks: Sequence[BenchmarkReference],
    *,
    min_substring_chars: int = 30,
    word_ngram_size: int = 3,
    word_jaccard_threshold: float = 0.50,
    char_ngram_size: int = 5,
    char_jaccard_threshold: float = 0.65,
    check_cross_split: bool = True,
) -> LeakageReport:
    """Verify that zero candidate records overlap with any frozen benchmark or across splits."""
    if not benchmarks:
        raise ValueError("benchmarks must be non-empty.")

    bench_norms: list[str] = []
    bench_word_grams: list[frozenset[str]] = []
    bench_char_grams: list[frozenset[str]] = []
    exact_index: dict[str, int] = {}
    word_inverted: dict[str, list[int]] = defaultdict(list)
    char_inverted: dict[str, list[int]] = defaultdict(list)

    for idx, ref in enumerate(benchmarks):
        norm = normalize_text(ref.text)
        bench_norms.append(norm)
        if norm and norm not in exact_index:
            exact_index[norm] = idx

        w_grams = _word_ngrams(norm, word_ngram_size)
        c_grams = _char_ngrams(norm, char_ngram_size)
        bench_word_grams.append(w_grams)
        bench_char_grams.append(c_grams)
        for gram in w_grams:
            word_inverted[gram].append(idx)
        for gram in c_grams:
            char_inverted[gram].append(idx)

    violations: list[LeakageViolation] = []
    seen_by_split: dict[str, tuple[str, str]] = {}

    for candidate in candidates:
        norm = normalize_text(candidate.text)
        if not norm:
            continue

        # 1. Exact normalized match against frozen benchmarks
        exact_idx = exact_index.get(norm)
        if exact_idx is not None:
            ref = benchmarks[exact_idx]
            violations.append(
                LeakageViolation(
                    split=candidate.split,
                    candidate_id=candidate.sample_id,
                    reference_source=ref.source_file,
                    reference_id=ref.sample_id,
                    match_type="exact",
                    similarity=1.0,
                )
            )
            continue

        # 2. Substring containment against frozen benchmarks (catches wrapped benchmark texts)
        substring_hit: int | None = None
        if len(norm) >= min_substring_chars:
            for idx, b_norm in enumerate(bench_norms):
                if len(b_norm) < min_substring_chars:
                    continue
                if b_norm in norm or norm in b_norm:
                    substring_hit = idx
                    break
        if substring_hit is not None:
            ref = benchmarks[substring_hit]
            violations.append(
                LeakageViolation(
                    split=candidate.split,
                    candidate_id=candidate.sample_id,
                    reference_source=ref.source_file,
                    reference_id=ref.sample_id,
                    match_type="substring",
                    similarity=1.0,
                )
            )
            continue

        # 3. Near-duplicate check via word & char n-gram Jaccard using inverted indices
        cand_word_grams = _word_ngrams(norm, word_ngram_size)
        cand_char_grams = _char_ngrams(norm, char_ngram_size)

        shortlist: set[int] = set()
        for gram in cand_word_grams:
            if gram in word_inverted:
                shortlist.update(word_inverted[gram])
        for gram in cand_char_grams:
            if gram in char_inverted:
                shortlist.update(char_inverted[gram])

        best_idx: int | None = None
        best_sim = 0.0
        for idx in shortlist:
            w_sim = _jaccard(cand_word_grams, bench_word_grams[idx])
            c_sim = _jaccard(cand_char_grams, bench_char_grams[idx])
            if w_sim >= word_jaccard_threshold or c_sim >= char_jaccard_threshold:
                sim = max(w_sim, c_sim)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

        if best_idx is not None:
            ref = benchmarks[best_idx]
            violations.append(
                LeakageViolation(
                    split=candidate.split,
                    candidate_id=candidate.sample_id,
                    reference_source=ref.source_file,
                    reference_id=ref.sample_id,
                    match_type="near_duplicate",
                    similarity=round(best_sim, 4),
                )
            )
            continue

        # 4. Cross-split duplicate check (train vs val)
        if check_cross_split:
            previous = seen_by_split.get(norm)
            if previous is not None and previous[0] != candidate.split:
                violations.append(
                    LeakageViolation(
                        split=candidate.split,
                        candidate_id=candidate.sample_id,
                        reference_source=previous[0],
                        reference_id=previous[1],
                        match_type="cross_split_duplicate",
                        similarity=1.0,
                    )
                )
            elif previous is None:
                seen_by_split[norm] = (candidate.split, candidate.sample_id)

    return LeakageReport(
        checked_candidates=len(candidates),
        checked_benchmarks=len(benchmarks),
        violations=tuple(violations),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify zero leakage between training/validation JSONL splits and frozen "
            "IronVeil benchmark datasets. Exits non-zero if any overlap is detected."
        )
    )
    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help="Path to training JSONL dataset.",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=None,
        help="Optional path to validation JSONL dataset.",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Directory containing frozen benchmark *.jsonl files (default: benchmarks/datasets).",
    )
    parser.add_argument(
        "--word-jaccard",
        type=float,
        default=0.50,
        help="Word 3-gram Jaccard threshold for near-duplicate rejection (default: 0.50).",
    )
    parser.add_argument(
        "--char-jaccard",
        type=float,
        default=0.65,
        help="Character 5-gram Jaccard threshold for near-duplicate rejection (default: 0.65).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        benchmarks = load_frozen_benchmark_references([args.benchmark_dir])
        candidates = load_candidate_records(args.train, split="train")
        if args.val is not None:
            candidates.extend(load_candidate_records(args.val, split="val"))
        report = check_zero_leakage(
            candidates,
            benchmarks,
            word_jaccard_threshold=args.word_jaccard,
            char_jaccard_threshold=args.char_jaccard,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not report.passed:
        print(
            f"ZERO-LEAKAGE GATE FAILED: {len(report.violations)} violation(s) detected across "
            f"{report.checked_candidates} candidates vs {report.checked_benchmarks} frozen "
            "benchmark records.",
            file=sys.stderr,
        )
        for violation in report.violations[:20]:
            print(
                f"  - [{violation.match_type}] split={violation.split} "
                f"candidate={violation.candidate_id} "
                f"matched={violation.reference_source}:{violation.reference_id} "
                f"similarity={violation.similarity:.4f}",
                file=sys.stderr,
            )
        if len(report.violations) > 20:
            print(f"  ... and {len(report.violations) - 20} more.", file=sys.stderr)
        return 2

    print(
        f"ZERO-LEAKAGE GATE PASSED: {report.checked_candidates} candidates verified disjoint "
        f"against {report.checked_benchmarks} frozen benchmark records."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
