"""Shared JSONL and optional-dependency helpers for Track A.2 training scripts."""

from __future__ import annotations

import importlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

_DEFAULT_INSTALL_HINT = "Install `pip install -r training/requirements.txt` in your GPU/Colab env."


def require_module(name: str, *, install_hint: str = _DEFAULT_INSTALL_HINT) -> Any:
    """Import an optional heavy ML training dependency with a clear error message."""
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(
            f"Missing required training dependency {name!r}. {install_hint}"
        ) from exc


def iter_jsonl_objects(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield `(line_no, json_object)` for every non-empty line in a JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no} must be a JSON object.")
            yield line_no, row


def extract_text_field(row: Mapping[str, Any], path: Path, line_no: int) -> str:
    """Extract a non-empty `text` or `prompt` string field from a JSONL object."""
    for field in ("text", "prompt"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"{path}:{line_no} is missing a non-empty 'text' or 'prompt' field.")
