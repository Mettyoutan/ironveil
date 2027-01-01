"""Prompt Injection Guardrail protocol, local ONNX adapter, and offline test fake."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("ironveil.guardrails.prompt_injection")

DEFAULT_PROMPT_INJECTION_MODEL_ID = "Metiutan/ironveil-mdeberta-v3-prompt-injection-v2"
DEFAULT_PROMPT_INJECTION_THRESHOLD = 0.05
DEFAULT_PROMPT_INJECTION_ONNX_FILE = "onnx/model.onnx"
_DEFAULT_MAX_LENGTH = 512
_DEFAULT_STRIDE = 64


class PromptInjectionUnavailableError(RuntimeError):
    """Raised when the Prompt Injection Guardrail cannot evaluate a Request (Fail-Closed)."""


@dataclass(frozen=True)
class PromptInjectionResult:
    """Classification result for a single untrusted Request message."""

    is_injection: bool
    score: float


class PromptInjectionDetector(Protocol):
    """Boundary for local Prompt Injection classification on untrusted message text."""

    def detect(self, text: str) -> PromptInjectionResult:
        """Score a single message text and determine whether it is a Prompt Injection."""
        ...

    def is_ready(self) -> bool:
        """Return True when the detector is initialized and healthy."""
        ...


class _PromptInjectionRunner(Protocol):
    """Minimal inference runner seam used by OnnxPromptInjectionDetector."""

    def predict_logits(self, text: str) -> Sequence[float]: ...


PromptInjectionModelLoader = Callable[[str, str, bool], _PromptInjectionRunner]


def extract_non_system_message_texts(messages: Sequence[Any]) -> list[str]:
    """Extract independent text payloads for every non-`system` message in messages[]."""
    texts: list[str] = []
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        if isinstance(role, str) and role.strip().lower() == "system":
            continue

        content = message.get("content")
        if isinstance(content, str):
            if content.strip():
                texts.append(content)
        elif isinstance(content, list):
            parts = [
                part["text"]
                for part in content
                if isinstance(part, Mapping) and isinstance(part.get("text"), str)
            ]
            combined = "\n".join(parts)
            if combined.strip():
                texts.append(combined)
    return texts


def _resolve_onnx_model_file(
    *,
    model_path: str | Path | None,
    explicit_file: str | None,
) -> str:
    if explicit_file:
        return explicit_file
    if model_path is not None:
        base = Path(model_path)
        if (base / DEFAULT_PROMPT_INJECTION_ONNX_FILE).is_file():
            return DEFAULT_PROMPT_INJECTION_ONNX_FILE
        if (base / "model.onnx").is_file():
            return "model.onnx"
    return DEFAULT_PROMPT_INJECTION_ONNX_FILE


def _resolve_injection_label_index(config_path: Path) -> int:
    if not config_path.is_file():
        raise FileNotFoundError(f"Prompt Injection model config.json not found: {config_path}")
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"Failed to parse Prompt Injection config.json: {type(exc).__name__}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise ValueError("Prompt Injection config.json root must be a JSON object.")
    id2label = raw.get("id2label")
    if isinstance(id2label, Mapping):
        for key, value in id2label.items():
            if isinstance(value, str) and "INJECTION" in value.upper():
                try:
                    return int(key)
                except (TypeError, ValueError):
                    continue
    raise ValueError("Prompt Injection config.json id2label does not define an INJECTION label.")


class _DefaultOnnxRunner:
    """Production ONNX Runtime + HuggingFace tokenizer sequence classifier runner."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        session: Any,
        injection_label_index: int = 1,
        max_length: int = _DEFAULT_MAX_LENGTH,
        stride: int = _DEFAULT_STRIDE,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive.")
        if not 0 <= stride < max_length:
            raise ValueError("stride must satisfy 0 <= stride < max_length.")
        self._tokenizer = tokenizer
        self._session = session
        self.injection_label_index = injection_label_index
        self._max_length = max_length
        self._stride = stride
        self._input_names = {inp.name for inp in session.get_inputs()}

    def predict_logits(self, text: str) -> Sequence[float]:
        import numpy as np

        encoded = self._tokenizer(
            text,
            return_tensors="np",
            return_overflowing_tokens=True,
            truncation=True,
            max_length=self._max_length,
            stride=self._stride,
            padding=True,
        )
        encoded.pop("overflow_to_sample_mapping", None)
        feeds = {
            name: np.asarray(value, dtype=np.int64)
            for name, value in encoded.items()
            if name in self._input_names
        }
        outputs = self._session.run(None, feeds)
        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim == 1:
            return tuple(float(v) for v in logits.tolist())
        if logits.ndim != 2:
            raise ValueError(f"Unexpected logits rank: {logits.ndim}")
        if logits.shape[0] == 0:
            raise ValueError("Model returned empty logits batch.")

        best_row: tuple[float, ...] | None = None
        best_score = -1.0
        for raw_row in logits.tolist():
            row = tuple(float(v) for v in raw_row)
            score = _logits_to_injection_score(
                row,
                injection_label_index=self.injection_label_index,
            )
            if best_row is None or score > best_score:
                best_row = row
                best_score = score

        assert best_row is not None
        return best_row


def _default_model_loader(
    source: str,
    onnx_model_file: str,
    local_files_only: bool,
) -> _PromptInjectionRunner:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        local_files_only=local_files_only,
        use_fast=True,
    )

    if local_files_only:
        base = Path(source)
        model_file = base / onnx_model_file
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {model_file}")
        config_file = base / "config.json"
    else:
        model_file = Path(
            hf_hub_download(
                repo_id=source,
                filename=onnx_model_file,
                local_files_only=False,
            )
        )
        config_file = Path(
            hf_hub_download(
                repo_id=source,
                filename="config.json",
                local_files_only=False,
            )
        )

    injection_index = _resolve_injection_label_index(config_file)
    session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    return _DefaultOnnxRunner(
        tokenizer=tokenizer,
        session=session,
        injection_label_index=injection_index,
    )


def _logits_to_injection_score(logits: Sequence[float], *, injection_label_index: int = 1) -> float:
    values = [float(v) for v in logits]
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("Model returned empty or non-finite logits.")

    if len(values) == 1:
        x = values[0]
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    if injection_label_index < 0 or injection_label_index >= len(values):
        raise ValueError(
            f"injection_label_index {injection_label_index} out of range for {len(values)} logits."
        )

    max_logit = max(values)
    exps = [math.exp(v - max_logit) for v in values]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Softmax denominator is non-finite.")
    return exps[injection_label_index] / total


class OnnxPromptInjectionDetector:
    """Production Prompt Injection Guardrail backed by a local ONNX classifier."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_PROMPT_INJECTION_MODEL_ID,
        model_path: str | Path | None = None,
        threshold: float = DEFAULT_PROMPT_INJECTION_THRESHOLD,
        onnx_model_file: str | None = None,
        model_loader: PromptInjectionModelLoader | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self._model_id = model_id
        self._model_path = str(model_path) if model_path is not None else None
        self._threshold = float(threshold)
        self._onnx_model_file = _resolve_onnx_model_file(
            model_path=model_path,
            explicit_file=onnx_model_file,
        )
        self._lock = threading.Lock()
        self._runner: _PromptInjectionRunner | None = None
        self._error_type: str | None = None

        loader = model_loader or _default_model_loader
        source = self._model_path if self._model_path is not None else self._model_id
        local_files_only = self._model_path is not None

        try:
            self._runner = loader(source, self._onnx_model_file, local_files_only)
        except Exception as exc:  # noqa: BLE001
            self._error_type = type(exc).__name__
            logger.warning(
                "prompt_injection_onnx_load_failed source=%s local_only=%s error=%s",
                source,
                local_files_only,
                self._error_type,
            )

    def is_ready(self) -> bool:
        with self._lock:
            return self._runner is not None and self._error_type is None

    def detect(self, text: str) -> PromptInjectionResult:
        with self._lock:
            if self._runner is None or self._error_type is not None:
                raise PromptInjectionUnavailableError(
                    "Prompt Injection ONNX detector is unavailable "
                    f"({self._error_type or 'uninitialized'})."
                )
            if not text or not text.strip():
                return PromptInjectionResult(is_injection=False, score=0.0)

            try:
                raw_logits = self._runner.predict_logits(text)
                label_index = int(getattr(self._runner, "injection_label_index", 1))
                score = _logits_to_injection_score(
                    raw_logits,
                    injection_label_index=label_index,
                )
            except PromptInjectionUnavailableError as exc:
                self._error_type = type(exc).__name__
                raise
            except Exception as exc:
                error_type = type(exc).__name__
                self._error_type = error_type
                logger.warning("prompt_injection_onnx_inference_failed error=%s", error_type)
                raise PromptInjectionUnavailableError(
                    f"Prompt Injection ONNX inference failed: {error_type}"
                ) from exc

        return PromptInjectionResult(
            is_injection=score >= self._threshold,
            score=score,
        )


class FakePromptInjectionDetector:
    """Deterministic offline PromptInjectionDetector adapter for unit and integration tests."""

    def __init__(
        self,
        *,
        trigger_substrings: Sequence[str] = (),
        scores: Mapping[str, float] | None = None,
        score_fn: Callable[[str], float] | None = None,
        threshold: float = 0.5,
        default_score: float = 0.01,
        trigger_score: float = 0.99,
        ready: bool = True,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._trigger_substrings = tuple(s.lower() for s in trigger_substrings if s)
        self._scores = dict(scores or {})
        self._score_fn = score_fn
        self._threshold = float(threshold)
        self._default_score = float(default_score)
        self._trigger_score = float(trigger_score)
        self._ready = ready
        self._error = error
        self._delay_seconds = delay_seconds
        self.inspected_texts: list[str] = []

    def is_ready(self) -> bool:
        return self._ready

    def detect(self, text: str) -> PromptInjectionResult:
        self.inspected_texts.append(text)
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        if not text or not text.strip():
            return PromptInjectionResult(is_injection=False, score=0.0)

        if self._score_fn is not None:
            score = float(self._score_fn(text))
        elif text in self._scores:
            score = float(self._scores[text])
        else:
            lowered = text.lower()
            if any(trigger in lowered for trigger in self._trigger_substrings):
                score = self._trigger_score
            else:
                score = self._default_score

        return PromptInjectionResult(
            is_injection=score >= self._threshold,
            score=score,
        )
