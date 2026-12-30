"""Privacy Engine module for Personal Data masking and Rehydration."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ironveil.privacy.ner_onnx import (
    DEFAULT_GLINER_MODEL_ID,
    DEFAULT_GLINER_ONNX_FILE,
    FakeNeuralNerDetector,
    GlinerOnnxDetector,
    NeuralNerDetector,
)
from ironveil.privacy.ner_token_onnx import (
    DEFAULT_TOKEN_NER_MODEL_ID,
    DEFAULT_TOKEN_NER_ONNX_FILE,
    TokenClassificationNerOnnxDetector,
)
from ironveil.privacy.primitives import (
    DetectedSpan,
    MaskedSpan,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    SpanSource,
)
from ironveil.privacy.secrets import SecretDetector

NerOnnxBackend = Literal["gliner", "token_classification"]


def build_neural_ner_detector(
    *,
    backend: NerOnnxBackend = "token_classification",
    model_id: str | None = None,
    model_path: str | Path | None = None,
    threshold: float = 0.5,
    onnx_model_file: str | None = None,
    postprocess: bool = True,
) -> NeuralNerDetector:
    """Instantiate the configured Layer 2 NeuralNerDetector adapter."""
    if backend == "token_classification":
        return TokenClassificationNerOnnxDetector(
            model_id=model_id or DEFAULT_TOKEN_NER_MODEL_ID,
            model_path=model_path,
            threshold=threshold,
            onnx_model_file=onnx_model_file,
            postprocess=postprocess,
        )
    return GlinerOnnxDetector(
        model_id=model_id or DEFAULT_GLINER_MODEL_ID,
        model_path=model_path,
        threshold=threshold,
        onnx_model_file=onnx_model_file,
        postprocess=postprocess,
    )


if TYPE_CHECKING:
    from ironveil.privacy.deterministic import DeterministicIndonesianDetector
    from ironveil.privacy.engine import (
        DefaultPrivacyEngine,
        MaskResult,
        PrivacyEngine,
        rehydrate_chat_completion,
        rehydrate_text,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DeterministicIndonesianDetector": (
        "ironveil.privacy.deterministic",
        "DeterministicIndonesianDetector",
    ),
    "DefaultPrivacyEngine": ("ironveil.privacy.engine", "DefaultPrivacyEngine"),
    "MaskResult": ("ironveil.privacy.engine", "MaskResult"),
    "PrivacyEngine": ("ironveil.privacy.engine", "PrivacyEngine"),
    "rehydrate_chat_completion": ("ironveil.privacy.engine", "rehydrate_chat_completion"),
    "rehydrate_text": ("ironveil.privacy.engine", "rehydrate_text"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "DEFAULT_GLINER_MODEL_ID",
    "DEFAULT_GLINER_ONNX_FILE",
    "DEFAULT_TOKEN_NER_MODEL_ID",
    "DEFAULT_TOKEN_NER_ONNX_FILE",
    "DefaultPrivacyEngine",
    "DetectedSpan",
    "DeterministicIndonesianDetector",
    "FakeNeuralNerDetector",
    "GlinerOnnxDetector",
    "MaskedSpan",
    "MaskResult",
    "NerOnnxBackend",
    "NeuralNerDetector",
    "PrivacyEngine",
    "PrivacyEngineUnavailableError",
    "SecretBlockedError",
    "SecretDetector",
    "SpanSource",
    "TokenClassificationNerOnnxDetector",
    "build_neural_ner_detector",
    "rehydrate_chat_completion",
    "rehydrate_text",
]
