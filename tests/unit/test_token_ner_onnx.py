"""Unit tests for TokenClassificationNerOnnxDetector (BIO token-classification ONNX adapter)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from ironveil.privacy import (
    DefaultPrivacyEngine,
    NeuralNerDetector,
    PrivacyEngineUnavailableError,
    TokenClassificationNerOnnxDetector,
    rehydrate_text,
)
from ironveil.privacy.ner_token_onnx import (
    DEFAULT_TOKEN_NER_ID2LABEL,
    TokenPredictionBatch,
    _resolve_bio_id2label,
)


class _FakeTokenRunner:
    """Minimal deterministic stub matching _TokenClassificationRunner."""

    def __init__(
        self,
        *,
        batch_fn: object | None = None,
        batch: TokenPredictionBatch | None = None,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._batch_fn = batch_fn
        self._batch = batch
        self._error = error
        self._delay_seconds = delay_seconds
        self.calls: list[str] = []

    def predict_token_logits(self, text: str) -> TokenPredictionBatch:
        self.calls.append(text)
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        if callable(self._batch_fn):
            return self._batch_fn(text)
        assert self._batch is not None
        return self._batch


def _logits_for(label_idx: int, *, high: float = 8.0, low: float = -2.0) -> tuple[float, ...]:
    row = [low] * 5
    row[label_idx] = high
    return tuple(row)


def test_resolve_bio_id2label_accepts_valid_config(tmp_path: Path) -> None:
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"id2label": DEFAULT_TOKEN_NER_ID2LABEL}), encoding="utf-8")

    mapping = _resolve_bio_id2label(cfg)

    assert mapping == {
        0: "O",
        1: "B-PERSON",
        2: "I-PERSON",
        3: "B-ADDRESS",
        4: "I-ADDRESS",
    }


def test_resolve_bio_id2label_rejects_missing_or_incomplete_labels(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        _resolve_bio_id2label(missing)

    incomplete = tmp_path / "config.json"
    incomplete.write_text(
        json.dumps({"id2label": {"0": "O", "1": "B-PERSON"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ADDRESS"):
        _resolve_bio_id2label(incomplete)


def test_token_ner_detector_decodes_bio_spans_and_trims_sentencepiece_spaces() -> None:
    text = "Nasabah Budi Santoso tinggal di Jl. Sudirman No. 45, Jakarta Selatan."
    budi_start = text.index("Budi")
    budi_end = budi_start + len("Budi")
    santoso_start = text.index("Santoso")
    santoso_end = santoso_start + len("Santoso")
    addr_start = text.index("Jl. Sudirman")
    addr_mid = text.index("No. 45")
    addr_end = text.rindex(".")

    # Simulate SentencePiece leading-space offsets (e.g. " Budi", " Santoso", " Jl. Sudirman")
    batch = TokenPredictionBatch(
        offsets=(
            (0, 0),  # [CLS]
            (0, 7),  # Nasabah -> O
            (budi_start - 1, budi_end),  # " Budi" -> B-PERSON
            (santoso_start - 1, santoso_end),  # " Santoso" -> I-PERSON
            (santoso_end, addr_start - 1),  # " tinggal di" -> O
            (addr_start - 1, addr_mid),  # " Jl. Sudirman " -> B-ADDRESS
            (addr_mid, addr_end),  # "No. 45, Jakarta Selatan" -> I-ADDRESS
            (0, 0),  # [SEP]
        ),
        logits=(
            _logits_for(0),
            _logits_for(0),
            _logits_for(1),  # B-PERSON
            _logits_for(2),  # I-PERSON
            _logits_for(0),
            _logits_for(3),  # B-ADDRESS
            _logits_for(4),  # I-ADDRESS
            _logits_for(0),
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    loader_calls: list[tuple[str, str, bool]] = []

    def fake_loader(source: str, onnx_file: str, local_only: bool) -> _FakeTokenRunner:
        loader_calls.append((source, onnx_file, local_only))
        return _FakeTokenRunner(batch=batch)

    detector = TokenClassificationNerOnnxDetector(
        model_id="Metiutan/ironveil-mdeberta-v3-ner-v2",
        threshold=0.5,
        model_loader=fake_loader,
    )

    assert detector.is_ready() is True
    assert loader_calls == [("Metiutan/ironveil-mdeberta-v3-ner-v2", "onnx/model.onnx", False)]

    # Conforms to NeuralNerDetector protocol
    protocol_detector: NeuralNerDetector = detector
    spans = protocol_detector.detect(text)

    assert [(s.entity_type, s.text, s.source) for s in spans] == [
        ("PERSON", "Budi Santoso", "neural_ner"),
        ("ADDRESS", "Jl. Sudirman No. 45, Jakarta Selatan", "neural_ner"),
    ]
    assert all(text[s.start : s.end] == s.text for s in spans)
    assert all(s.score >= 0.99 for s in spans)


def test_token_ner_detector_merges_contiguous_subwords_and_respects_postprocess_guardrails() -> (
    None
):
    text = "Hubungi nasabah Budi Santoso di kantor pusat."
    nasabah_start = text.index("nasabah")
    budi_start = text.index("Budi")
    san_start = text.index("San")
    toso_start = text.index("toso")

    batch = TokenPredictionBatch(
        offsets=(
            (0, 0),
            (nasabah_start, nasabah_start + len("nasabah")),  # generic role -> suppressed
            (budi_start, budi_start + len("Budi")),  # B-PERSON
            (san_start, san_start + 3),  # I-PERSON ("San")
            (toso_start, toso_start + 4),  # B-PERSON contiguous subword ("toso") -> merged
            (0, 0),
        ),
        logits=(
            _logits_for(0),
            _logits_for(1),  # B-PERSON on "nasabah"
            _logits_for(1),  # B-PERSON on "Budi"
            _logits_for(2),  # I-PERSON on "San"
            _logits_for(1),  # B-PERSON on contiguous subword "toso"
            _logits_for(0),
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        postprocess=True,
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch),
    )

    spans = detector.detect(text)
    assert [(s.entity_type, s.text) for s in spans] == [("PERSON", "Budi Santoso")]


def test_token_ner_detector_filters_low_confidence_spans() -> None:
    text = "Nama Budi"
    budi_start = text.index("Budi")
    # Uniform logits -> prob 0.20 < threshold 0.50
    batch = TokenPredictionBatch(
        offsets=((0, 0), (budi_start, budi_start + 4), (0, 0)),
        logits=((0.0, 0.0, 0.0, 0.0, 0.0), (0.0, 0.1, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0)),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch),
    )

    assert detector.detect(text) == []


def test_token_ner_detector_drops_mid_word_subword_fragments_but_keeps_punctuation_boundaries() -> (
    None
):
    text = (
        "Teller cabang Karawang di Bandara Soetomo/Sardjito (Budi Santoso) "
        "dan pasien RSUP Dr. Suparman di Jl.Sudirman."
    )
    t_start = text.index("Teller")
    kara_start = text.index("Karawang")
    bandar_start = text.index("Bandara")
    tomo_start = text.index("tomo")
    jito_start = text.index("jito")
    budi_start = text.index("Budi Santoso")
    supar_start = text.index("Suparman")
    jl_start = text.index("Jl.")

    batch = TokenPredictionBatch(
        offsets=(
            (t_start, t_start + 1),  # "T" from Teller (ends mid-word)
            (kara_start, kara_start + 4),  # "Kara" from Karawang (ends mid-word)
            (bandar_start, bandar_start + 6),  # "Bandar" from Bandara (ends mid-word)
            (tomo_start, tomo_start + 4),  # "tomo" from Soetomo (starts mid-word)
            (jito_start, jito_start + 4),  # "jito" from Sardjito (starts mid-word)
            (budi_start, budi_start + len("Budi Santoso")),  # "(Budi Santoso)" -> valid
            (supar_start, supar_start + 5),  # "Supar" from Suparman (ends mid-word)
            (jl_start, jl_start + 3),  # "Jl." before "Sudirman" -> punctuation edge, valid
        ),
        logits=(
            _logits_for(1),
            _logits_for(1),
            _logits_for(1),
            _logits_for(1),
            _logits_for(1),
            _logits_for(1),
            _logits_for(1),
            _logits_for(3),
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        postprocess=False,
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch),
    )

    spans = detector.detect(text)
    assert [(s.entity_type, s.text) for s in spans] == [
        ("PERSON", "Budi Santoso"),
        ("ADDRESS", "Jl."),
    ]


def test_token_ner_detector_bridges_standalone_sentencepiece_whitespace_tokens() -> None:
    text = "Hubungi Arifin Hakim dan Budi Santoso di kantor."
    arifin_start = text.index("Arifin")
    arifin_end = arifin_start + len("Arifin")
    hakim_start = text.index("Hakim")
    hakim_end = hakim_start + len("Hakim")
    budi_start = text.index("Budi")
    budi_end = budi_start + len("Budi")
    santoso_start = text.index("Santoso")
    santoso_end = santoso_start + len("Santoso")

    # SentencePiece emits standalone (' ', 'O') before tokens without a leading space marker.
    # When followed by I-PERSON (Hakim), it must bridge into one span; when followed by B-PERSON
    # (Santoso), it must still start a new span.
    batch = TokenPredictionBatch(
        offsets=(
            (0, 0),
            (arifin_start, arifin_end),  # "Arifin" -> B-PERSON
            (arifin_end, hakim_start),  # " " -> O (standalone whitespace)
            (hakim_start, hakim_end),  # "Hakim" -> I-PERSON
            (hakim_end, budi_start),  # " dan " -> O
            (budi_start, budi_end),  # "Budi" -> B-PERSON
            (budi_end, santoso_start),  # " " -> O (standalone whitespace)
            (santoso_start, santoso_end),  # "Santoso" -> B-PERSON (new entity)
            (0, 0),
        ),
        logits=(
            _logits_for(0),
            _logits_for(1),  # B-PERSON
            _logits_for(0),  # O on standalone space
            _logits_for(2),  # I-PERSON
            _logits_for(0),
            _logits_for(1),  # B-PERSON
            _logits_for(0),  # O on standalone space
            _logits_for(1),  # B-PERSON
            _logits_for(0),
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        postprocess=False,
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch),
    )

    spans = detector.detect(text)
    assert [(s.entity_type, s.text) for s in spans] == [
        ("PERSON", "Arifin Hakim"),
        ("PERSON", "Budi"),
        ("PERSON", "Santoso"),
    ]


def test_token_ner_detector_snaps_multiword_edge_subwords_to_word_boundaries() -> None:
    text = "Kirim ke Perumahan Permata Hijau Blok B1, Bekasi 17131 sekarang."
    mahan_start = text.index("mahan")
    beka_end = text.index("Bekasi") + len("Beka")

    # Multi-word ADDRESS starts mid-word ("mahan" of "Perumahan") and ends
    # mid-word ("Beka" of "Bekasi").
    batch = TokenPredictionBatch(
        offsets=(
            (0, 0),
            (text.index("Perumahan"), mahan_start),  # "Peru" -> O
            (mahan_start, beka_end),  # "mahan Permata Hijau Blok B1, Beka" -> I-ADDRESS
            (beka_end, text.index("Bekasi") + len("Bekasi")),  # "si" -> O
            (0, 0),
        ),
        logits=(
            _logits_for(0),
            _logits_for(0),
            _logits_for(4),  # I-ADDRESS
            _logits_for(0),
            _logits_for(0),
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        postprocess=False,
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch),
    )

    spans = detector.detect(text)
    assert [(s.entity_type, s.text) for s in spans] == [
        ("ADDRESS", "Perumahan Permata Hijau Blok B1, Bekasi"),
    ]


def test_token_ner_detector_fails_closed_on_load_error_and_runtime_error() -> None:
    def failing_loader(*_args: object) -> _FakeTokenRunner:
        raise FileNotFoundError("missing onnx/model.onnx")

    broken = TokenClassificationNerOnnxDetector(model_loader=failing_loader)
    assert broken.is_ready() is False
    with pytest.raises(PrivacyEngineUnavailableError):
        broken.detect("Budi Santoso")

    crashing = TokenClassificationNerOnnxDetector(
        model_loader=lambda *_args: _FakeTokenRunner(error=RuntimeError("ort crash"))
    )
    assert crashing.is_ready() is True
    with pytest.raises(PrivacyEngineUnavailableError, match="RuntimeError"):
        crashing.detect("Budi Santoso")
    # Runtime failure latches is_ready() == False
    assert crashing.is_ready() is False


def test_token_ner_detector_preserves_layer1_precedence_and_roundtrip_rehydration() -> None:
    text = "Nasabah Budi Santoso (NIK 3273011508950001) tinggal di Jl. Merdeka No. 10, Bandung."
    budi_start = text.index("Budi Santoso")
    nik_start = text.index("3273011508950001")
    addr_start = text.index("Jl. Merdeka No. 10, Bandung")

    # Even if neural NER erroneously tags the NIK digits as PERSON, Layer 1 NIK wins.
    batch = TokenPredictionBatch(
        offsets=(
            (budi_start, budi_start + len("Budi Santoso")),
            (nik_start, nik_start + len("3273011508950001")),
            (addr_start, addr_start + len("Jl. Merdeka No. 10, Bandung")),
        ),
        logits=(
            _logits_for(1),  # B-PERSON
            _logits_for(1),  # B-PERSON over NIK (must lose to Layer 1)
            _logits_for(3),  # B-ADDRESS
        ),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )

    detector = TokenClassificationNerOnnxDetector(
        model_loader=lambda *_args: _FakeTokenRunner(batch=batch)
    )
    with DefaultPrivacyEngine(neural_detector=detector) as engine:
        result = engine.mask_messages([{"role": "user", "content": text}])

    masked = result.messages[0]["content"]
    assert "<IV_NIK_1>" in masked
    assert "<IV_PERSON_1>" in masked
    assert "<IV_ADDRESS_1>" in masked
    assert "3273011508950001" not in masked
    assert "Budi Santoso" not in masked
    assert "Jl. Merdeka No. 10, Bandung" not in masked
    assert rehydrate_text(masked, result.mapping) == text


def test_token_ner_detector_serializes_concurrent_calls() -> None:
    active = 0
    max_active = 0
    guard = threading.Lock()

    def slow_batch(text: str) -> TokenPredictionBatch:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)
        with guard:
            active -= 1
        return TokenPredictionBatch(
            offsets=((0, len(text)),),
            logits=(_logits_for(0),),
            id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
        )

    detector = TokenClassificationNerOnnxDetector(
        model_loader=lambda *_args: _FakeTokenRunner(batch_fn=slow_batch)
    )

    threads = [threading.Thread(target=detector.detect, args=(f"pesan {i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_active == 1


def test_settings_ner_onnx_backend_defaults_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import ValidationError

    from ironveil.config import Settings
    from ironveil.privacy import DEFAULT_GLINER_MODEL_ID, DEFAULT_TOKEN_NER_MODEL_ID

    defaults = Settings(_env_file=None)  # type: ignore[call-arg]
    assert defaults.ner_onnx_backend == "token_classification"
    assert defaults.ner_onnx_model_id == DEFAULT_TOKEN_NER_MODEL_ID

    monkeypatch.setenv("NER_ONNX_BACKEND", "gliner")
    overridden = Settings(_env_file=None)  # type: ignore[call-arg]
    assert overridden.ner_onnx_backend == "gliner"
    assert overridden.ner_onnx_model_id == DEFAULT_GLINER_MODEL_ID

    monkeypatch.setenv("NER_ONNX_MODEL_ID", "custom/ner-model")
    explicit = Settings(_env_file=None)  # type: ignore[call-arg]
    assert explicit.ner_onnx_model_id == "custom/ner-model"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ner_onnx_backend="invalid")  # type: ignore[call-arg,arg-type]


def test_build_neural_ner_detector_defaults_to_token_classification(tmp_path: Path) -> None:
    from ironveil.privacy import (
        DEFAULT_GLINER_MODEL_ID,
        DEFAULT_TOKEN_NER_MODEL_ID,
        GlinerOnnxDetector,
        build_neural_ner_detector,
    )

    missing_dir = tmp_path / "missing-weights"
    default_detector = build_neural_ner_detector(model_path=missing_dir)
    assert isinstance(default_detector, TokenClassificationNerOnnxDetector)
    assert default_detector._model_id == DEFAULT_TOKEN_NER_MODEL_ID

    gliner_detector = build_neural_ner_detector(backend="gliner", model_path=missing_dir)
    assert isinstance(gliner_detector, GlinerOnnxDetector)
    assert gliner_detector._model_id == DEFAULT_GLINER_MODEL_ID


def test_default_token_runner_does_not_split_entity_straddling_sliding_window_boundary() -> None:
    import numpy as np

    from ironveil.privacy.ner_token_onnx import _DefaultTokenClassificationRunner

    text = "Nasabah Budi Santoso tinggal di Jakarta."
    budi_start = text.index("Budi")
    budi_end = budi_start + len("Budi")
    santoso_start = text.index("Santoso")
    santoso_end = santoso_start + len("Santoso")

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeTokenizer:
        def __call__(self, raw_text: str, **_kwargs: object) -> dict[str, object]:
            assert raw_text == text
            # Window 0 ends on "Budi" followed by [SEP], [PAD];
            # Window 1 starts with [CLS], repeats "Budi" (stride overlap), then "Santoso".
            return {
                "input_ids": np.zeros((2, 5), dtype=np.int64),
                "attention_mask": np.ones((2, 5), dtype=np.int64),
                "offset_mapping": np.array(
                    [
                        [[0, 0], [0, 7], [budi_start - 1, budi_end], [0, 0], [0, 0]],
                        [
                            [0, 0],
                            [budi_start - 1, budi_end],
                            [santoso_start - 1, santoso_end],
                            [santoso_end, len(text)],
                            [0, 0],
                        ],
                    ],
                    dtype=np.int64,
                ),
                "overflow_to_sample_mapping": np.array([0, 0], dtype=np.int64),
            }

    class _FakeSession:
        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _output_names: object, _feeds: dict[str, object]) -> list[object]:
            return [
                np.array(
                    [
                        [
                            _logits_for(0),  # [CLS]
                            _logits_for(0),  # Nasabah -> O
                            _logits_for(1),  # " Budi" -> B-PERSON
                            _logits_for(0),  # [SEP]
                            _logits_for(0),  # [PAD]
                        ],
                        [
                            _logits_for(0),  # [CLS]
                            _logits_for(1),  # " Budi" (overlapped) -> B-PERSON
                            _logits_for(2),  # " Santoso" -> I-PERSON
                            _logits_for(0),  # " tinggal di Jakarta." -> O
                            _logits_for(0),  # [SEP]
                        ],
                    ],
                    dtype=np.float32,
                )
            ]

    runner = _DefaultTokenClassificationRunner(
        tokenizer=_FakeTokenizer(),
        session=_FakeSession(),
        id2label={0: "O", 1: "B-PERSON", 2: "I-PERSON", 3: "B-ADDRESS", 4: "I-ADDRESS"},
    )
    detector = TokenClassificationNerOnnxDetector(
        threshold=0.5,
        postprocess=False,
        model_loader=lambda *_args: runner,
    )

    spans = detector.detect(text)
    assert [(s.entity_type, s.text) for s in spans] == [("PERSON", "Budi Santoso")]
