"""Deterministic Indonesian Personal Data recognizers powered by Presidio."""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

import spacy
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine

# Official Kemendagri 2-digit Indonesian province codes (38 provinces).
KEMENDAGRI_PROVINCE_CODES: frozenset[str] = frozenset(
    {
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "17",
        "18",
        "19",
        "21",
        "31",
        "32",
        "33",
        "34",
        "35",
        "36",
        "51",
        "52",
        "53",
        "61",
        "62",
        "63",
        "64",
        "65",
        "71",
        "72",
        "73",
        "74",
        "75",
        "76",
        "81",
        "82",
        "91",
        "92",
        "93",
        "94",
        "95",
        "96",
    }
)

_MAX_DAY_BY_MONTH: dict[int, int] = {
    1: 31,
    2: 28,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}

_SCORE_THRESHOLD = 0.60

_NEGATIVE_CONTEXT_RE = re.compile(
    r"\b(?:order(?:\s+id)?|no\.?\s*pesanan|nomor\s+pesanan|pesanan|"
    r"invoice|inv|virtual\s+account|akun\s+virtual|briva|va|"
    r"resi|transaksi|trx|booking|referensi|ref|kode\s+bayar)\b",
    re.IGNORECASE,
)

_POSITIVE_CONTEXT_RE: dict[str, re.Pattern[str]] = {
    "NIK": re.compile(
        r"\b(?:nik|ktp|e-?ktp|kependudukan|identitas|nomor\s+induk)\b",
        re.IGNORECASE,
    ),
    "PAYMENT_CARD": re.compile(
        r"\b(?:kartu|kredit|debit|credit|card|visa|mastercard|cc)\b",
        re.IGNORECASE,
    ),
}

_ENTITY_PRIORITY: dict[str, int] = {
    "NIK": 4,
    "NPWP": 3,
    "PAYMENT_CARD": 2,
    "PHONE": 1,
}


SpanSource = Literal["secret", "deterministic", "neural_ner"]


@dataclass(frozen=True)
class DetectedSpan:
    """Normalized Sensitive Entity span returned by Layer 1 or Layer 2 detection."""

    entity_type: str
    start: int
    end: int
    score: float
    text: str
    source: SpanSource = "deterministic"


def is_valid_kemendagri_nik(candidate: str) -> bool:
    """Validate 16-digit Indonesian NIK against Kemendagri rules (+40 female offset)."""
    if len(candidate) != 16 or not candidate.isdigit():
        return False

    province = candidate[0:2]
    regency = candidate[2:4]
    district = candidate[4:6]
    day = int(candidate[6:8])
    month = int(candidate[8:10])
    year_two_digit = int(candidate[10:12])
    serial = candidate[12:16]

    if province not in KEMENDAGRI_PROVINCE_CODES:
        return False
    if regency == "00" or district == "00" or serial == "0000":
        return False

    if 41 <= day <= 71:
        day -= 40

    max_day = _MAX_DAY_BY_MONTH.get(month)
    if max_day is None:
        return False
    if month == 2 and year_two_digit % 4 == 0:
        max_day = 29
    return 1 <= day <= max_day


def is_valid_luhn(digits: str) -> bool:
    """Return True if a digit string passes the Luhn checksum."""
    if not digits.isdigit():
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_valid_card_iin(digits: str) -> bool:
    length = len(digits)
    if digits.startswith("4") and length in (13, 16, 19):
        return True
    if length == 16 and (51 <= int(digits[:2]) <= 55 or 2221 <= int(digits[:4]) <= 2720):
        return True
    if length == 15 and digits[:2] in ("34", "37"):
        return True
    if length == 16 and (
        digits.startswith("6011") or digits.startswith("65") or 644 <= int(digits[:3]) <= 649
    ):
        return True
    if length in (16, 19) and digits.startswith("62"):
        return True
    return length == 16 and 3528 <= int(digits[:4]) <= 3589


class BlankSpacyNlpEngine(NlpEngine):
    """Lightweight tokenizer-only NlpEngine requiring zero external model downloads."""

    engine_name = "blank_spacy"
    is_available = True

    def __init__(self, languages: list[str] | None = None) -> None:
        self._languages = languages or ["id"]
        self._nlp = spacy.blank("id")
        self._loaded = True

    def load(self) -> None:
        self._loaded = True

    def is_loaded(self) -> bool:
        return self._loaded

    def process_text(self, text: str, language: str) -> NlpArtifacts:
        doc = self._nlp(text)
        lemmas = [token.text.lower() for token in doc]
        indices = [token.idx for token in doc]
        return NlpArtifacts(
            entities=[],
            tokens=doc,
            tokens_indices=indices,
            lemmas=lemmas,
            nlp_engine=self,
            language=language,
            scores=[],
        )

    def process_batch(
        self,
        texts: Iterable[str],
        language: str,
        batch_size: int = 1,
        n_process: int = 1,
        **kwargs: Any,
    ) -> Iterator[tuple[str, NlpArtifacts]]:
        del batch_size, n_process, kwargs
        for text in texts:
            yield (text, self.process_text(text, language))

    def is_stopword(self, word: str, language: str) -> bool:
        del word, language
        return False

    def is_punct(self, word: str, language: str) -> bool:
        del language
        return len(word) > 0 and all(ch in string.punctuation for ch in word)

    def get_supported_entities(self) -> list[str]:
        return []

    def get_supported_languages(self) -> list[str]:
        return list(self._languages)


class IndonesianNikRecognizer(PatternRecognizer):
    """Deterministic recognizer for 16-digit Indonesian NIK."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="indonesian_nik_16",
                regex=r"(?<!\d)\d{16}(?!\d)",
                score=0.70,
            )
        ]
        super().__init__(
            supported_entity="NIK",
            name="IndonesianNikRecognizer",
            supported_language="id",
            patterns=patterns,
            context=["nik", "ktp", "ektp", "e-ktp", "kependudukan", "identitas", "induk"],
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        if not is_valid_kemendagri_nik(pattern_text):
            return False
        return None


class IndonesianNpwpRecognizer(PatternRecognizer):
    """Deterministic recognizer for Indonesian NPWP (formatted and context-boosted)."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="indonesian_npwp_formatted",
                regex=r"(?<!\d)\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}(?!\d)",
                score=0.85,
            ),
            Pattern(
                name="indonesian_npwp_compact",
                regex=r"(?<!\d)\d{15}(?!\d)",
                score=0.40,
            ),
        ]
        super().__init__(
            supported_entity="NPWP",
            name="IndonesianNpwpRecognizer",
            supported_language="id",
            patterns=patterns,
            context=["npwp", "pajak", "wajib", "tax", "djp"],
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        digits = re.sub(r"\D", "", pattern_text)
        if len(digits) != 15 or len(set(digits)) == 1:
            return False
        return None


class IndonesianPhoneRecognizer(PatternRecognizer):
    """Deterministic recognizer for Indonesian mobile and landline phone numbers."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="indonesian_mobile_phone",
                regex=r"(?<!\d)(?:\+62[\s-]?|62[\s-]?|0)8\d{1,3}(?:[\s-]?\d{3,4}){2,3}(?!\d)",
                score=0.75,
            ),
            Pattern(
                name="indonesian_landline_phone",
                regex=(
                    r"(?<!\d)(?:\+62[\s-]?|\(?0)"
                    r"(?:2[1-9]|3[1-8]|4[1-8]|5[1-6]|6[1-5]|7[1-7]|9[1-8])"
                    r"\)?[\s-]?\d{3,4}[\s-]?\d{3,4}(?!\d)"
                ),
                score=0.70,
            ),
        ]
        super().__init__(
            supported_entity="PHONE",
            name="IndonesianPhoneRecognizer",
            supported_language="id",
            patterns=patterns,
            context=[
                "hp",
                "telepon",
                "telp",
                "whatsapp",
                "wa",
                "ponsel",
                "handphone",
                "phone",
                "hubungi",
                "kontak",
            ],
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        digits = re.sub(r"\D", "", pattern_text)
        if digits.startswith("628"):
            return None if 11 <= len(digits) <= 14 else False
        if digits.startswith("08"):
            return None if 10 <= len(digits) <= 13 else False
        return None if 9 <= len(digits) <= 13 else False


class PaymentCardRecognizer(PatternRecognizer):
    """Deterministic recognizer for Luhn-valid payment card numbers."""

    def __init__(self) -> None:
        patterns = [
            Pattern(
                name="payment_card_formatted",
                regex=r"(?<!\d)(?:\d{4}[-\s]){3}\d{1,4}(?!\d)",
                score=0.75,
            ),
            Pattern(
                name="payment_card_compact",
                regex=r"(?<!\d)\d{13,19}(?!\d)",
                score=0.65,
            ),
        ]
        super().__init__(
            supported_entity="PAYMENT_CARD",
            name="PaymentCardRecognizer",
            supported_language="id",
            patterns=patterns,
            context=[
                "kartu",
                "kredit",
                "debit",
                "credit",
                "card",
                "visa",
                "mastercard",
                "pembayaran",
                "cc",
            ],
        )

    def validate_result(self, pattern_text: str) -> bool | None:
        digits = re.sub(r"\D", "", pattern_text)
        if not (13 <= len(digits) <= 19):
            return False
        if len(set(digits)) == 1:
            return False
        if not _is_valid_card_iin(digits):
            return False
        if not is_valid_luhn(digits):
            return False
        return None


def _is_suppressed_by_negative_context(text: str, start: int, entity_type: str) -> bool:
    """Suppress NIK/PAYMENT_CARD matches immediately preceded by hard-negative labels."""
    if entity_type not in ("NIK", "PAYMENT_CARD"):
        return False

    window = text[max(0, start - 48) : start]
    # Keep only the local clause right before the match.
    clause = re.split(r"[.,;\n]", window)[-1]
    neg_matches = list(_NEGATIVE_CONTEXT_RE.finditer(clause))
    if not neg_matches:
        return False

    last_neg_pos = neg_matches[-1].end()
    pos_re = _POSITIVE_CONTEXT_RE[entity_type]
    pos_matches = list(pos_re.finditer(clause))
    return not (pos_matches and pos_matches[-1].start() >= last_neg_pos)


SECRET_ENTITY_TYPE = "SECRET"

_SOURCE_PRIORITY: dict[SpanSource, int] = {
    "secret": 0,
    "deterministic": 1,
    "neural_ner": 2,
}


def resolve_overlaps(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    """Resolve overlapping spans (Secret > Deterministic > Neural NER, then score/len/priority)."""
    ordered = sorted(
        spans,
        key=lambda s: (
            0
            if s.entity_type == SECRET_ENTITY_TYPE or s.source == "secret"
            else _SOURCE_PRIORITY.get(s.source, 1),
            -s.score,
            -(s.end - s.start),
            -_ENTITY_PRIORITY.get(s.entity_type, 0),
            s.start,
        ),
    )
    accepted: list[DetectedSpan] = []
    for candidate in ordered:
        if any(
            not (candidate.end <= existing.start or candidate.start >= existing.end)
            for existing in accepted
        ):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda s: s.start)


class DeterministicIndonesianDetector:
    """Layer 1 Presidio-backed deterministic detector for Indonesian Personal Data."""

    def __init__(self, score_threshold: float = _SCORE_THRESHOLD) -> None:
        self._score_threshold = score_threshold
        nlp_engine = BlankSpacyNlpEngine(languages=["id"])
        registry = RecognizerRegistry(supported_languages=["id"])
        registry.add_recognizer(IndonesianNikRecognizer())
        registry.add_recognizer(IndonesianNpwpRecognizer())
        registry.add_recognizer(IndonesianPhoneRecognizer())
        registry.add_recognizer(PaymentCardRecognizer())

        self._analyzer = AnalyzerEngine(
            registry=registry,
            nlp_engine=nlp_engine,
            context_aware_enhancer=LemmaContextAwareEnhancer(
                context_similarity_factor=0.35,
                min_score_with_context_similarity=0.65,
                context_prefix_count=3,
                context_suffix_count=0,
            ),
            supported_languages=["id"],
            default_score_threshold=score_threshold,
        )

    def detect(self, text: str) -> list[DetectedSpan]:
        """Detect non-overlapping Personal Data spans in a single text string."""
        if not text:
            return []

        raw_results: list[Any] = self._analyzer.analyze(
            text=text,
            language="id",
            score_threshold=self._score_threshold,
        )
        candidates: list[DetectedSpan] = []
        for item in raw_results:
            if _is_suppressed_by_negative_context(text, item.start, item.entity_type):
                continue
            candidates.append(
                DetectedSpan(
                    entity_type=item.entity_type,
                    start=item.start,
                    end=item.end,
                    score=float(item.score),
                    text=text[item.start : item.end],
                )
            )
        return resolve_overlaps(candidates)
