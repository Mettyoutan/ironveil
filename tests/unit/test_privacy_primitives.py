"""Unit tests for shared Privacy primitives, Placeholder contract, and package export surface."""

from __future__ import annotations

import importlib

import pytest

import ironveil.privacy as privacy_pkg
from ironveil.privacy.primitives import (
    PLACEHOLDER_PATTERN,
    PLACEHOLDER_PREFIX,
    SECRET_ENTITY_TYPE,
    DetectedSpan,
    PrivacyEngineUnavailableError,
    SecretBlockedError,
    format_placeholder,
    format_secret_marker,
    normalize_placeholder,
    normalize_placeholder_mapping,
    resolve_overlaps,
)
from ironveil.streaming import StreamRehydrator


def test_placeholder_formatting_matches_shared_prefix_and_pattern() -> None:
    placeholder = format_placeholder("NIK", 1)

    assert placeholder == "<IV_NIK_1>"
    assert placeholder.startswith(PLACEHOLDER_PREFIX)
    assert PLACEHOLDER_PATTERN.fullmatch(placeholder) is not None
    assert PLACEHOLDER_PATTERN.fullmatch(placeholder.lower()) is not None


def test_secret_marker_formatting_is_irreversible_and_distinct_from_placeholder() -> None:
    marker = format_secret_marker(2)

    assert marker == "<REDACTED_SECRET_2>"
    assert not marker.startswith(PLACEHOLDER_PREFIX)
    assert PLACEHOLDER_PATTERN.fullmatch(marker) is None


def test_placeholder_normalization_is_shared_with_stream_rehydrator() -> None:
    placeholder = format_placeholder("PHONE", 1)
    mapping = {placeholder: "081234567890"}

    normalized = normalize_placeholder_mapping(mapping)
    assert normalized == {normalize_placeholder(placeholder): "081234567890"}
    assert normalize_placeholder(placeholder.lower()) == placeholder

    rehydrator = StreamRehydrator(mapping)
    restored = rehydrator.feed("Hubungi <iv_ph") + rehydrator.feed("one_1> ya") + rehydrator.flush()
    assert restored == "Hubungi 081234567890 ya"


def test_resolve_overlaps_enforces_source_and_entity_precedence() -> None:
    neural = DetectedSpan(
        entity_type="PERSON",
        start=0,
        end=12,
        score=0.99,
        text="327301150895",
        source="neural_ner",
    )
    deterministic = DetectedSpan(
        entity_type="NIK",
        start=0,
        end=16,
        score=0.70,
        text="3273011508950001",
        source="deterministic",
    )
    secret = DetectedSpan(
        entity_type=SECRET_ENTITY_TYPE,
        start=0,
        end=16,
        score=0.85,
        text="3273011508950001",
        source="secret",
    )

    assert resolve_overlaps([neural, deterministic]) == [deterministic]
    assert resolve_overlaps([deterministic, secret]) == [secret]


def test_privacy_errors_preserve_attributes() -> None:
    err = SecretBlockedError(entity_counts={"NIK": 1}, secrets_detected=2)
    assert err.entity_counts == {"NIK": 1}
    assert err.secrets_detected == 2
    assert isinstance(PrivacyEngineUnavailableError("timeout"), Exception)


def test_privacy_package_narrows_top_level_exports_and_removes_error_shim() -> None:
    removed_internal_helpers = {
        "KEMENDAGRI_PROVINCE_CODES",
        "is_valid_kemendagri_nik",
        "is_valid_luhn",
        "resolve_overlaps",
        "shannon_entropy",
    }
    exported = set(privacy_pkg.__all__)
    assert exported.isdisjoint(removed_internal_helpers)
    for helper_name in removed_internal_helpers:
        assert not hasattr(privacy_pkg, helper_name)

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ironveil.privacy.errors")
