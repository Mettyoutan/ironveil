"""Unit tests for PrivacyEngine deterministic masking and non-streaming rehydration."""

from __future__ import annotations

import copy

import pytest

from ironveil.privacy import DefaultPrivacyEngine, rehydrate_chat_completion, rehydrate_text


@pytest.fixture(scope="module")
def engine() -> DefaultPrivacyEngine:
    return DefaultPrivacyEngine()


def test_masks_valid_male_and_female_kemendagri_nik(engine: DefaultPrivacyEngine) -> None:
    messages = [
        {
            "role": "user",
            "content": (
                "NIK nasabah pria 3273011508950001 dan "
                "NIK nasabah wanita 3174015508950002."
            ),
        }
    ]

    result = engine.mask_messages(messages)

    assert result.messages[0]["content"] == (
        "NIK nasabah pria <IV_NIK_1> dan NIK nasabah wanita <IV_NIK_2>."
    )
    assert result.mapping == {
        "<IV_NIK_1>": "3273011508950001",
        "<IV_NIK_2>": "3174015508950002",
    }
    assert result.entity_counts == {"NIK": 2}
    assert result.total_entities_masked == 2


@pytest.mark.parametrize(
    "invalid_nik",
    [
        "9973011508950001",  # invalid Kemendagri province code (99)
        "3200011508950001",  # zero regency code (00)
        "3273001508950001",  # zero district code (00)
        "3273013208950001",  # invalid day 32 (neither male 1-31 nor female 41-71)
        "3273017208950001",  # invalid female day 72 (> 71)
        "3273013002950001",  # invalid calendar date Feb 30
        "3273012902950001",  # invalid Feb 29 on non-leap year 1995
        "3273011513950001",  # invalid month 13
        "3273011508950000",  # zero serial 0000
    ],
)
def test_rejects_invalid_nik_candidates(
    engine: DefaultPrivacyEngine,
    invalid_nik: str,
) -> None:
    messages = [{"role": "user", "content": f"Nomor: {invalid_nik}"}]

    result = engine.mask_messages(messages)

    assert result.messages[0]["content"] == f"Nomor: {invalid_nik}"
    assert result.mapping == {}
    assert result.total_entities_masked == 0


def test_masks_formatted_and_context_boosted_npwp(engine: DefaultPrivacyEngine) -> None:
    messages = [
        {
            "role": "user",
            "content": (
                "NPWP formatted 09.254.294.3-407.000, "
                "NPWP wajib pajak 092542943407001, "
                "kode random 123456789012345."
            ),
        }
    ]

    result = engine.mask_messages(messages)

    assert result.messages[0]["content"] == (
        "NPWP formatted <IV_NPWP_1>, "
        "NPWP wajib pajak <IV_NPWP_2>, "
        "kode random 123456789012345."
    )
    assert result.mapping == {
        "<IV_NPWP_1>": "09.254.294.3-407.000",
        "<IV_NPWP_2>": "092542943407001",
    }
    assert result.entity_counts == {"NPWP": 2}


def test_masks_indonesian_mobile_and_landline_phones(engine: DefaultPrivacyEngine) -> None:
    messages = [
        {
            "role": "user",
            "content": "Hubungi +62 812-3456-7890 atau 081234567891 atau (021) 555-1234.",
        }
    ]

    result = engine.mask_messages(messages)

    assert result.messages[0]["content"] == (
        "Hubungi <IV_PHONE_1> atau <IV_PHONE_2> atau <IV_PHONE_3>."
    )
    assert result.mapping == {
        "<IV_PHONE_1>": "+62 812-3456-7890",
        "<IV_PHONE_2>": "081234567891",
        "<IV_PHONE_3>": "(021) 555-1234",
    }
    assert result.entity_counts == {"PHONE": 3}


def test_masks_luhn_valid_payment_cards_and_ignores_luhn_invalid(
    engine: DefaultPrivacyEngine,
) -> None:
    messages = [
        {
            "role": "user",
            "content": (
                "Kartu Visa 4111-1111-1111-1111 dan Mastercard 5500 0000 0000 0004, "
                "bukan kartu 4111-1111-1111-1112."
            ),
        }
    ]

    result = engine.mask_messages(messages)

    assert result.messages[0]["content"] == (
        "Kartu Visa <IV_PAYMENT_CARD_1> dan Mastercard <IV_PAYMENT_CARD_2>, "
        "bukan kartu 4111-1111-1111-1112."
    )
    assert result.mapping == {
        "<IV_PAYMENT_CARD_1>": "4111-1111-1111-1111",
        "<IV_PAYMENT_CARD_2>": "5500 0000 0000 0004",
    }
    assert result.entity_counts == {"PAYMENT_CARD": 2}


@pytest.mark.parametrize(
    "text",
    [
        "Order ID: 8801234567890123 belum dibayar.",
        "Nomor Virtual Account BCA: 8077708123456789.",
        "Order ID: 3273011508950001 sedang diproses.",
        "Virtual Account: 3273011508950001 untuk pembayaran tagihan.",
        "Order ID: 4111111111111111 sudah selesai.",
        "No VA Mandiri 5500000000000004 aktif sampai besok.",
    ],
)
def test_hard_negatives_order_ids_and_virtual_accounts_not_masked(
    engine: DefaultPrivacyEngine,
    text: str,
) -> None:
    result = engine.mask_messages([{"role": "user", "content": text}])

    assert result.messages[0]["content"] == text
    assert result.mapping == {}
    assert result.total_entities_masked == 0


def test_hard_negative_does_not_suppress_real_nik_later_in_same_message(
    engine: DefaultPrivacyEngine,
) -> None:
    text = "Order ID: 8801234567890123, NIK nasabah: 3273011508950001."
    result = engine.mask_messages([{"role": "user", "content": text}])

    assert result.messages[0]["content"] == "Order ID: 8801234567890123, NIK nasabah: <IV_NIK_1>."
    assert result.mapping == {"<IV_NIK_1>": "3273011508950001"}


def test_masks_all_message_roles_with_consistent_placeholders_without_mutating_input(
    engine: DefaultPrivacyEngine,
) -> None:
    original = [
        {"role": "system", "content": "Verifikasi NIK 3273011508950001 sebelum menjawab."},
        {"role": "user", "content": "NIK saya 3273011508950001 dan HP 081234567890."},
        {"role": "assistant", "content": "Baik, saya cek data NIK 3273011508950001 dulu."},
    ]
    snapshot = copy.deepcopy(original)

    result = engine.mask_messages(original)

    assert original == snapshot
    assert result.messages == [
        {"role": "system", "content": "Verifikasi NIK <IV_NIK_1> sebelum menjawab."},
        {"role": "user", "content": "NIK saya <IV_NIK_1> dan HP <IV_PHONE_1>."},
        {"role": "assistant", "content": "Baik, saya cek data NIK <IV_NIK_1> dulu."},
    ]
    assert result.mapping == {
        "<IV_NIK_1>": "3273011508950001",
        "<IV_PHONE_1>": "081234567890",
    }
    assert result.entity_counts == {"NIK": 3, "PHONE": 1}
    assert result.total_entities_masked == 4


def test_rehydrate_text_and_chat_completion_restores_placeholders_case_insensitively() -> None:
    mapping = {
        "<IV_NIK_1>": "3273011508950001",
        "<IV_PHONE_1>": "081234567890",
    }
    assert (
        rehydrate_text("NIK <IV_NIK_1> dan <iv_phone_1>, unknown <IV_NIK_9>.", mapping)
        == "NIK 3273011508950001 dan 081234567890, unknown <IV_NIK_9>."
    )

    completion = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Data untuk NIK <IV_NIK_1> dikirim ke <iv_phone_1>.",
                },
                "finish_reason": "stop",
            }
        ],
    }
    original = copy.deepcopy(completion)

    restored = rehydrate_chat_completion(completion, mapping)

    assert completion == original
    assert (
        restored["choices"][0]["message"]["content"]
        == "Data untuk NIK 3273011508950001 dikirim ke 081234567890."
    )
