"""Tests for the normalization choice. The words come from fees_refund_2019_ar.txt."""

import pytest

from src.extract import RAW_DIR, TxtExtractor
from src.normalize import normalize

SHADDA, FATHA = "\u0651", "\u064e"


def test_nfc_makes_the_two_orders_of_diacritics_equal() -> None:
    first, second = f"الماد{SHADDA}{FATHA}ة", f"الماد{FATHA}{SHADDA}ة"
    assert normalize(first, "none") != normalize(second, "none")
    assert normalize(first, "NFC") == normalize(second, "NFC")


def test_nfkc_splits_a_real_word_and_nfc_does_not() -> None:
    word = "ورد\ufc62ها"
    assert word in TxtExtractor().extract_pages(RAW_DIR / "fees_refund_2019_ar.txt")[0]
    assert " " in normalize(word, "NFKC")
    assert normalize(word, "NFC") == word


def test_unknown_form_is_an_error() -> None:
    with pytest.raises(ValueError, match="Unknown normalization 'NFCC'"):
        normalize("نص", "NFCC")
