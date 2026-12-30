"""Tests for the cleaning rules, with errors copied from the real documents."""

from collections import Counter

import pytest

from src.clean import (
    CLEAN_DIR,
    apply_rules,
    clean_document,
    correct,
    is_part_of,
    load_config,
    read_checksums,
    checksum,
    remove_cut_lines,
)
from src.extract import RAW_DIR


@pytest.mark.parametrize(
    ("wrong", "right"),
    [
        ("الأ\u200bردنية", "الأردنية"),
        ("ورد\ufc62ها", "ورد\u0650\u0651ها"),
        ("مسجلا \u064b رسميا", "مسجلا\u064b رسميا"),
        ("بناء \u064bعلى", "بناء\u064b على"),
        ("مقبولا\n\u064b تنافسيا", "مقبولا\u064b\nتنافسيا"),
        ("المجلـــس", "المجلس"),
        ("هـ - يجوز", "هـ - يجوز"),  # the item letter keeps its stretch
        ("\uf0b7 إنشاء برامج", "- إنشاء برامج"),
        ("سطر  أول \n\n\n\nسطر", "سطر أول\n\nسطر"),
    ],
)
def test_rules(wrong: str, right: str) -> None:
    assert apply_rules(wrong, Counter()) == right


def test_cut_line_is_removed_only_when_the_whole_line_exists() -> None:
    pages = ["أول\nه ساعة معتمدة", "هي ساعة معتمدة\nثان"]
    assert remove_cut_lines(pages, {"last": [1]}, Counter()) == ["أول", "هي ساعة معتمدة\nثان"]
    with pytest.raises(ValueError, match="not repeated"):
        remove_cut_lines(["أول\nنص مهم", "شيء آخر"], {"last": [1]}, Counter())


def test_damaged_line_is_recognised() -> None:
    assert is_part_of("و ى", "متوقفاً على")
    assert not is_part_of("على و", "متوقفاً على")


@pytest.mark.parametrize("text", ["لا يوجد", "خطأ خطأ"])
def test_a_correction_must_match_exactly_once(text: str) -> None:
    with pytest.raises(ValueError, match="instead of once"):
        correct([text], [{"page": 1, "wrong": "خطأ", "right": "صواب", "why": ""}], Counter())


def test_building_again_gives_the_frozen_text() -> None:
    config = load_config()
    built = {f"{p.stem}.txt": checksum(clean_document(p, config)[0].encode("utf-8")) for p in RAW_DIR.iterdir()}
    assert built == read_checksums(CLEAN_DIR)


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        # Errors the owner wrote down in docs/extraction-review.md (H1).
        ("bachelor_degree_2017_ar", "متطلبات الكلية: 15% على الأقل"),
        ("bachelor_degree_2017_ar", "متطلبات التخصص : 60% على الأقل"),
        ("bachelor_degree_2017_ar", "3201099 أساسيات اللغة العربية 3"),
        ("bachelor_degree_2017_ar", "1900101 وسائل التواصل الاجتماعي 3"),
        ("bachelor_degree_2017_ar", "2.50-2.99 جيد"),
        ("bachelor_degree_2017_ar", "(31/أ-1)"),
        ("master_degree_2012_ar", "المادة (45)(9)(17):"),
        ("master_degree_2012_ar", "Scopus(Q1,Q2,Q3,Q4, ISI)"),
        ("phd_degree_2012_ar", "3,65 – 4 ممتاز"),
        ("phd_degree_2012_ar", "(30-20)٪"),
        # Mistakes on the website, corrected with the owner's confirmation.
        ("scholarships_outstanding_ar", "تاريخ 24/7/2025 [في الوثيقة الأصلية: 24/7/20025]"),
        ("discipline_system_1999_ar", "المادة (19):- [في الوثيقة الأصلية: 9):-] يتولى"),
        ("discipline_system_1999_ar", "المادة (10):- [عنوان أضفناه، وهو غير موجود في الوثيقة الأصلية]\nأ - تحفظ"),
    ],
)
def test_reviewed_errors_are_fixed(document: str, expected: str) -> None:
    assert expected in (CLEAN_DIR / f"{document}.txt").read_text(encoding="utf-8")


def test_website_footer_and_personal_name_are_gone() -> None:
    for path in CLEAN_DIR.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        assert "Last modified" not in text
        assert "Created at" not in text
