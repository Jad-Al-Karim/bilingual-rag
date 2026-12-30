"""Tests for S01. Wrong examples are copied from the real extracted documents."""

import hashlib
import re
from pathlib import Path

import pymupdf
import pytest

from src.extract import RAW_DIR, extract_pages, main, report_file
from src.page_checks import check_page

# Long enough not to be "very short", with correct brackets, numbers and letters.
GOOD_PAGE = "المادة (1): تسمى هذه التعليمات تعليمات الجامعة الأردنية رقم (94) لسنة 1999 (1)\n" * 3


def kinds(text: str) -> list[str]:
    return [issue.kind for issue in check_page(text)]


def test_good_page_is_not_suspicious() -> None:
    assert check_page(GOOD_PAGE) == []


@pytest.mark.parametrize("text", ["", " \n\t\xa0", "\u200b\ufeff\n"])
def test_page_without_visible_text_is_empty(text: str) -> None:
    assert kinds(text) == ["empty"]


def test_very_short_page_is_flagged() -> None:
    assert kinds("الخطة الدراسية") == ["very short"]


def test_very_short_limit_is_100_visible_characters() -> None:
    assert kinds("ب " * 99) == ["very short"]
    assert kinds("ب " * 100) == []


@pytest.mark.parametrize(
    "wrong",
    ["األردنية", "اإلنجليزية", "اآلتي", "حاالت", "ُتسمى", "بدلا ً", "الأ\u200bردنية", "الجام\ufffdة"],
)
def test_jumbled_letters_are_flagged(wrong: str) -> None:
    assert kinds(f"{GOOD_PAGE} {wrong}") == ["jumbled letters"]


@pytest.mark.parametrize("wrong", ["تاريخ 1481/2017(", ")1984 ) لسنة", "المادة6", "65ر3", "24/7/20025"])
def test_jumbled_numbers_are_flagged(wrong: str) -> None:
    assert kinds(f"{GOOD_PAGE} {wrong}") == ["jumbled numbers"]


@pytest.mark.parametrize(
    "correct",
    ["الأردنية", "حالات", "بدلاً", "يُعمل", "ب. (10) 18", "7/1/43/8418", "30/4/2003 (2)", "الأردنية\u200b"],
)
def test_correct_text_is_not_flagged(correct: str) -> None:
    assert check_page(f"{GOOD_PAGE} {correct}") == []


def test_issue_has_count_and_whole_word() -> None:
    [issue] = check_page(f"{GOOD_PAGE} الجامعة األردنية حاالت")
    assert (issue.count, issue.example) == (2, "األردنية")


def test_unsupported_file_type_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Unsupported file type '\.docx': rules\.docx"):
        extract_pages(tmp_path / "rules.docx")


def test_extractor_can_be_swapped() -> None:
    class FakeOcr:
        def extract_pages(self, path: Path) -> list[str]:
            return [f"ocr {path.name}"]

    assert extract_pages(Path("a.pdf"), {".pdf": FakeOcr()}) == ["ocr a.pdf"]


def test_pdf_keeps_blank_pages_so_numbers_match_the_original(tmp_path: Path) -> None:
    path = tmp_path / "two.PDF"
    with pymupdf.open() as document:
        document.new_page()
        document.new_page().insert_text((72, 72), "hello")
        document.save(path)
    pages = extract_pages(path)
    assert [page.strip() for page in pages] == ["", "hello"]


def test_report_shows_counts_and_hidden_characters() -> None:
    page = f"{GOOD_PAGE} الأ\u200bردنية"
    lines = report_file("a.txt", [GOOD_PAGE, page]).splitlines()
    assert lines[0] == f"a.txt: pages=2 characters={len(GOOD_PAGE) + len(page)} suspicious=1"
    assert lines[1] == "    page 2: jumbled letters x1 (e.g. الأ\\u200bردنية)"


# Checks on the real documents


def raw_checksums() -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in RAW_DIR.iterdir()}


def test_report_covers_all_15_files_and_leaves_them_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    before = raw_checksums()
    main()
    output = capsys.readouterr().out
    assert len(before) == 15
    assert "Files read: 15" in output
    for name in before:
        pages = r"\d+" if name.endswith(".pdf") else "1"
        line = rf"^{re.escape(name)}: pages={pages} characters=[1-9]\d* suspicious=\d+$"
        assert re.search(line, output, re.MULTILINE)
    assert raw_checksums() == before


@pytest.mark.parametrize(
    ("name", "page_count"), [("bachelor_degree_2017_ar.pdf", 31), ("phd_degree_2012_ar.pdf", 12)]
)
def test_blank_first_pages_are_flagged(name: str, page_count: int) -> None:
    pages = extract_pages(RAW_DIR / name)
    assert len(pages) == page_count
    assert kinds(pages[0]) == ["empty"]


@pytest.mark.parametrize("path", sorted(RAW_DIR.glob("*.pdf")), ids=lambda path: path.name)
def test_every_pdf_page_with_swapped_lam_alef_is_flagged(path: Path) -> None:
    wrong_pages = [page for page in extract_pages(path) if "األ" in page]
    assert wrong_pages
    assert all("jumbled letters" in kinds(page) for page in wrong_pages)
