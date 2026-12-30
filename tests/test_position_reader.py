"""Tests for the reader that sorts letter shapes by position."""

import re
from collections import Counter

import pytest

from src.extract import RAW_DIR, PyMuPdfExtractor
from src.position_reader import Glyph, PositionExtractor, line_text, plain_letters, turn_numbers_and_latin

PDFS = sorted(RAW_DIR.glob("*.pdf"))


def test_shapes_become_normal_arabic_letters() -> None:
    assert plain_letters("\ufefb") == "لا"
    assert plain_letters("\ufbfe") == "ي"  # Persian yeh, drawn the same way
    assert plain_letters("٪") == "٪"


def test_letters_are_read_from_right_to_left_and_gaps_become_spaces() -> None:
    glyphs = [Glyph("ب", 0, 5, 0, 10), Glyph("ا", 10, 15, 0, 10), Glyph("ل", 15, 20, 0, 10)]
    assert line_text(glyphs) == "لا ب"


def test_diacritic_stays_with_its_letter() -> None:
    # The mark is drawn just left of the ت, where the next letter begins.
    glyphs = [Glyph("ت", 10, 14, 0, 10), Glyph("\u064f", 9.6, 9.6, 0, 10), Glyph("س", 3, 10, 0, 10)]
    assert line_text(glyphs) == "ت\u064fس"


@pytest.mark.parametrize(
    ("read_from_right", "expected"),
    [
        (")7102/1841( خيرات 7102/11/72", "(1481/2017) خيرات 27/11/2017"),
        (")%51(", "(15%)"),
        ("%54", "45%"),
        ("56.3 – 4", "3.65 – 4"),
        ("bew ISI", "ISI web"),
    ],
)
def test_numbers_latin_and_brackets(read_from_right: str, expected: str) -> None:
    assert turn_numbers_and_latin(read_from_right, mirror=True) == expected


@pytest.mark.parametrize("path", PDFS, ids=lambda path: path.stem)
def test_no_number_is_lost_or_invented(path) -> None:
    """PyMuPDF's text has the right numbers in the wrong places, so it can check ours."""
    def numbers(pages: list[str]) -> Counter[str]:
        return Counter(re.findall(r"\d+", "\n".join(pages)))

    assert numbers(PositionExtractor().extract_pages(path)) == numbers(PyMuPdfExtractor().extract_pages(path))
