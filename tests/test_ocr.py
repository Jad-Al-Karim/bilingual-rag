"""Tests for S02: OCR, the choice per page and the comparison."""

from pathlib import Path

import pymupdf
import pytest

from src import ocr
from src.compare_extraction import compare_page
from src.extract import RAW_DIR, extract_pages
from src.extraction_choice import ChosenPdfExtractor, build_extractors, load_config
from src.ocr import TesseractExtractor

BACHELOR = RAW_DIR / "bachelor_degree_2017_ar.pdf"


class FakeExtractor:
    """Return fixed pages, so a test does not wait for real OCR."""

    def __init__(self, *pages: str) -> None:
        self.pages = pages

    def extract_pages(self, path: Path) -> list[str]:
        return list(self.pages)


def configured_ocr() -> TesseractExtractor:
    config = load_config()
    return TesseractExtractor(config.language, config.dpi, config.page_layout)


@pytest.fixture(scope="module")
def two_real_pages(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Copy the blank page 1 and page 2 of the bachelor PDF, because 31 pages are slow."""
    path = tmp_path_factory.mktemp("pdf") / "two_pages.pdf"
    with pymupdf.open(BACHELOR) as source, pymupdf.open() as copy:
        copy.insert_pdf(source, from_page=0, to_page=1)
        copy.save(path)
    return path


def test_ocr_reads_a_real_arabic_page_correctly(two_real_pages: Path) -> None:
    blank, page = configured_ocr().extract_pages(two_real_pages)
    assert blank == ""
    # PyMuPDF gives األردنية and 1481/2017( for these two.
    assert "الجامعة الأردنية" in page
    assert "(1481/2017) تاريخ 27/11/2017" in page


def test_tesseract_error_is_raised(two_real_pages: Path) -> None:
    with pytest.raises(RuntimeError, match="Tesseract failed"):
        TesseractExtractor("no_such_language", 200, 4).extract_pages(two_real_pages)


def test_missing_tesseract_has_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr.shutil, "which", lambda name: None)
    monkeypatch.setattr(ocr, "WINDOWS_TESSERACT", Path("no/such/tesseract.exe"))
    with pytest.raises(FileNotFoundError, match="Tesseract is not installed"):
        ocr.find_tesseract()


def test_only_the_listed_pages_come_from_pymupdf() -> None:
    chosen = ChosenPdfExtractor(FakeExtractor("o1", "o2", "o3"), FakeExtractor("p1", "p2", "p3"), {"a.pdf": [2]})
    assert chosen.extract_pages(Path("a.pdf")) == ["o1", "p2", "o3"]
    assert chosen.extract_pages(Path("b.pdf")) == ["o1", "o2", "o3"]


def test_config_names_real_files_and_pages() -> None:
    config = load_config()
    assert "ara" in config.language.split("+")
    for name, numbers in config.pymupdf_pages.items():
        with pymupdf.open(RAW_DIR / name) as document:
            assert all(1 <= number <= len(document) for number in numbers)


def test_chosen_extractors_normalize_txt_files() -> None:
    [text] = extract_pages(RAW_DIR / "fees_refund_2019_ar.txt", build_extractors(load_config()))
    assert "الماد\u064e\u0651ة" in text  # fatha before shadda is the NFC order
    assert "الماد\u0651\u064eة" not in text


def test_comparison_reports_a_misread_percentage() -> None:
    row = compare_page("(%50) عميد", "(9050) عميدء")
    assert row["numbers_only_in_pymupdf"] == "50"
    assert row["numbers_only_in_ocr"] == "9050"
    assert (row["numbers_found"], row["words"], row["words_found"]) == (0, 1, 0)
