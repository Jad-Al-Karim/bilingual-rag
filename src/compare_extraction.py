"""Compare OCR with PyMuPDF on every PDF page and save one CSV row per page.

Neither is fully correct, but each is reliable about something different:
- The PDF stores correct digits, so a number that OCR lacks is probably misread.
- Words without an alef cannot have the lam-alef error, so one that OCR lacks
  probably points to text that OCR lost or misread.

Usage: python -m src.compare_extraction   (takes about a minute)
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

from src.extract import RAW_DIR, PyMuPdfExtractor
from src.extraction_choice import load_config
from src.ocr import TesseractExtractor

OUTPUT = Path(__file__).resolve().parent.parent / "results" / "extraction_comparison.csv"
IGNORED = re.compile("[\u064b-\u0652\u0640\u200b-\u200f]")  # diacritics, stretching, hidden characters


def numbers(text: str) -> Counter[str]:
    """Count the runs of digits."""
    return Counter(re.findall(r"\d+", text))


def safe_words(text: str) -> Counter[str]:
    """Count the words of 3+ letters without any alef, which PyMuPDF reads reliably."""
    words = re.findall("[\u0621-\u064a]{3,}", IGNORED.sub("", text))
    return Counter(word for word in words if not re.search("[اأإآ]", word))


def compare_page(layer: str, ocr: str) -> dict[str, object]:
    """Return how many of PyMuPDF's numbers and safe words OCR also has."""
    layer_numbers, ocr_numbers = numbers(layer), numbers(ocr)
    layer_words = safe_words(layer)
    return {
        "numbers": layer_numbers.total(),
        "numbers_found": (layer_numbers & ocr_numbers).total(),
        "words": layer_words.total(),
        "words_found": (layer_words & safe_words(ocr)).total(),
        "numbers_only_in_pymupdf": " ".join((layer_numbers - ocr_numbers).elements()),
        "numbers_only_in_ocr": " ".join((ocr_numbers - layer_numbers).elements()),
    }


def compare_file(path: Path, ocr: TesseractExtractor, pymupdf_pages: list[int]) -> list[dict[str, object]]:
    """Return one row per page, with the extractor chosen for it."""
    pairs = zip(PyMuPdfExtractor().extract_pages(path), ocr.extract_pages(path), strict=True)
    return [
        {
            "file": path.name,
            "page": number,
            "chosen": "pymupdf" if number in pymupdf_pages else "ocr",
            **compare_page(layer, text),
        }
        for number, (layer, text) in enumerate(pairs, start=1)
    ]


def summarize(name: str, rows: list[dict[str, object]]) -> str:
    """Return one line with the totals."""
    total = {key: sum(row[key] for row in rows) for key in ("numbers", "numbers_found", "words", "words_found")}
    return (
        f"{name}: OCR has {total['numbers_found']}/{total['numbers']} numbers "
        f"and {total['words_found']}/{total['words']} safe words"
    )


def main() -> None:
    """Compare all PDFs, print the totals and save the rows."""
    sys.stdout.reconfigure(encoding="utf-8")
    config = load_config()
    ocr = TesseractExtractor(config.language, config.dpi, config.page_layout)
    rows: list[dict[str, object]] = []
    for path in sorted(RAW_DIR.glob("*.pdf")):
        file_rows = compare_file(path, ocr, config.pymupdf_pages.get(path.name, []))
        print(summarize(path.name, file_rows), flush=True)
        rows += file_rows
    print(summarize("all PDFs", rows))
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
