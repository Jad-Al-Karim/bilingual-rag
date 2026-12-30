"""Read raw documents as text and report pages that look wrong.

Usage: python -m src.extract
"""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import pymupdf

from src.page_checks import Issue, check_page

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


class Extractor(Protocol):
    """Anything that turns a file into page texts, so S02 can add OCR beside PyMuPDF."""

    def extract_pages(self, path: Path) -> list[str]:
        """Return the text of each page, in order. Blank pages stay in the list."""
        ...


class TxtExtractor:
    """Read a UTF-8 text file as one page, because TXT files have no pages."""

    def extract_pages(self, path: Path) -> list[str]:
        """Return the whole file. Line endings become \\n, the same as in PDF text."""
        return [path.read_text(encoding="utf-8")]


class PyMuPdfExtractor:
    """Read the text stored inside a PDF. It does not read text in images."""

    def extract_pages(self, path: Path) -> list[str]:
        """Return the text exactly as PyMuPDF gives it, errors included."""
        with pymupdf.open(path) as document:
            return [page.get_text() for page in document]


EXTRACTORS: dict[str, Extractor] = {".txt": TxtExtractor(), ".pdf": PyMuPdfExtractor()}


def extract_pages(path: Path, extractors: Mapping[str, Extractor] = EXTRACTORS) -> list[str]:
    """Extract a file with the extractor for its type.

    An unknown type is an error: skipping it would silently lose a document.
    """
    extractor = extractors.get(path.suffix.lower())
    if extractor is None:
        supported = ", ".join(sorted(extractors))
        raise ValueError(f"Unsupported file type '{path.suffix}': {path.name}. Supported: {supported}")
    return extractor.extract_pages(path)


def format_issue(issue: Issue) -> str:
    """Describe an issue. Hidden characters are written as codes so they can be seen."""
    if not issue.example:
        return issue.kind
    return f"{issue.kind} x{issue.count} (e.g. {show_hidden(issue.example)})"


def show_hidden(text: str) -> str:
    """Replace unprintable characters with their code, such as \\u200b."""
    return "".join(char if char.isprintable() else f"\\u{ord(char):04x}" for char in text)


def report_file(name: str, pages: list[str]) -> str:
    """Return a summary line for one file, then one line per suspicious page."""
    found = [(number, check_page(text)) for number, text in enumerate(pages, start=1)]
    suspicious = [(number, issues) for number, issues in found if issues]
    characters = sum(len(text) for text in pages)
    lines = [f"{name}: pages={len(pages)} characters={characters} suspicious={len(suspicious)}"]
    for number, issues in suspicious:
        lines.append(f"    page {number}: " + "; ".join(format_issue(issue) for issue in issues))
    return "\n".join(lines)


def main(raw_dir: Path = RAW_DIR) -> None:
    """Extract every file in the folder and print the report."""
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic crashes on the default Windows code page
    paths = sorted(path for path in raw_dir.iterdir() if path.is_file())
    if not paths:
        raise SystemExit(f"No files found in {raw_dir}")
    for path in paths:
        print(report_file(path.name, extract_pages(path)))
    print(f"Files read: {len(paths)}")


if __name__ == "__main__":
    main()
