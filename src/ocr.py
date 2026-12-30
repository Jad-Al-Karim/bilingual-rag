"""Read PDF pages by looking at them, using Tesseract OCR.

This avoids the wrong letter codes stored in our PDFs, but OCR can misread a
number without any warning. src/compare_extraction.py lists those numbers.
"""

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf

# The Windows installer does not add Tesseract to PATH.
WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

# Pages are independent, so a few at once is faster without filling the CPU.
PARALLEL_PAGES = 4


def find_tesseract() -> str:
    """Return the Tesseract program, or explain that it is missing."""
    found = shutil.which("tesseract")
    if found:
        return found
    if WINDOWS_TESSERACT.exists():
        return str(WINDOWS_TESSERACT)
    raise FileNotFoundError("Tesseract is not installed. Install it with the Arabic data ('ara').")


class TesseractExtractor:
    """Turn each PDF page into an image and read the image."""

    def __init__(self, language: str, dpi: int, page_layout: int) -> None:
        self.language = language
        self.dpi = dpi
        self.page_layout = page_layout

    def extract_pages(self, path: Path) -> list[str]:
        """Return the text of each page, in order. Blank pages give empty text."""
        with pymupdf.open(path) as document:
            images = [self._render(page) for page in document]
        with ThreadPoolExecutor(PARALLEL_PAGES) as pool:
            return list(pool.map(self._read_image, images))

    def _render(self, page: pymupdf.Page) -> bytes:
        return page.get_pixmap(dpi=self.dpi, colorspace=pymupdf.csGRAY).tobytes("png")

    def _read_image(self, image: bytes) -> str:
        """Run Tesseract on one image. It fails loudly, never with empty text."""
        command = [find_tesseract(), "-", "-", "-l", self.language]
        command += ["--psm", str(self.page_layout), "--dpi", str(self.dpi)]
        # One thread each: the pages already run in parallel.
        env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        result = subprocess.run(command, input=image, capture_output=True, env=env)
        if result.returncode != 0:
            raise RuntimeError(f"Tesseract failed: {result.stderr.decode('utf-8', 'replace').strip()}")
        return result.stdout.decode("utf-8").replace("\r\n", "\n").strip()
