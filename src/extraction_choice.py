"""Apply the extraction choices saved in configs/extraction.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.extract import Extractor, PyMuPdfExtractor, TxtExtractor
from src.normalize import normalize
from src.ocr import TesseractExtractor

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "extraction.yaml"


@dataclass(frozen=True)
class ExtractionConfig:
    """The choices made in S02."""

    language: str
    dpi: int
    page_layout: int
    pymupdf_pages: dict[str, list[int]]
    normalization: str


def load_config(path: Path = CONFIG_PATH) -> ExtractionConfig:
    """Read the YAML file. A missing setting is an error, not a hidden default."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExtractionConfig(
        **data["ocr"], pymupdf_pages=data["pymupdf_pages"], normalization=data["normalization"]
    )


class ChosenPdfExtractor:
    """Use OCR for a PDF, except on the pages where PyMuPDF was better."""

    def __init__(self, ocr: Extractor, text_layer: Extractor, pymupdf_pages: dict[str, list[int]]) -> None:
        self.ocr = ocr
        self.text_layer = text_layer
        self.pymupdf_pages = pymupdf_pages

    def extract_pages(self, path: Path) -> list[str]:
        """Return one text per page, each from the extractor chosen for that page."""
        pages = self.ocr.extract_pages(path)
        chosen = self.pymupdf_pages.get(path.name, [])
        if chosen:
            layer = self.text_layer.extract_pages(path)
            for number in chosen:
                pages[number - 1] = layer[number - 1]
        return pages


class NormalizingExtractor:
    """Normalize the text of another extractor, so both file types are treated the same."""

    def __init__(self, extractor: Extractor, form: str) -> None:
        self.extractor = extractor
        self.form = form

    def extract_pages(self, path: Path) -> list[str]:
        """Return the other extractor's pages in the chosen Unicode form."""
        return [normalize(page, self.form) for page in self.extractor.extract_pages(path)]


def build_extractors(config: ExtractionConfig) -> dict[str, Extractor]:
    """Return the chosen extractor for each file type, for src.extract.extract_pages."""
    ocr = TesseractExtractor(config.language, config.dpi, config.page_layout)
    pdf = ChosenPdfExtractor(ocr, PyMuPdfExtractor(), config.pymupdf_pages)
    return {
        ".txt": NormalizingExtractor(TxtExtractor(), config.normalization),
        ".pdf": NormalizingExtractor(pdf, config.normalization),
    }
