"""Read PDF pages by the position of each letter shape on the page.

PyMuPDF's normal text puts the letters of our PDFs in the wrong order (األ for
الأ) and drops some of them. The shapes and their positions are correct, so
sorting the shapes by position gives the text as a reader sees it.
"""

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import pymupdf

# The fonts share some shapes with Persian. These are the Arabic letters shown.
PERSIAN_TO_ARABIC = str.maketrans({"\u06cc": "ي", "\u06a9": "ك", "\u06be": "ه", "\u06c1": "ه"})

# Numbers and Latin words run left to right, so they come out backwards when a line
# is read from the right. A separator belongs to a number only between two digits
# (27/11/2017, 3.65). A percent sign drawn on the right of a number comes with it.
BACKWARDS = re.compile(
    r"(?<![A-Za-z])[%٪]?[0-9]+(?:[.,/:\-][0-9]+)*(?![A-Za-z])"
    r"|[A-Za-z0-9](?:[A-Za-z0-9 .,/:'@\-]*[A-Za-z0-9])?"
)

# Two PDFs store the bracket shape that is drawn, so an opening bracket is stored
# as ")". The master's PDF stores the real bracket. The order shows which one it is.
MIRROR = str.maketrans("()[]{}«»", ")(][}{»«")
DRAWN_BRACKETS = re.compile(r"\)[^()]*\(")
REAL_BRACKETS = re.compile(r"\([^()]*\)")

# The id of a letter that has no shape of its own, because it is part of the shape
# before it: the alef of a joined لا.
PART_OF_PREVIOUS = -1

# All sizes below are shares of the letter size.
SAME_LINE = 0.45  # keeps a raised note number, such as (9), on the line of its article
PARAGRAPH_GAP = 1.9  # a larger distance between baselines starts a new paragraph
STORED_SPACE_GAP = 0.1  # an empty gap that also holds a stored space
WIDE_GAP = 0.35  # an empty gap without a stored space, such as between table cells
DIACRITIC_SHIFT = 0.07  # a diacritic is drawn up to this far left of its letter


@dataclass(frozen=True)
class Glyph:
    """One drawn shape. A joined shape such as لا holds two letters."""

    text: str
    left: float
    right: float
    baseline: float
    size: float

    @property
    def is_diacritic(self) -> bool:
        return bool(unicodedata.combining(self.text[0]))

    @property
    def reading_position(self) -> float:
        """Where the glyph starts for a right-to-left reader."""
        return self.left + DIACRITIC_SHIFT * self.size if self.is_diacritic else self.right


def plain_letters(shape: str) -> str:
    """Turn a drawn shape, such as ﻻ, into normal letters. Other characters stay."""
    if "\ufb50" <= shape <= "\ufdff" or "\ufe70" <= shape <= "\ufefc":
        shape = unicodedata.normalize("NFKC", shape)
    return shape.translate(PERSIAN_TO_ARABIC)


def read_glyphs(page: pymupdf.Page) -> list[Glyph]:
    """Return every visible shape and space of the page."""
    glyphs = []
    for span in page.get_texttrace():
        for code, glyph_id, (_, baseline), (left, _, right, _) in span["chars"]:
            char = chr(code)
            if glyph_id == PART_OF_PREVIOUS and glyphs:
                glyphs[-1] = replace(glyphs[-1], text=glyphs[-1].text + plain_letters(char))
            elif char.isspace() or unicodedata.category(char) not in ("Cf", "Cc"):
                glyphs.append(Glyph(plain_letters(char), left, right, baseline, span["size"]))
    return glyphs


def group_lines(glyphs: list[Glyph]) -> list[list[Glyph]]:
    """Group glyphs that share a baseline, from the top of the page to the bottom."""
    lines: list[list[Glyph]] = []
    # Large glyphs first, so a small raised number joins a line and never starts one.
    for glyph in sorted(glyphs, key=lambda item: -item.size):
        for line in lines:
            if abs(line[0].baseline - glyph.baseline) < SAME_LINE * line[0].size:
                line.append(glyph)
                break
        else:
            lines.append([glyph])
    return sorted(lines, key=lambda line: line[0].baseline)


def line_text(glyphs: list[Glyph]) -> str:
    """Return one line from right to left. Numbers and Latin words are still backwards.

    Words are separated by the empty gaps on the page, because the PDFs also
    store spaces on top of other words.
    """
    spaces = [(glyph.left + glyph.right) / 2 for glyph in glyphs if glyph.text.isspace()]
    visible = sorted((glyph for glyph in glyphs if not glyph.text.isspace()), key=lambda g: -g.reading_position)
    text = ""
    left_edge = visible[0].right if visible else 0.0
    for glyph in visible:
        gap = left_edge - glyph.right
        has_space = any(glyph.right < middle < left_edge for middle in spaces)
        limit = STORED_SPACE_GAP if has_space else WIDE_GAP
        if gap > limit * glyph.size and not glyph.is_diacritic:
            text += " "
        text += glyph.text
        if not glyph.is_diacritic:
            left_edge = min(left_edge, glyph.left)
    return text


def turn_numbers_and_latin(text: str, mirror: bool) -> str:
    """Put numbers and Latin words the right way round, and mirror the other brackets if needed."""
    table = MIRROR if mirror else {}
    parts: list[str] = []
    position = 0
    for match in BACKWARDS.finditer(text):
        parts += [text[position : match.start()].translate(table), match.group()[::-1]]
        position = match.end()
    return "".join(parts) + text[position:].translate(table)


def page_text(page: pymupdf.Page) -> str:
    """Return the page as lines, with an empty line between paragraphs."""
    parts: list[str] = []
    previous = None
    for line in group_lines(read_glyphs(page)):
        text = line_text(line)
        if not text:
            continue
        baseline, size = line[0].baseline, line[0].size
        if previous is not None and baseline - previous > PARAGRAPH_GAP * size:
            parts.append("")
        parts.append(text)
        previous = baseline
    text = "\n".join(parts)
    mirror = len(DRAWN_BRACKETS.findall(text)) >= len(REAL_BRACKETS.findall(text))
    return turn_numbers_and_latin(text, mirror)


class PositionExtractor:
    """Read the shapes drawn in a PDF, in the order they appear on the page."""

    def extract_pages(self, path: Path) -> list[str]:
        """Return the text of each page, in order. Blank pages give empty text."""
        with pymupdf.open(path) as document:
            return [page_text(page) for page in document]
