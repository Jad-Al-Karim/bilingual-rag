"""Find which article a quote is in, from its position in the document.

The LLM copies the sentence that supports its answer. It never names the article: when it chose
from a list of labels, it could cite a section title or the wrong article of a chunk.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.chunk import Chunk
from src.headings import find_headings, labels_between
from src.sentences import Span

FOUND = "found"
# With one of these, the article cannot be known from the quote.
MISSING = "missing"
REPEATED = "repeated"
TOO_SHORT = "too_short"
CHECKS = (FOUND, MISSING, REPEATED, TOO_SHORT)

# Characters without spaces. A shorter quote can match in the wrong place by accident. The shortest
# evidence of our questions has exactly 20. See docs/decisions.md.
MIN_QUOTE_LENGTH = 20
ARTICLE_LABEL = re.compile(r"المادة \d+")


@dataclass(frozen=True)
class QuotePlace:
    """The articles to cite, and how they were found."""

    articles: tuple[str, ...]  # empty if the text is not in an article
    check: str  # one of CHECKS; anything but FOUND means that all articles of the chunk are cited


def only_articles(labels: Sequence[str]) -> tuple[str, ...]:
    """Leave out section titles, such as "المواظبة", which do not say where a rule is."""
    return tuple(label for label in labels if ARTICLE_LABEL.fullmatch(label))


def find_quote(text: str, quote: str) -> list[Span]:
    """Return every place of the quote in the text. Spaces and line breaks are ignored.

    The lines of our documents end where the page ended, so a copied sentence often has a space
    where the text has a line break.
    """
    places = [position for position, letter in enumerate(text) if not letter.isspace()]
    letters = "".join(text[position] for position in places)
    wanted = "".join(quote.split())
    spans: list[Span] = []
    start = letters.find(wanted) if wanted else -1
    while start >= 0:
        spans.append((places[start], places[start + len(wanted) - 1] + 1))
        start = letters.find(wanted, start + 1)
    return spans


def place_quote(quote: str, chunk: Chunk, document_text: str) -> QuotePlace:
    """Return the articles the quote is in, or all articles of the chunk if that is not certain.

    A quote that is there twice is only a problem if the two places are in different articles.
    """
    if document_text[chunk.start : chunk.end] != chunk.text:
        raise ValueError(f"The chunk is not at its position in {chunk.doc_id}. Run python -m src.index again.")
    every_article = only_articles(chunk.articles)
    if len("".join(quote.split())) < MIN_QUOTE_LENGTH:
        return QuotePlace(every_article, TOO_SHORT)
    headings = find_headings(document_text)
    found = {
        only_articles(labels_between(headings, chunk.start + start, chunk.start + end))
        for start, end in find_quote(chunk.text, quote)
    }
    if not found:
        return QuotePlace(every_article, MISSING)
    if len(found) > 1:
        return QuotePlace(every_article, REPEATED)
    return QuotePlace(found.pop(), FOUND)
