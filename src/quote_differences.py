"""Show how a failed quote differs from the text of its chunk.

This only describes quotes that src/citations.py could not place. It never decides a citation.
"""

from dataclasses import dataclass
from difflib import SequenceMatcher

# Words around the best match that are also compared, for quotes with added or missing words.
MARGIN = 5


@dataclass(frozen=True)
class QuoteDifference:
    """The nearest text in the chunk, and what is different in the quote."""

    closest_text: str  # empty if the quote shares no word with the chunk
    similarity: float  # from 0 to 1, compared letter by letter without spaces
    differences: str  # such as "باستهناء -> باستثناء", the quote first and the text second


def compare_quote(quote: str, text: str) -> QuoteDifference:
    """Find the part of the text that is most like the quote, and list the words that differ."""
    quote_words, text_words = quote.split(), text.split()
    anchor = SequenceMatcher(None, quote_words, text_words, autojunk=False).find_longest_match()
    if anchor.size == 0:
        return QuoteDifference("", 0.0, "")
    start = max(0, anchor.b - anchor.a - MARGIN)
    end = anchor.b - anchor.a + len(quote_words) + MARGIN
    window = text_words[start:end]
    changes = SequenceMatcher(None, quote_words, window, autojunk=False).get_opcodes()
    # Text before and after the quote is only there because of the margin.
    if changes[0][0] == "insert":
        changes = changes[1:]
    if changes[-1][0] == "insert":
        changes = changes[:-1]
    # A wrong first or last word is replaced by as many words, not by the whole margin.
    kind, a, b, c, d = changes[0]
    if kind == "replace":
        changes[0] = (kind, a, b, max(c, d - (b - a)), d)
    kind, a, b, c, d = changes[-1]
    if kind == "replace":
        changes[-1] = (kind, a, b, c, min(d, c + b - a))
    closest = window[changes[0][3] : changes[-1][4]]
    different = [
        f"{' '.join(quote_words[a:b]) or '(nothing)'} -> {' '.join(window[c:d]) or '(nothing)'}"
        for kind, a, b, c, d in changes
        if kind != "equal"
    ]
    similarity = SequenceMatcher(None, "".join(quote_words), "".join(closest), autojunk=False).ratio()
    return QuoteDifference(" ".join(closest), round(similarity, 3), "; ".join(different))
