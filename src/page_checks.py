"""Find pages whose extracted text looks wrong.

The checks only point at pages that need a human or a second extractor. They
never change the text, and a page without issues is not proven correct: an error
that produces a normal-looking word (خالف for خلاف) cannot be found by a pattern.
"""

import re
from dataclasses import dataclass

# The shortest page with real text in our PDFs has 561 characters, so 100 is far
# below normal pages and still catches a page that holds only a title or a number.
MIN_VISIBLE_CHARACTERS = 100

ZERO_WIDTH = "\u200b\u200c\u200d\u200e\u200f\ufeff"
LETTER = "[\u0621-\u064a]"
DIACRITIC = "[\u064b-\u0652]"

JUMBLED_LETTERS = re.compile(
    "|".join(
        [
            # Swapped lam-alef: األ for الأ, اال for الا. Arabic never has an alef
            # followed by another alef, so this does not match correct words.
            "ا[أإآا]",
            # A diacritic with no letter before it was moved away from its letter.
            f"(?<!{LETTER})(?<!{DIACRITIC}){DIACRITIC}",
            # A hidden character inside a word makes it fail an exact search.
            f"(?<={LETTER})[{ZERO_WIDTH}]+(?={LETTER})",
            # The character PDF tools write when they cannot decode a letter.
            "\ufffd",
        ]
    )
)

JUMBLED_NUMBERS = re.compile(
    "|".join(
        [
            # Reversed brackets: 1481/2017( or )1984. Correct text has a space
            # outside a bracket, as in "1999 (1)", so that does not match.
            r"\d\(|\)\d",
            # A number stuck to a word: المادة6 or 65ر3.
            rf"{LETTER}\d|\d{LETTER}",
            # A date with an impossible year: 24/7/20025.
            r"\b\d{1,2}/\d{1,2}/\d{5,}",
        ]
    )
)


@dataclass(frozen=True)
class Issue:
    """One kind of problem on a page, with a real example to look at."""

    kind: str
    count: int = 1
    example: str = ""


def count_visible(text: str) -> int:
    """Count characters a reader can see, so a page of hidden characters is empty."""
    return sum(not char.isspace() and char not in ZERO_WIDTH for char in text)


def word_around(text: str, match: re.Match[str]) -> str:
    """Return the whole word containing the match, because a fragment is hard to read."""
    start, end = match.span()
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return text[start:end]


def find_pattern(kind: str, pattern: re.Pattern[str], text: str) -> list[Issue]:
    """Return one issue that sums up all matches, or nothing."""
    matches = list(pattern.finditer(text))
    if not matches:
        return []
    return [Issue(kind, len(matches), word_around(text, matches[0]))]


def check_page(text: str) -> list[Issue]:
    """Return every issue found on one page. An empty list means not suspicious."""
    visible = count_visible(text)
    if visible == 0:
        return [Issue("empty")]
    issues = [Issue("very short")] if visible < MIN_VISIBLE_CHARACTERS else []
    issues += find_pattern("jumbled letters", JUMBLED_LETTERS, text)
    issues += find_pattern("jumbled numbers", JUMBLED_NUMBERS, text)
    return issues
