"""Find where sentences end in the clean text.

Lines still end where the page or website ended them, so a line break alone does
not end a sentence.
"""

import bisect
import re

from src.headings import DIACRITIC, Heading

Span = tuple[int, int]

# Item labels: one letter or a number, such as "أ-", "هـ.", "3-" and "2(4)-".
ITEM = r"(?:هـ|[ء-ي]|\d{1,2})(?:\s*\(\d+\))*\s*[-–.)]"
STARTS_ITEM = re.compile(rf"[\"' ]*(?:{ITEM}|[-–·*\uf02d])")
END_MARK = r"[.؟!؛][\"')\]]*(?=\s)"
CANDIDATE = re.compile(rf"{END_MARK}|\n+")
LABEL_WORD = re.compile(r"هـ|[ء-ي]|\d{1,2}|[أا]ولا|ثانيا|ثالثا|رابعا|خامسا")


def is_only_labels(text: str) -> bool:
    """Return whether the text is only item labels, such as "أ." or "ثانيا.".

    They stay with the text after them. This also keeps the rows of a grade table,
    such as "أ 4", together.
    """
    words = re.findall(r"\w+", re.sub(DIACRITIC, "", text))
    return all(LABEL_WORD.fullmatch(word) for word in words)


def ends_sentence(text: str, match: re.Match[str], line_start: int) -> bool:
    """Decide whether one end mark or line break really ends a sentence."""
    if is_only_labels(text[line_start : match.start()]):
        return False
    return match[0][0] != "\n" or len(match[0]) > 1 or STARTS_ITEM.match(text, match.end()) is not None


def trim(text: str, start: int, end: int) -> Span:
    """Move both ends inwards past spaces and line breaks."""
    part = text[start:end]
    return start + len(part) - len(part.lstrip()), end - len(part) + len(part.rstrip())


def cut(text: str, start: int, end: int, cuts: list[int]) -> list[Span]:
    """Split start to end at the given positions, dropping parts with only spaces."""
    edges = [start, *cuts, end]
    spans = [trim(text, left, right) for left, right in zip(edges, edges[1:])]
    return [span for span in spans if span[0] < span[1]]


def split_sentences(text: str, headings: list[Heading]) -> list[Span]:
    """Return the start and end of every sentence, in order.

    A heading starts a new sentence and stays with the text after it, because
    "المادة (6)" at the end of a chunk would cite an article the chunk does not have.
    """
    starts = [heading.start for heading in headings]
    cuts: set[int] = set()
    for previous, heading in zip([None, *headings], headings):
        if previous is None or text[previous.title_end : heading.start].strip():
            cuts.add(heading.start)
    for match in CANDIDATE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        index = bisect.bisect_right(starts, match.start()) - 1
        if index >= 0:
            title_end = headings[index].title_end
            if not text[title_end : match.end()].strip():
                continue  # nothing after the heading yet
            line_start = max(line_start, title_end)
        if ends_sentence(text, match, line_start):
            cuts.add(match.end())
    return cut(text, 0, len(text), sorted(cuts))
