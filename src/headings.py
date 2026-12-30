"""Find the article and section headings of a clean document.

Answers cite an article, so every position in the text must be traceable to the
heading above it.
"""

import re
from dataclasses import dataclass

DIACRITIC = "[\u064b-\u0652]"
ARTICLE_WORD = "".join(f"{letter}{DIACRITIC}*" for letter in "المادة")
ARTICLE = re.compile(rf"^{ARTICLE_WORD} ?(?:\( ?(\d+) ?\)|(\d+))", re.MULTILINE)
# What can follow the number and still belong to the heading: punctuation, note
# numbers such as "(3)" or "16", and the notes in square brackets that S03 added.
REST_OF_ARTICLE_HEADING = re.compile(r"(?:\[[^\]\n]*\]|[^\w\n]|\d)*")

# The list of amendments after the last article starts in one of these ways.
AMENDMENTS = re.compile(r"^(?:\*|\(1\) |\d+ الرقم$|معدلة بقرار)", re.MULTILINE)
AMENDMENTS_TITLE = re.compile(r"^ملاحظات$", re.MULTILINE)

LINE_WITH_TEXT = re.compile(r"^.*\S.*$", re.MULTILINE)
# It has no closing punctuation. Starting with a letter excludes bullets and table rows.
SECTION_TITLE = re.compile(rf"[^\W\d_].*[^\W\d_]{DIACRITIC}*")
MAX_SECTION_LENGTH = 60


@dataclass(frozen=True)
class Heading:
    """A heading, which applies from its start until the next heading.

    The label is None where a new part starts without a heading of its own.
    """

    label: str | None
    start: int
    title_end: int


def find_articles(text: str) -> list[Heading]:
    """Return the article headings, numbered 1, 2, 3 and so on.

    Only the next expected number is accepted. A wrapped line can also start with a
    reference, such as "المادة (26)، وتحديثها" inside Article 27.
    """
    articles: list[Heading] = []
    for match in ARTICLE.finditer(text):
        number = int(match[1] or match[2])
        if number == len(articles) + 1:
            title_end = REST_OF_ARTICLE_HEADING.match(text, match.end()).end()
            articles.append(Heading(f"المادة {number}", match.start(), title_end))
    return articles


def find_section_before(text: str, previous: Heading, article: Heading) -> Heading | None:
    """Return the section heading on the line just before an article, if there is one."""
    lines = list(LINE_WITH_TEXT.finditer(text, previous.title_end, article.start))
    if not lines:
        return None
    line = lines[-1]
    title = line[0].strip()
    # A line that starts at title_end is the rest of the previous article's own line.
    starts_a_line = text[line.start() - 1] == "\n"
    if starts_a_line and SECTION_TITLE.fullmatch(title) and len(title) <= MAX_SECTION_LENGTH:
        return Heading(title, line.start(), line.end())
    return None


def find_amendments(text: str, last_article: Heading) -> list[Heading]:
    """Return where the list of amendments starts, so it is not cited as the last article."""
    start = AMENDMENTS.search(text, last_article.title_end)
    if start is None:
        return []
    parts = [Heading(None, start.start(), start.start())]
    title = AMENDMENTS_TITLE.search(text, start.start())
    if title:
        parts.append(Heading(title[0], title.start(), title.end()))
    return parts


def find_headings(text: str) -> list[Heading]:
    """Return all headings of a document in order. Text before the first one has none."""
    articles = find_articles(text)
    if not articles:
        return []
    headings = [articles[0]]
    for previous, article in zip(articles, articles[1:]):
        section = find_section_before(text, previous, article)
        headings += [section, article] if section else [article]
    return headings + find_amendments(text, articles[-1])


def labels_between(headings: list[Heading], start: int, end: int) -> list[str]:
    """Return the label of every heading whose text overlaps start to end."""
    ends = [heading.start for heading in headings[1:]] + [end]
    return [
        heading.label
        for heading, heading_end in zip(headings, ends)
        if heading.label and heading.start < end and heading_end > start
    ]
