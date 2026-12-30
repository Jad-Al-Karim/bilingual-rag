"""Turn an answer and its sources into HTML for the app, with Arabic from right to left.

Everything from the documents, the LLM or the user is escaped, so it is shown as text and can
never run as HTML.
"""

from collections.abc import Sequence
from html import escape

from src.citations import FOUND, find_quote
from src.generate import Citation, is_arabic
from src.retrieve import RetrievedChunk

STYLE = """<style>
.rag-text { white-space: pre-line; line-height: 1.8; text-align: start; }
.rag-answer { font-size: 1.15rem; }
.rag-note { font-size: 0.875rem; opacity: 0.7; }
.rag-source { font-weight: 600; margin-bottom: 0.4rem; text-align: start; }
.rag-passage { border-inline-start: 3px solid #257de0; padding-inline-start: 0.9rem; margin-bottom: 1.2rem; }
.rag-passage mark { background: #ffe58a; color: #191919; }
/* The box follows the language that is typed: each line takes the direction of its first letter. */
.stTextArea textarea { unicode-bidi: plaintext; text-align: start; }
/* An Arabic result is right to left as a whole, with its headings and messages. */
.st-key-result_ar { direction: rtl; text-align: right; }
.st-key-result_ar h3 { text-align: right; }
</style>"""


def text_block(text: str, css_class: str) -> str:
    """Return the text in the direction of its own language, whatever is around it."""
    direction, language = ("rtl", "ar") if is_arabic(text) else ("ltr", "en")
    return f'<div class="rag-text {css_class}" dir="{direction}" lang="{language}">{escape(text)}</div>'


def group_by_passage(citations: Sequence[Citation]) -> list[list[Citation]]:
    """Put citations of the same passage together, so its text is shown once."""
    groups: dict[tuple[str, int, int], list[Citation]] = {}
    for citation in citations:
        chunk = citation.chunk
        groups.setdefault((chunk.doc_id, chunk.start, chunk.end), []).append(citation)
    return list(groups.values())


def highlight(text: str, quotes: Sequence[str]) -> str:
    """Return the escaped text with each quote marked. A quote that is not in the text marks nothing."""
    marked = {place for quote in quotes for start, end in find_quote(text, quote) for place in range(start, end)}
    parts, inside = [], False
    for place, letter in enumerate(text):
        if (place in marked) != inside:
            parts.append("</mark>" if inside else "<mark>")
            inside = not inside
        parts.append(escape(letter))
    return "".join(parts) + ("</mark>" if inside else "")


def passage_block(source: str, text: str, quotes: Sequence[str] = ()) -> str:
    """Return one passage below the name of its source."""
    direction, language = ("rtl", "ar") if is_arabic(text) else ("ltr", "en")
    return (
        f'<div class="rag-passage" dir="{direction}" lang="{language}"><div class="rag-source">{escape(source)}</div>'
        f'<div class="rag-text">{highlight(text.strip(), quotes)}</div></div>'
    )


def cited_block(citations: Sequence[Citation]) -> str:
    """Return a cited passage with the document, the articles and the marked quotes."""
    cited = {article for citation in citations for article in citation.articles}
    articles = [article for article in citations[0].chunk.articles if article in cited]  # each once, in document order
    source = "، ".join([citations[0].document, *articles])
    return passage_block(source, citations[0].chunk.text, [citation.quote for citation in citations])


def is_uncertain(citations: Sequence[Citation]) -> bool:
    """Say whether all articles of the passage are cited, because the quote did not show which one."""
    return any(citation.quote_check != FOUND and len(citation.articles) > 1 for citation in citations)


def retrieved_block(chunk: RetrievedChunk, titles: dict[str, str]) -> str:
    """Return a passage that the LLM was given, with every article in it."""
    return passage_block("، ".join([titles[chunk.doc_id], *chunk.articles]), chunk.text)
