"""Split the clean documents at their المادة headings, with exact positions.

Splitting by sentence (src/chunk.py) joins short articles in one chunk. Here a chunk never has
text from two articles, so each vector describes one rule only.

Usage: python -m src.article_chunk
"""

import statistics
import sys

from src.chunk import BgeM3TokenCounter, Chunk, TokenCounter, load_clean_texts, pack, split_long
from src.headings import Heading, find_headings, labels_between
from src.sentences import Span, cut, split_sentences

REPORT_LIMIT = 256


def part_starts(text: str, headings: list[Heading]) -> list[int]:
    """Return where each article, and each list of amendments, starts.

    A section title such as "المواظبة" has no text of its own. It stays with the article below
    it: alone it would be a tiny chunk, and in the chunk above it would name the wrong article.
    """
    starts = []
    for previous, heading in zip([None, *headings], headings):
        if previous is None or text[previous.title_end : heading.start].strip():
            starts.append(heading.start)
    return starts


def chunk_by_article(doc_id: str, text: str, limit: int, counter: TokenCounter) -> list[Chunk]:
    """Split one document into articles, and articles over the limit into groups of sentences."""
    headings = find_headings(text)
    sentences = split_sentences(text, headings)
    spans: list[Span] = []
    for part_start, part_end in cut(text, 0, len(text), part_starts(text, headings)):
        inside = [sentence for sentence in sentences if part_start <= sentence[0] < part_end]
        pieces = [piece for sentence in inside for piece in split_long(text, sentence, limit, counter)]
        spans += pack(text, pieces, limit, counter)
    return [Chunk(doc_id, start, end, text[start:end], labels_between(headings, start, end)) for start, end in spans]


def main() -> int:
    """Chunk every document and print a report. Nothing is saved."""
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic crashes on the default Windows code page
    counter = BgeM3TokenCounter()
    all_sizes: list[int] = []
    for doc_id, text in load_clean_texts().items():
        chunks = chunk_by_article(doc_id, text, REPORT_LIMIT, counter)
        sizes = [counter.count(chunk.text) for chunk in chunks]
        all_sizes += sizes
        print(f"{doc_id}: {len(chunks)} chunks, median {statistics.median(sizes):.0f} tokens, max {max(sizes)}")
    small = sum(size < 30 for size in all_sizes)
    print(
        f"Total: {len(all_sizes)} chunks, median {statistics.median(all_sizes):.0f} tokens, "
        f"max {max(all_sizes)}; {small} under 30 tokens"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
