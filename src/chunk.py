"""Split the clean documents into chunks of whole sentences, with exact positions.

Usage: python -m src.chunk
"""

import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Protocol

from tokenizers import Tokenizer

from src.clean import CLEAN_DIR
from src.headings import find_headings, labels_between
from src.sentences import Span, cut, split_sentences

CHUNK_SIZES = (128, 256, 480)
TOKENIZER_NAME = "BAAI/bge-m3"
# A fixed version, so the chunks cannot change when the model page is updated.
TOKENIZER_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

# Where a sentence longer than the limit may be cut, from best to worst.
FINER_CUTS = [
    re.compile(r"،(?=\s)"),
    re.compile(r"\n"),
    re.compile(r"\s"),
    re.compile(r"(?s:.)"),
]


class TokenCounter(Protocol):
    """Anything that can say how many tokens a text has. Tests count words instead."""

    def count(self, text: str) -> int:
        """Return the number of tokens."""
        ...


class BgeM3TokenCounter:
    """Count with the BGE-M3 tokenizer, which every setup uses so sizes are comparable."""

    def __init__(self) -> None:
        """Load the tokenizer. The first time, it is downloaded from Hugging Face."""
        self._tokenizer = Tokenizer.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION)
        # The file may set a maximum length, which would hide how long a text really is.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()

    def count(self, text: str) -> int:
        """Count the text only, without the 2 special tokens a model adds around it."""
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


@dataclass(frozen=True)
class Chunk:
    """A piece of one document. start and end are character positions in its clean text."""

    doc_id: str
    start: int
    end: int
    text: str
    articles: list[str]  # every article or section heading it covers; can be empty


def split_long(text: str, span: Span, limit: int, counter: TokenCounter, level: int = 0) -> list[Span]:
    """Return the span as it is if it fits, otherwise cut it at the best places that work."""
    start, end = span
    if counter.count(text[start:end]) <= limit:
        return [span]
    if level == len(FINER_CUTS):
        raise ValueError(f"One character has more than {limit} tokens")
    cuts = [match.end() for match in FINER_CUTS[level].finditer(text, start, end)]
    parts = cut(text, start, end, cuts)
    return [piece for part in parts for piece in split_long(text, part, limit, counter, level + 1)]


def pack(text: str, pieces: list[Span], limit: int, counter: TokenCounter) -> list[Span]:
    """Join neighbouring pieces for as long as the result stays within the limit."""
    packed: list[Span] = []
    for start, end in pieces:
        if packed and counter.count(text[packed[-1][0] : end]) <= limit:
            packed[-1] = (packed[-1][0], end)
        else:
            packed.append((start, end))
    return packed


def chunk_document(doc_id: str, text: str, limit: int, counter: TokenCounter) -> list[Chunk]:
    """Split one document into chunks of at most `limit` tokens, with no overlap."""
    headings = find_headings(text)
    sentences = split_sentences(text, headings)
    pieces = [piece for sentence in sentences for piece in split_long(text, sentence, limit, counter)]
    return [
        Chunk(doc_id, start, end, text[start:end], labels_between(headings, start, end))
        for start, end in pack(text, pieces, limit, counter)
    ]


@cache
def load_clean_texts(clean_dir: Path = CLEAN_DIR) -> dict[str, str]:
    """Return doc_id -> text. Bytes are decoded directly, so no position can shift."""
    return {path.stem: path.read_bytes().decode("utf-8") for path in sorted(clean_dir.glob("*.txt"))}


def main() -> int:
    """Chunk every document at every size and print a report. Nothing is saved."""
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic crashes on the default Windows code page
    counter = BgeM3TokenCounter()
    for limit in CHUNK_SIZES:
        print(f"\nLimit {limit} tokens")
        total = 0
        for doc_id, text in load_clean_texts().items():
            chunks = chunk_document(doc_id, text, limit, counter)
            sizes = [counter.count(chunk.text) for chunk in chunks]
            long = sum(counter.count(text[a:b]) > limit for a, b in split_sentences(text, find_headings(text)))
            unlabelled = sum(not chunk.articles for chunk in chunks)
            total += len(chunks)
            print(
                f"  {doc_id}: {len(chunks)} chunks, mean {sum(sizes) / len(sizes):.0f}, max {max(sizes)}; "
                f"{long} long sentences; {unlabelled} chunks without a heading"
            )
        print(f"  Total: {total} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
