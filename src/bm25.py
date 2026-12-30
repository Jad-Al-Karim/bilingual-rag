"""Find the chunks that share the most telling words with a question (BM25).

Dense search compares meaning, so it can miss an exact word. BM25 only sees words: a word
counts more if few chunks have it, and less each time it is repeated in one chunk.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path

from src.chunk import Chunk
from src.headings import DIACRITIC
from src.retrieve import RetrievedChunk

ALEF_FORMS = re.compile("[أإآ]")
STRETCHING = "ـ"  # makes a word longer on the page, and changes nothing else
STOPWORDS_DIR = Path(__file__).resolve().parent.parent / "data" / "stopwords"
WORD_WITH_APOSTROPHE = re.compile(r"\w+(?:'\w+)*")


def plain_text(text: str) -> str:
    """Return the text with one spelling: no diacritics or stretching, one alef, small letters."""
    plain = re.sub(DIACRITIC, "", text).replace(STRETCHING, "")
    return ALEF_FORMS.sub("ا", plain).lower()


def search_words(text: str) -> list[str]:
    """Return the words BM25 compares, so "الإنذار" and "الانذار" are the same word.

    Only BM25 uses this. The stored text, the dense vectors and the citations keep the
    original spelling. Diacritics go first, because they would split a word in two.
    """
    return re.findall(r"\w+", plain_text(text))


@cache
def load_stopwords() -> frozenset[str]:
    """Read the English and Arabic lists, with the same spelling as the words they are compared with."""
    lines = [line for name in ("en.txt", "ar.txt") for line in (STOPWORDS_DIR / name).read_text(encoding="utf-8").splitlines()]
    return frozenset(plain_text(line.strip()) for line in lines if line.strip() and not line.startswith("#"))


def content_words(text: str) -> list[str]:
    """Return the words without stopwords, and keep a word such as "bachelor's" whole.

    A chunk that shares only "of" with the question is not a match. Splitting "bachelor's"
    would make a word "s", which is rare in our documents and so would count a lot.
    """
    words = WORD_WITH_APOSTROPHE.findall(plain_text(text).replace("’", "'"))
    return [word for word in words if word not in load_stopwords()]


# The names a config can use in bm25_words. "simple" is what S12 built first.
WORD_RULES: dict[str, Callable[[str], list[str]]] = {"simple": search_words, "standard": content_words}


class Bm25Retriever:
    """Score every chunk by the words it shares with the question."""

    def __init__(self, chunks: Sequence[Chunk], k1: float, b: float, words: str = "simple") -> None:
        """Count the words of all chunks once.

        k1 sets how much a repeated word still adds. b sets how much long chunks are held back.
        words names the rule that splits a text into words.
        """
        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        if words not in WORD_RULES:
            raise ValueError(f"bm25_words must be one of {list(WORD_RULES)}, not {words}")
        self._split = WORD_RULES[words]
        self._chunks = list(chunks)
        self._k1 = k1
        self._counts = [Counter(self._split(chunk.text)) for chunk in chunks]
        lengths = [counts.total() for counts in self._counts]
        average = sum(lengths) / len(lengths) or 1  # 1 if no chunk has a word, to avoid dividing by 0
        self._length_factors = [k1 * (1 - b + b * length / average) for length in lengths]
        self._chunks_with = Counter(word for counts in self._counts for word in counts)

    def _rarity(self, word: str) -> float:
        """Return the weight of a word (its IDF). The 1 keeps it above 0 for very common words."""
        having = self._chunks_with[word]
        return math.log(1 + (len(self._chunks) - having + 0.5) / (having + 0.5))

    def _score(self, weights: dict[str, float], place: int) -> float:
        """Return the BM25 score of one chunk."""
        counts, length_factor = self._counts[place], self._length_factors[place]
        return sum(
            weight * counts[word] * (self._k1 + 1) / (counts[word] + length_factor)
            for word, weight in weights.items()
            if word in counts
        )

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return at most top_k chunks that share a word with the question, the best one first.

        Chunks without a shared word are left out. Their order would mean nothing, but
        RRF would still give them points for it.
        """
        if not question.strip():
            raise ValueError("The question is empty")
        if top_k < 1:
            raise ValueError("top_k must be 1 or more")
        weights = {word: self._rarity(word) for word in self._split(question)}
        scores = [self._score(weights, place) for place in range(len(self._chunks))]
        found = [place for place, score in enumerate(scores) if score > 0]
        found.sort(key=lambda place: -scores[place])  # equal scores keep the order of the chunks
        return [RetrievedChunk(**asdict(self._chunks[place]), score=scores[place]) for place in found[:top_k]]
