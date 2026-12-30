"""Combine dense search and BM25 with Reciprocal Rank Fusion (RRF).

Usage: python -m src.hybrid --config configs/bge_m3_256_hybrid.yaml "ما هي عقوبة الغش في الامتحان؟"
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from chromadb.api.models.Collection import Collection

from src.bm25 import Bm25Retriever
from src.config import Config, load_config
from src.embed import Embedder, SentenceTransformerEmbedder
from src.index import chunk_id, open_database
from src.retrieve import DenseRetriever, RetrievedChunk, Retriever, format_result, open_collection, stored_chunks


def fuse(rankings: Sequence[Sequence[RetrievedChunk]], rrf_k: int) -> list[RetrievedChunk]:
    """Give each chunk 1 / (rrf_k + rank) points per ranking, and sort by the sum.

    Only ranks are used, because cosine similarity and BM25 scores are on different scales.
    A chunk that is missing from a ranking gets no points from it. With equal points, the
    chunk that came first in the first ranking stays first.
    """
    points: dict[str, float] = {}
    chunks: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            name = chunk_id(chunk)
            points[name] = points.get(name, 0.0) + 1 / (rrf_k + rank)
            chunks.setdefault(name, chunk)
    best_first = sorted(points, key=lambda name: -points[name])
    return [replace(chunks[name], score=points[name]) for name in best_first]


class HybridRetriever:
    """Ask several retrievers and combine their rankings."""

    def __init__(self, retrievers: Sequence[Retriever], chunk_count: int, rrf_k: int) -> None:
        """Take the retrievers from outside. chunk_count is the number of indexed chunks."""
        self._retrievers = retrievers
        self._chunk_count = chunk_count
        self._rrf_k = rrf_k

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return the top_k chunks with the most RRF points.

        Every retriever ranks all chunks, whatever top_k is. Otherwise the 5 chunks the app
        uses could differ from the first 5 of the full ranking that the evaluation scores.
        """
        if top_k < 1:
            raise ValueError("top_k must be 1 or more")
        rankings = [retriever.retrieve(question, self._chunk_count) for retriever in self._retrievers]
        return fuse(rankings, self._rrf_k)[:top_k]


def build_retriever(config: Config, collection: Collection, embedder: Embedder) -> Retriever:
    """Return the search this config asks for: dense only, or dense with BM25."""
    dense = DenseRetriever(collection, embedder)
    if config.hybrid is None:
        return dense
    chunks = stored_chunks(collection)
    bm25 = Bm25Retriever(chunks, config.hybrid.bm25_k1, config.hybrid.bm25_b, config.hybrid.bm25_words)
    return HybridRetriever([dense, bm25], len(chunks), config.hybrid.rrf_k)


def main() -> int:
    """Print the best chunks for each question, with the search of the config."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Find chunks with the search of a config")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("questions", nargs="+")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    collection = open_collection(open_database(), config)
    retriever = build_retriever(config, collection, SentenceTransformerEmbedder(config.embedding))
    for question in arguments.questions:
        print(f"\n=== {question}\n")
        for rank, chunk in enumerate(retriever.retrieve(question, arguments.top_k), start=1):
            print(format_result(rank, chunk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
