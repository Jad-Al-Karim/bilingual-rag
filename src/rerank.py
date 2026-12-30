"""Reorder the best chunks of a search with a model that reads question and chunk together.

Dense search embeds the question and each chunk apart, which is fast. A reranker reads them
as one text, which is slower and may be more exact, so it only gets the best candidates.

Usage: python -m src.rerank --config configs/bge_m3_256_rerank.yaml "ما هي عقوبة الغش في الامتحان؟"
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from chromadb.api.models.Collection import Collection

from src.config import Config, RerankConfig, load_config
from src.embed import Embedder, SentenceTransformerEmbedder
from src.hybrid import build_retriever
from src.index import open_database
from src.retrieve import RetrievedChunk, Retriever, format_result, open_collection


class Reranker(Protocol):
    """Anything that scores texts for a question, so models can be swapped and tests need no real model."""

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """Return one score for each text, in the same order. Higher is a better match."""
        ...


class CrossEncoderReranker:
    """Run a reranker from Hugging Face on this machine, on the GPU if there is one."""

    def __init__(self, config: RerankConfig) -> None:
        """Load the model. The first time, it is downloaded (about 2.3 GB)."""
        # Imported here because it takes seconds, and most tests do not need it.
        import torch
        from sentence_transformers import CrossEncoder

        self._batch_size = config.batch_size
        self._model = CrossEncoder(
            config.model,
            revision=config.revision,
            max_length=config.max_length,
            model_kwargs={"dtype": torch.float16 if config.half_precision else torch.float32},
            # The raw scores. Squeezing them into 0 to 1 would make good matches equal in 16 bits.
            activation_fn=torch.nn.Identity(),
        )
        self.device = str(self._model.device)

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        """Read each text together with the question."""
        pairs = [(question, text) for text in texts]
        return self._model.predict(pairs, batch_size=self._batch_size, show_progress_bar=False).tolist()


def rerank(question: str, chunks: Sequence[RetrievedChunk], reranker: Reranker) -> list[RetrievedChunk]:
    """Return the same chunks with their new scores, best first. Equal scores keep the old order."""
    if not chunks:
        return []
    scores = reranker.score(question, [chunk.text for chunk in chunks])
    scored = [replace(chunk, score=score) for chunk, score in zip(chunks, scores, strict=True)]
    return sorted(scored, key=lambda chunk: -chunk.score)


class RerankingRetriever:
    """Search first, then rerank the best candidates."""

    def __init__(self, first: Retriever, reranker: Reranker, candidates: int) -> None:
        """Take any first search and any reranker. candidates is how many chunks are reranked."""
        self._first = first
        self._reranker = reranker
        self._candidates = candidates

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return the top_k chunks after reranking.

        Chunks after the candidates follow in their first order and keep their first score, so
        scores of the two parts cannot be compared. The number of candidates never depends on
        top_k, so the app gets the same first chunks that the evaluation scores.
        """
        if top_k < 1:
            raise ValueError("top_k must be 1 or more")
        found = self._first.retrieve(question, max(top_k, self._candidates))
        best = rerank(question, found[: self._candidates], self._reranker)
        return (best + found[self._candidates :])[:top_k]


def build_search(config: Config, collection: Collection, embedder: Embedder) -> Retriever:
    """Return the whole search of this config: the first search, and the reranker if it has one."""
    first = build_retriever(config, collection, embedder)
    if config.rerank is None:
        return first
    return RerankingRetriever(first, CrossEncoderReranker(config.rerank), config.rerank.candidates)


def main() -> int:
    """Print the best chunks for each question, with the whole search of the config."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Find chunks with the whole search of a config")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("questions", nargs="+")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    collection = open_collection(open_database(), config)
    retriever = build_search(config, collection, SentenceTransformerEmbedder(config.embedding))
    for question in arguments.questions:
        print(f"\n=== {question}\n")
        for rank, chunk in enumerate(retriever.retrieve(question, arguments.top_k), start=1):
            print(format_result(rank, chunk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
