"""Find the chunks whose meaning is closest to a question (dense search).

Usage: python -m src.retrieve --config configs/bge_m3_256.yaml "ما هي عقوبة الغش في الامتحان؟"
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Metadata

from src.chunk import Chunk
from src.config import Config, load_config
from src.embed import Embedder, SentenceTransformerEmbedder
from src.index import collection_name, open_database


@dataclass(frozen=True)
class RetrievedChunk(Chunk):
    """A chunk with its score. A higher score is a better match.

    Scores order the chunks of one question. They are not the chance that a chunk is right.
    """

    score: float


class Retriever(Protocol):
    """Anything that finds chunks for a question, so hybrid search can replace dense search."""

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return at most top_k chunks, the best one first."""
        ...


def open_collection(database: ClientAPI, config: Config) -> Collection:
    """Open the collection of this config, and check which model made its vectors.

    The collection name has no model version, and vectors from two versions cannot be compared.
    """
    name = collection_name(config)
    if name not in [collection.name for collection in database.list_collections()]:
        raise ValueError(f"There is no collection {name}. Run python -m src.index with this config first.")
    collection = database.get_collection(name, embedding_function=None)
    made_with = collection.metadata or {}
    expected = {"model": config.embedding.model, "revision": config.embedding.revision}
    if any(made_with.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Collection {name} was made with {made_with}, not {expected}. Index it again.")
    return collection


def stored_chunks(collection: Collection) -> list[Chunk]:
    """Return every chunk in the collection, in document order, so BM25 searches the same chunks."""
    stored = collection.get(include=["documents", "metadatas"])
    chunks = [make_chunk(text, metadata) for text, metadata in zip(stored["documents"], stored["metadatas"])]
    return sorted(chunks, key=lambda chunk: (chunk.doc_id, chunk.start))


def make_chunk(text: str, metadata: Metadata) -> Chunk:
    """Turn what Chroma stored for one chunk back into a chunk."""
    return Chunk(metadata["doc_id"], metadata["start"], metadata["end"], text, json.loads(metadata["articles"]))


class DenseRetriever:
    """Compare the vector of the question with the vectors of the chunks."""

    def __init__(self, collection: Collection, embedder: Embedder) -> None:
        """Use an open collection, and the same model that made its vectors."""
        self._collection = collection
        self._embedder = embedder

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Return the top_k closest chunks, scored with cosine similarity."""
        if not question.strip():
            raise ValueError("The question is empty")
        if top_k < 1:
            raise ValueError("top_k must be 1 or more")
        found = self._collection.query(
            query_embeddings=[self._embedder.embed_query(question)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        # Chroma answers a list of questions, so [0] is the answer to our only one.
        return [
            RetrievedChunk(
                **asdict(make_chunk(text, metadata)),
                score=1 - distance,  # Chroma returns cosine distance, where smaller is better
            )
            for text, metadata, distance in zip(found["documents"][0], found["metadatas"][0], found["distances"][0])
        ]


def format_result(rank: int, chunk: RetrievedChunk) -> str:
    """Return one result for the screen: where it is from, then its text."""
    articles = "، ".join(chunk.articles) or "(no article)"
    return f"{rank}. {chunk.score:.3f}  {chunk.doc_id} [{chunk.start}:{chunk.end}]  {articles}\n{chunk.text}\n"


def main() -> int:
    """Print the best chunks for each question."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Find the chunks closest to each question")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("questions", nargs="+")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    if config.hybrid is not None or config.rerank is not None:
        parser.error("This command only does dense search. Use python -m src.rerank with this config.")
    collection = open_collection(open_database(), config)
    retriever = DenseRetriever(collection, SentenceTransformerEmbedder(config.embedding))
    for question in arguments.questions:
        print(f"\n=== {question}\n")
        for rank, chunk in enumerate(retriever.retrieve(question, arguments.top_k), start=1):
            print(format_result(rank, chunk))
    return 0


if __name__ == "__main__":
    sys.exit(main())
