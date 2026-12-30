"""Embed the chunks and store them in Chroma, one collection per model, chunk size and way of splitting.

Usage: python -m src.index --config configs/bge_m3_256.yaml
"""

import argparse
import json
import sys
import time
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from src.article_chunk import chunk_by_article
from src.chunk import BgeM3TokenCounter, Chunk, chunk_document, load_clean_texts
from src.config import Config, describe, load_config
from src.embed import Embedder, SentenceTransformerEmbedder

CHROMA_DIR = Path(__file__).resolve().parent.parent / "chroma"
CHUNKERS = {"sentence": chunk_document, "article": chunk_by_article}


def open_database(path: Path = CHROMA_DIR) -> ClientAPI:
    """Open the database folder, without sending usage data to Chroma."""
    return chromadb.PersistentClient(str(path), settings=chromadb.Settings(anonymized_telemetry=False))


def collection_name(config: Config) -> str:
    """Return a name such as "bge-m3-256" or "bge-m3-256-article", so two experiments never share vectors."""
    name = f"{config.embedding.model.split('/')[-1].lower()}-{config.chunk_size}"
    return name if config.chunking == "sentence" else f"{name}-{config.chunking}"


def chunk_id(chunk: Chunk) -> str:
    """Return an ID that is the same each time, such as "fees_refund_2019_ar:1304-1976"."""
    return f"{chunk.doc_id}:{chunk.start}-{chunk.end}"


def chunk_metadata(chunk: Chunk) -> dict[str, str | int]:
    """Return what citations and scoring need.

    The articles are stored as JSON text, because Chroma does not accept an empty list.
    """
    return {
        "doc_id": chunk.doc_id,
        "start": chunk.start,
        "end": chunk.end,
        "articles": json.dumps(chunk.articles, ensure_ascii=False),
    }


def index_chunks(database: ClientAPI, config: Config, chunks: list[Chunk], embedder: Embedder) -> Collection:
    """Store the chunks in the collection of this config, replacing what it had.

    Replacing leaves no duplicates and no old chunks. The vectors are made first, so an
    error in the model does not delete a working collection.
    """
    vectors = embedder.embed_passages([chunk.text for chunk in chunks])
    name = collection_name(config)
    if name in [collection.name for collection in database.list_collections()]:
        database.delete_collection(name)
    collection = database.create_collection(
        name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"model": config.embedding.model, "revision": config.embedding.revision},
        embedding_function=None,  # we make the vectors; Chroma must not use its own model
    )
    collection.add(
        ids=[chunk_id(chunk) for chunk in chunks],
        embeddings=vectors,
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk_metadata(chunk) for chunk in chunks],
    )
    return collection


def make_chunks(config: Config) -> list[Chunk]:
    """Split every clean document the way this config says."""
    counter = BgeM3TokenCounter()
    split = CHUNKERS[config.chunking]
    return [
        chunk
        for doc_id, text in load_clean_texts().items()
        for chunk in split(doc_id, text, config.chunk_size, counter)
    ]


def main() -> int:
    """Index all documents with one config and report the time."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Embed and index the documents")
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args().config)
    print(describe(config))

    chunks = make_chunks(config)
    started = time.perf_counter()
    embedder = SentenceTransformerEmbedder(config.embedding)
    loaded = time.perf_counter()
    collection = index_chunks(open_database(), config, chunks, embedder)
    finished = time.perf_counter()

    print(f"\nDevice: {embedder.device}")
    print(f"Loading the model: {loaded - started:.1f} s")
    print(f"Embedding and storing: {finished - loaded:.1f} s")
    print(f"Collection {collection.name}: {collection.count()} stored of {len(chunks)} chunks")
    return 0 if collection.count() == len(chunks) else 1


if __name__ == "__main__":
    sys.exit(main())
