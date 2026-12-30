"""The retriever must return the closest chunks first, with what citations and scoring need."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
from chromadb.api import ClientAPI

from src.chunk import Chunk, load_clean_texts
from src.config import load_config
from src.extract import RAW_DIR
from src.index import index_chunks, make_chunks, open_database
from src.retrieve import DenseRetriever, RetrievedChunk, format_result, open_collection

CONFIG = load_config(RAW_DIR.parent.parent / "configs" / "bge_m3_256.yaml")

# Each text gets a direction by hand. The question points along the first axis, so the
# cosine similarity of a chunk is the first number of its vector (all have length 1).
DIRECTIONS = {
    "سؤال": [1.0, 0.0],
    "قريب": [0.8, 0.6],
    "وسط": [0.6, 0.8],
    "بعيد": [0.0, 1.0],
}
CHUNKS = [
    Chunk("doc_a", 0, 4, "بعيد", []),
    Chunk("doc_a", 5, 9, "قريب", ["المادة 1", "المادة 2"]),
    Chunk("doc_b", 0, 3, "وسط", ["المادة 7"]),
]


class HandMadeEmbedder:
    """Look up the vectors above, so the right order is known without a real model."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [DIRECTIONS[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return DIRECTIONS[text]


class LetterEmbedder:
    """Count letters, which gives real chunks different vectors without a real model."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0 + text.count(letter) for letter in "ابتدرسعلمنهوي0123456789"]


@pytest.fixture
def database(tmp_path: Path) -> ClientAPI:
    return open_database(tmp_path / "chroma")


@pytest.fixture
def retriever(database: ClientAPI) -> DenseRetriever:
    embedder = HandMadeEmbedder()
    index_chunks(database, CONFIG, CHUNKS, embedder)
    return DenseRetriever(open_collection(database, CONFIG), embedder)


def test_the_closest_chunk_is_first_and_scores_are_cosine_similarity(retriever: DenseRetriever) -> None:
    results = retriever.retrieve("سؤال", top_k=3)
    assert [chunk.text for chunk in results] == ["قريب", "وسط", "بعيد"]
    for chunk, expected in zip(results, [0.8, 0.6, 0.0]):
        assert math.isclose(chunk.score, expected, abs_tol=1e-5)


def test_a_result_has_its_position_and_articles(retriever: DenseRetriever) -> None:
    best, _, worst = retriever.retrieve("سؤال", top_k=3)
    assert (best.doc_id, best.start, best.end) == ("doc_a", 5, 9)
    assert best.articles == ["المادة 1", "المادة 2"]
    assert worst.articles == []


def test_top_k_limits_the_results(retriever: DenseRetriever) -> None:
    assert [chunk.text for chunk in retriever.retrieve("سؤال", top_k=1)] == ["قريب"]
    assert len(retriever.retrieve("سؤال", top_k=50)) == len(CHUNKS)


@pytest.mark.parametrize(("question", "top_k"), [("", 5), ("  \n", 5), ("سؤال", 0)])
def test_an_empty_question_or_a_wrong_top_k_is_an_error(retriever: DenseRetriever, question: str, top_k: int) -> None:
    with pytest.raises(ValueError):
        retriever.retrieve(question, top_k)


def test_a_missing_collection_is_explained(database: ClientAPI) -> None:
    with pytest.raises(ValueError, match="src.index"):
        open_collection(database, CONFIG)


def test_vectors_from_another_model_version_are_refused(database: ClientAPI) -> None:
    index_chunks(database, CONFIG, CHUNKS, HandMadeEmbedder())
    other = replace(CONFIG, embedding=replace(CONFIG.embedding, revision="another"))
    with pytest.raises(ValueError, match="Index it again"):
        open_collection(database, other)


def test_real_chunks_come_back_with_exact_positions(database: ClientAPI) -> None:
    texts = load_clean_texts()
    index_chunks(database, CONFIG, make_chunks(CONFIG), LetterEmbedder())
    retriever = DenseRetriever(open_collection(database, CONFIG), LetterEmbedder())
    results = retriever.retrieve("ما هي عقوبة الغش في الامتحان؟", top_k=20)
    assert len(results) == 20
    assert [chunk.score for chunk in results] == sorted((chunk.score for chunk in results), reverse=True)
    for chunk in results:
        assert texts[chunk.doc_id][chunk.start : chunk.end] == chunk.text


def test_the_screen_shows_the_source_and_says_when_there_is_no_article() -> None:
    shown = format_result(1, RetrievedChunk("doc_a", 5, 9, "قريب", ["المادة 1"], 0.8))
    assert "0.800  doc_a [5:9]  المادة 1" in shown
    assert "(no article)" in format_result(2, RetrievedChunk("doc_a", 0, 4, "بعيد", [], 0.1))
