"""The index must hold every chunk exactly once, with what citations need."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from chromadb.api import ClientAPI

from src.chunk import Chunk, load_clean_texts
from src.config import Config, EmbeddingConfig, load_config
from src.embed import SentenceTransformerEmbedder
from src.extract import RAW_DIR
from src.index import chunk_id, collection_name, index_chunks, make_chunks, open_database

CONFIG = load_config(RAW_DIR.parent.parent / "configs" / "bge_m3_256.yaml")
CHUNKS = [
    Chunk("doc_a", 0, 5, "رسوم", ["المادة 1", "المادة 2"]),
    Chunk("doc_a", 6, 9, "غش", []),
]


class LengthEmbedder:
    """Make a small vector from the text length, so these tests need no real model."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, float(len(text))]


class BrokenEmbedder(LengthEmbedder):
    """Fail in the way a model does when the GPU memory is full."""

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("out of memory")


@pytest.fixture
def database(tmp_path: Path) -> ClientAPI:
    return open_database(tmp_path / "chroma")


@pytest.fixture(scope="module")
def bge_m3() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(CONFIG.embedding)


def with_model(model: str, size: int) -> Config:
    return replace(CONFIG, chunk_size=size, embedding=replace(CONFIG.embedding, model=model))


def test_there_is_one_collection_per_model_and_size(database: ClientAPI) -> None:
    models = ["BAAI/bge-m3", "intfloat/multilingual-e5-large", "Qwen/Qwen3-Embedding-0.6B"]
    for model in models:
        for size in (128, 256, 480):
            index_chunks(database, with_model(model, size), CHUNKS, LengthEmbedder())
    names = {collection.name for collection in database.list_collections()}
    assert len(names) == 9
    assert {"bge-m3-256", "multilingual-e5-large-128", "qwen3-embedding-0.6b-480"} <= names


def test_a_chunk_is_stored_with_everything_a_citation_needs(database: ClientAPI) -> None:
    stored = index_chunks(database, CONFIG, CHUNKS, LengthEmbedder()).get(ids=["doc_a:0-5", "doc_a:6-9"])
    by_id = dict(zip(stored["ids"], zip(stored["documents"], stored["metadatas"])))
    text, metadata = by_id["doc_a:0-5"]
    assert text == "رسوم"
    assert (metadata["doc_id"], metadata["start"], metadata["end"]) == ("doc_a", 0, 5)
    assert json.loads(metadata["articles"]) == ["المادة 1", "المادة 2"]
    assert json.loads(by_id["doc_a:6-9"][1]["articles"]) == []


def test_every_real_chunk_is_stored_once_and_indexing_again_adds_nothing(database: ClientAPI) -> None:
    chunks = make_chunks(CONFIG)
    assert {chunk.doc_id for chunk in chunks} == set(load_clean_texts())
    for _ in range(2):
        collection = index_chunks(database, CONFIG, chunks, LengthEmbedder())
        assert collection.count() == len(chunks)
    assert set(collection.get()["ids"]) == {chunk_id(chunk) for chunk in chunks}


def test_old_chunks_are_removed(database: ClientAPI) -> None:
    index_chunks(database, CONFIG, CHUNKS, LengthEmbedder())
    assert index_chunks(database, CONFIG, CHUNKS[:1], LengthEmbedder()).get()["ids"] == ["doc_a:0-5"]


def test_an_error_in_the_model_keeps_the_old_collection(database: ClientAPI) -> None:
    index_chunks(database, CONFIG, CHUNKS, LengthEmbedder())
    with pytest.raises(RuntimeError):
        index_chunks(database, CONFIG, CHUNKS, BrokenEmbedder())
    assert database.get_collection(collection_name(CONFIG), embedding_function=None).count() == 2


def test_the_index_is_still_there_after_opening_it_again(tmp_path: Path) -> None:
    index_chunks(open_database(tmp_path), CONFIG, CHUNKS, LengthEmbedder())
    assert open_database(tmp_path).get_collection("bge-m3-256", embedding_function=None).count() == 2


def test_each_prefix_is_added_only_to_its_own_kind_of_text() -> None:
    """Check the text that reaches the model, using a model that only records it."""

    class Recorder:
        def encode(self, texts: list[str], **_: object) -> "Recorder":
            self.texts = texts
            return self

        def tolist(self) -> list[list[float]]:
            return [[0.0] for _ in self.texts]

    embedder = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    embedder._config = EmbeddingConfig("m", "r", "query: ", "passage: ", 1)
    embedder._model = Recorder()
    embedder.embed_query("سؤال")
    assert embedder._model.texts == ["query: سؤال"]
    embedder.embed_passages(["نص", "نص آخر"])
    assert embedder._model.texts == ["passage: نص", "passage: نص آخر"]


def test_the_real_model_matches_questions_in_both_languages(bge_m3: SentenceTransformerEmbedder) -> None:
    fees, cheating = bge_m3.embed_passages(["ترد الرسوم الدراسية للطالب المنسحب.", "عقوبة الغش في الامتحان هي الفصل."])
    assert len(fees) == 1024
    assert math.isclose(math.hypot(*fees), 1, abs_tol=1e-3)

    def closeness(question: str, passage: list[float]) -> float:
        return sum(a * b for a, b in zip(bge_m3.embed_query(question), passage))

    for question in ["ما عقوبة الغش؟", "What is the penalty for cheating in an exam?"]:
        assert closeness(question, cheating) > closeness(question, fees)
