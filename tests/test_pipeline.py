"""answer() must return everything the app shows and the evaluation scores."""

from dataclasses import replace
from pathlib import Path

import pytest

from src import pipeline
from src.config import load_config
from src.extract import RAW_DIR
from src.generate import NOT_FOUND_ENGLISH, CachedLLM, LLMReply, LLMRequest
from src.pipeline import Pipeline, format_answer
from src.retrieve import RetrievedChunk

CONFIG = load_config(RAW_DIR.parent.parent / "configs" / "bge_m3_256.yaml")
TITLES = {"doc_a": "تعليمات الرسوم"}
ARTICLES = [f"المادة ({i}): يقدم الطلب قبل أسبوعين من بدء الفصل رقم {i}." for i in range(1, 9)]
TEXT = "\n".join(ARTICLES)
CHUNKS = [
    RetrievedChunk("doc_a", TEXT.index(article), TEXT.index(article) + len(article), article, [f"المادة {i}"], 1 - i / 10)
    for i, article in enumerate(ARTICLES, start=1)
]
FOUND = {"found": True, "answer": "Two weeks.", "citations": [{"passage": 2, "quote": "يقدم الطلب قبل أسبوعين من بدء الفصل"}] * 2}
NOT_FOUND = {"found": False, "answer": "", "citations": []}


class FakeRetriever:
    """Return the first chunks, whatever the question is."""

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        return CHUNKS[:top_k]


class FakeLLM:
    def __init__(self, form: dict) -> None:
        self.form = form
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMReply:
        self.requests.append(request)
        return LLMReply(self.form, "test-model", 1.5)


def make_pipeline(llm: object, top_k: int = 5) -> Pipeline:
    config = replace(CONFIG, generation=replace(CONFIG.generation, top_k=top_k))
    return Pipeline(FakeRetriever(), llm, TITLES, {"doc_a": TEXT}, config)


def test_an_answer_has_its_citations_chunks_and_latency() -> None:
    result = make_pipeline(FakeLLM(FOUND)).answer("When?")
    assert (result.text, result.found, result.model_version) == ("Two weeks.", True, "test-model")
    assert result.chunks == CHUNKS[:5]
    assert [citation.chunk for citation in result.citations] == [CHUNKS[1]]
    assert all(citation.chunk in result.chunks for citation in result.citations)
    assert result.latency_seconds == result.retrieval_seconds + 1.5


def test_the_config_decides_what_the_llm_is_given() -> None:
    llm = FakeLLM(FOUND)
    make_pipeline(llm, top_k=2).answer("When?")
    assert "Passage 2" in llm.requests[0].prompt and "Passage 3" not in llm.requests[0].prompt
    assert llm.requests[0].model == CONFIG.generation.model


def test_an_unrelated_question_gets_the_fixed_reply_but_keeps_its_chunks() -> None:
    result = make_pipeline(FakeLLM(NOT_FOUND)).answer("Best restaurant?")
    assert (result.text, result.found, result.citations) == (NOT_FOUND_ENGLISH, False, [])
    assert len(result.chunks) == 5


def test_a_repeated_question_comes_from_the_cache_with_the_same_answer(tmp_path: Path) -> None:
    llm = FakeLLM(FOUND)
    setup = make_pipeline(CachedLLM(llm, tmp_path))
    first, second = setup.answer("When?"), setup.answer("When?")
    assert (first.from_cache, second.from_cache, len(llm.requests)) == (False, True, 1)
    assert (second.text, second.citations) == (first.text, first.citations)
    assert second.generation_seconds == first.generation_seconds


def test_an_empty_question_is_refused_before_any_call() -> None:
    llm = FakeLLM(FOUND)
    with pytest.raises(ValueError, match="empty"):
        make_pipeline(llm).answer("  ")
    assert llm.requests == []


def test_answer_uses_the_setup_of_its_config(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = []

    def fake_load(config: object) -> Pipeline:
        loaded.append(config)
        return make_pipeline(FakeLLM(FOUND))

    monkeypatch.setattr(pipeline, "load_pipeline", fake_load)
    assert pipeline.answer("When?", CONFIG).text == "Two weeks."
    assert loaded == [CONFIG]


def test_the_screen_shows_the_sources_or_says_there_are_none() -> None:
    shown = format_answer("When?", make_pipeline(FakeLLM(FOUND)).answer("When?"))
    assert "Two weeks." in shown and shown.count("  - تعليمات الرسوم، المادة 2") == 1
    assert "(none)" in format_answer("Who?", make_pipeline(FakeLLM(NOT_FOUND)).answer("Who?"))
