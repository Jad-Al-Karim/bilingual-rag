"""The app must show what answer() returns, with Arabic right to left, and never crash.

A fake LLM and a fake search are used, so the tests are free. The real app was tried in a browser.
"""

import re
import threading
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline
from src.config import load_config
from src.display import cited_block, group_by_passage, highlight, is_uncertain, passage_block, text_block
from src.generate import NOT_FOUND_ENGLISH, Citation, LLMError, RateLimitError
from src.pipeline import Pipeline
from src.retrieve import RetrievedChunk
from tests.test_pipeline import CHUNKS, FOUND, NOT_FOUND, TEXT, FakeLLM, FakeRetriever

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app.py"
CONFIG = load_config(ROOT / "configs" / "best.yaml")
ARABIC_FOUND = {**FOUND, "answer": "أسبوعان قبل بدء الفصل."}


class BrokenLLM:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def complete(self, request: object) -> None:
        raise self.error


@pytest.fixture
def open_app(monkeypatch: pytest.MonkeyPatch):
    """Open the app with a fake LLM behind the real answer(), and ask a question."""

    def ask(llm: object, question: str) -> tuple[AppTest, list]:
        loaded = []

        def fake_load(config: object) -> Pipeline:
            loaded.append(config)
            if isinstance(llm, ValueError):
                raise llm
            return Pipeline(FakeRetriever(), llm, {"doc_a": "تعليمات الرسوم"}, {"doc_a": TEXT}, config)

        monkeypatch.setattr(pipeline, "load_pipeline", fake_load)
        monkeypatch.setattr("src.generate.load_titles", lambda: {"doc_a": "تعليمات الرسوم"})
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        app.text_area[0].set_value(question)
        return app.button[0].click().run(), loaded

    return ask


def html(app: AppTest) -> list[str]:
    """Return the HTML blocks of the page, without the style and the two notes."""
    blocks = [element.proto.body for element in app.get("html")]
    return [block for block in blocks if "<style>" not in block and "rag-note" not in block]


def test_the_page_opens_without_loading_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "load_pipeline", lambda config: pytest.fail("loaded too early"))
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and html(app) == []


def test_an_arabic_answer_has_its_article_and_passage_from_right_to_left(open_app) -> None:
    app, loaded = open_app(FakeLLM(ARABIC_FOUND), "متى يقدم الطلب؟")
    answer, source, *retrieved = html(app)
    assert not app.exception and not app.error
    assert 'dir="rtl"' in answer and "أسبوعان قبل بدء الفصل." in answer
    assert 'dir="rtl"' in source and "تعليمات الرسوم، المادة 2" in source
    assert "<mark>يقدم الطلب قبل أسبوعين من بدء الفصل</mark>" in source
    assert len(retrieved) == 5 and all('dir="rtl"' in block for block in retrieved)
    assert [heading.value for heading in app.subheader] == ["الإجابة", "المصادر"]
    assert set(loaded) == {CONFIG}  # the recommended setup, through the same answer() as the evaluation


def test_an_english_answer_is_left_to_right_but_its_source_is_not(open_app) -> None:
    app, _ = open_app(FakeLLM(FOUND), "When?")
    answer, source, *_ = html(app)
    assert 'dir="ltr"' in answer and 'dir="rtl"' in source
    assert [heading.value for heading in app.subheader] == ["Answer", "Sources"]


def test_a_question_without_an_answer_has_no_sources(open_app) -> None:
    app, _ = open_app(FakeLLM(NOT_FOUND), "Best restaurant?")
    assert NOT_FOUND_ENGLISH in html(app)[0]
    assert [heading.value for heading in app.subheader] == ["Answer"]


@pytest.mark.parametrize("question", ["", "  \n "])
def test_an_empty_question_gets_a_message_and_no_call(open_app, question: str) -> None:
    llm = FakeLLM(FOUND)
    app, loaded = open_app(llm, question)
    assert "Please type a question first" in app.warning[0].value
    assert (loaded, llm.requests, html(app)) == ([], [], []) and not app.exception


@pytest.mark.parametrize(
    ("llm", "message"),
    [
        (BrokenLLM(RateLimitError("secret detail")), "limit has been reached"),
        (BrokenLLM(LLMError("secret detail")), "not responding"),
        (BrokenLLM(KeyError("secret detail")), "went wrong"),
        (ValueError("secret detail"), "not ready"),  # for example a missing key or index
    ],
)
def test_an_error_gives_a_clear_message_without_details(open_app, llm: object, message: str) -> None:
    app, _ = open_app(llm, "When?")
    assert message in app.error[0].value and "secret detail" not in app.error[0].value
    assert not app.exception and html(app) == []


def test_an_error_after_an_arabic_question_is_in_arabic(open_app) -> None:
    app, _ = open_app(BrokenLLM(LLMError("x")), "متى يقدم الطلب؟")
    assert re.search("[ء-ي]", app.error[0].value) and not re.search("[a-z]", app.error[0].value)


def test_two_questions_at_once_are_answered_one_after_the_other(open_app, monkeypatch: pytest.MonkeyPatch) -> None:
    running, most = [], []

    class SlowLLM(FakeLLM):
        def complete(self, request: object) -> object:
            running.append(1)
            most.append(len(running))
            time.sleep(0.3)
            running.pop()
            return super().complete(request)

    first, _ = open_app(SlowLLM(FOUND), "When?")
    second = AppTest.from_file(str(APP), default_timeout=30).run()
    first.text_area[0].set_value("When?")
    second.text_area[0].set_value("Who?")
    threads = [threading.Thread(target=lambda app=app: app.button[0].click().run()) for app in (first, second)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert len(most) == 3 and max(most) == 1


def test_html_in_any_text_is_shown_as_text() -> None:
    bad = "<script>alert(1)</script>"
    for block in (text_block(bad, ""), passage_block(bad, bad), highlight(bad, [bad])):
        assert "<script>" not in block and "&lt;script&gt;" in block


def test_a_quote_is_marked_across_a_line_break_and_a_wrong_one_is_not() -> None:
    assert highlight("قبل أسبوعين\nمن البدء", ["أسبوعين من"]) == "قبل <mark>أسبوعين\nمن</mark> البدء"
    assert highlight("قبل أسبوعين", ["شهرين"]) == "قبل أسبوعين"


def citation(chunk: RetrievedChunk, articles: tuple[str, ...], quote: str, check: str) -> Citation:
    return Citation(chunk, "تعليمات", articles, quote, check)


def test_quotes_of_one_passage_are_shown_together_with_articles_in_order() -> None:
    chunk = RetrievedChunk("doc_a", 0, 20, "نص أول ثم نص ثان", ["المادة 4", "المواظبة", "المادة 5"], 0.9)
    exact = citation(chunk, ("المادة 5",), "نص ثان", "found")
    unsure = citation(chunk, ("المادة 4", "المادة 5"), "خطأ", "missing")
    other = citation(CHUNKS[0], ("المادة 1",), "الطلب", "found")
    groups = group_by_passage([exact, other, unsure])
    assert groups == [[exact, unsure], [other]]
    assert "تعليمات، المادة 4، المادة 5<" in cited_block(groups[0])
    assert [is_uncertain(group) for group in groups] == [True, False]
    # With one article in the passage, the article is certain also when the quote is not.
    assert not is_uncertain([citation(CHUNKS[0], ("المادة 1",), "خطأ", "missing")])


def test_only_this_computer_can_open_the_app() -> None:
    settings = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'address = "localhost"' in settings and "gatherUsageStats = false" in settings
