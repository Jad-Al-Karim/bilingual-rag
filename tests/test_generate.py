"""Answers must be checkable: every citation is a passage that was sent, or there is no answer."""

import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from src.chunk import load_clean_texts
from src.citations import FOUND, MISSING
from src.config import GenerationConfig
from src.generate import (
    INSTRUCTIONS,
    NOT_FOUND_ARABIC,
    NOT_FOUND_ENGLISH,
    WAITS_SECONDS,
    CachedLLM,
    GeminiClient,
    LLMError,
    LLMReply,
    LLMRequest,
    RateLimiter,
    build_llm,
    build_prompt,
    generate,
    load_titles,
    not_found_reply,
)
from src.retrieve import RetrievedChunk

KEY = "secret-key-123"
CONFIG = GenerationConfig("gemini", "test-model", "low", 5, 1000, 14)
REQUEST = LLMRequest("gemini", "test-model", "low", 1000, "rules", "سؤال", {"type": "object"})
FORM = {"found": True, "answer": "خمسون", "citations": [{"passage": 1, "quote": "علامة النجاح في المادة هي خمسون"}]}
TITLES = {"bachelor": "تعليمات البكالوريوس", "phd": "تعليمات الدكتوراه"}
TEXTS = {
    "bachelor": "المادة (1): تسمى هذه تعليمات البكالوريوس.\nالمادة (2): علامة النجاح في المادة\nهي خمسون.",
    "phd": "مقدمة عن برنامج الدكتوراه في الجامعة.",
}
CHUNKS = [
    RetrievedChunk("bachelor", 0, len(TEXTS["bachelor"]), TEXTS["bachelor"], ["المادة 1", "المادة 2"], 0.9),
    RetrievedChunk("phd", 0, len(TEXTS["phd"]), TEXTS["phd"], [], 0.8),
]


class FakeLLM:
    """Return a form chosen by the test, and remember what was asked."""

    def __init__(self, form: dict) -> None:
        self.form = form
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMReply:
        self.requests.append(request)
        return LLMReply(self.form, "test-model", 1.5)


def gemini_reply(text: str = json.dumps(FORM), finish: str = "STOP", version: str = "test-model") -> httpx.Response:
    parts = [{"text": "thinking...", "thought": True}, {"text": text}]
    candidate = {"content": {"parts": parts}, "finishReason": finish}
    return httpx.Response(200, json={"candidates": [candidate], "modelVersion": version})


def gemini(handler: Callable[[httpx.Request], httpx.Response], waits: list[float] | None = None) -> GeminiClient:
    """Return a client whose network is a function, and whose waiting is only written down."""
    waited = [] if waits is None else waits
    return GeminiClient(KEY, RateLimiter(1000), httpx.Client(transport=httpx.MockTransport(handler)), waited.append)


def cite(*citations: tuple[int, str]) -> dict:
    return FORM | {"citations": [{"passage": passage, "quote": quote} for passage, quote in citations]}


# The prompt


def test_the_prompt_numbers_the_chunks_and_names_their_documents() -> None:
    prompt = build_prompt(" ما هي؟ ", CHUNKS, TITLES)
    assert "Passage 1\nDocument: تعليمات البكالوريوس\nText:\nالمادة (1): تسمى" in prompt
    assert "Passage 2\nDocument: تعليمات الدكتوراه\nText:\nمقدمة" in prompt
    assert prompt.endswith("Question: ما هي؟\nLanguage of the answer: Arabic")


def test_the_prompt_names_the_language_of_an_english_question() -> None:
    assert build_prompt("When?", CHUNKS, TITLES).endswith("Language of the answer: English")


def test_the_llm_is_asked_for_an_arabic_quote_and_never_for_an_article() -> None:
    llm = FakeLLM(FORM)
    generate("سؤال", CHUNKS, TITLES, TEXTS, llm, CONFIG)
    citation = llm.requests[0].form["properties"]["citations"]["items"]
    assert set(citation["properties"]) == {"passage", "quote"}
    assert "Articles:" not in llm.requests[0].prompt
    assert "Always copy it in the language of the passage, which is Arabic, also when" in INSTRUCTIONS


def test_every_real_document_has_a_name() -> None:
    titles = load_titles()
    assert all(titles[doc_id] for doc_id in load_clean_texts())


def test_the_rules_recognise_every_note_we_added_to_the_text() -> None:
    notes = [part for text in load_clean_texts().values() for part in text.split("[")[1:]]
    assert len(notes) == 3
    beginnings = ("عنوان أضفناه", "في الوثيقة الأصلية")
    assert all(note.startswith(beginnings) for note in notes)
    assert all(beginning in INSTRUCTIONS for beginning in beginnings)


# Citations and the fixed reply


def test_a_citation_points_to_its_chunk_and_article() -> None:
    result = generate("سؤال", CHUNKS, TITLES, TEXTS, FakeLLM(FORM), CONFIG)
    assert (result.text, result.found) == ("خمسون", True)
    assert result.citations[0].chunk == CHUNKS[0]
    assert result.citations[0].label() == "تعليمات البكالوريوس، المادة 2"


def test_a_chunk_without_an_article_is_cited_by_document() -> None:
    result = generate("سؤال", CHUNKS, TITLES, TEXTS, FakeLLM(cite((2, "مقدمة عن برنامج الدكتوراه في الجامعة"))), CONFIG)
    assert result.citations[0].label() == "تعليمات الدكتوراه"


def test_an_invented_quote_cites_every_article_of_the_chunk() -> None:
    result = generate("سؤال", CHUNKS, TITLES, TEXTS, FakeLLM(cite((1, "علامة النجاح في المادة هي ستون من مئة"))), CONFIG)
    assert result.citations[0].label() == "تعليمات البكالوريوس، المادة 1، المادة 2"
    assert result.citations[0].quote_check == MISSING


def test_an_english_question_gets_its_article_from_an_arabic_quote_only() -> None:
    llm = FakeLLM(FORM | {"answer": "Fifty."})
    result = generate("What is the pass mark?", CHUNKS, TITLES, TEXTS, llm, CONFIG)
    assert llm.requests[0].prompt.endswith("Language of the answer: English")
    assert (result.citations[0].articles, result.citations[0].quote_check) == (("المادة 2",), FOUND)
    translated = FakeLLM(cite((1, "The pass mark of a course is fifty")))
    result = generate("What is the pass mark?", CHUNKS, TITLES, TEXTS, translated, CONFIG)
    assert (result.citations[0].articles, result.citations[0].quote_check) == (("المادة 1", "المادة 2"), MISSING)


def test_citations_of_passages_that_were_not_sent_are_removed() -> None:
    form = cite((0, ""), (-1, ""), (3, ""), (1, "نص"), (1, "نص"))
    result = generate("سؤال", CHUNKS, TITLES, TEXTS, FakeLLM(form), CONFIG)
    assert [citation.chunk for citation in result.citations] == [CHUNKS[0]]


@pytest.mark.parametrize(
    "form",
    [
        {"found": False, "answer": "", "citations": []},
        {"found": False, "answer": "ربما خمسون", "citations": [{"passage": 1, "quote": ""}]},
        cite(),
        cite((7, "نص")),
        FORM | {"answer": "  "},
    ],
)
def test_no_answer_or_no_valid_source_gives_the_fixed_reply(form: dict) -> None:
    result = generate("ما هي؟", CHUNKS, TITLES, TEXTS, FakeLLM(form), CONFIG)
    assert (result.text, result.found, result.citations) == (NOT_FOUND_ARABIC, False, [])


@pytest.mark.parametrize(
    ("question", "reply"),
    [
        ("ما علامة النجاح؟", NOT_FOUND_ARABIC),
        ("What is the pass mark?", NOT_FOUND_ENGLISH),
        ("ما معنى GPA في الجامعة؟", NOT_FOUND_ARABIC),
        ("What does المادة mean in this regulation?", NOT_FOUND_ENGLISH),
    ],
)
def test_the_fixed_reply_is_in_the_language_of_the_question(question: str, reply: str) -> None:
    assert not_found_reply(question) == reply


# The Gemini client


def test_the_request_has_the_settings_and_the_key_only_in_a_header() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return gemini_reply()

    reply = gemini(handler).complete(REQUEST)
    assert (reply.form, reply.model_version, reply.from_cache) == (FORM, "test-model", False)
    body = json.loads(sent[0].content)
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert body["generationConfig"]["maxOutputTokens"] == 1000
    assert "temperature" not in body["generationConfig"]
    assert sent[0].headers["x-goog-api-key"] == KEY
    assert KEY not in str(sent[0].url) and KEY not in sent[0].content.decode()


def test_a_busy_server_is_tried_again() -> None:
    answers = iter([httpx.Response(503), httpx.Response(429), gemini_reply()])
    waits: list[float] = []
    assert gemini(lambda _: next(answers), waits).complete(REQUEST).form == FORM
    assert waits == list(WAITS_SECONDS[:2])


def test_a_timeout_is_tried_again_but_not_forever() -> None:
    tries: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tries.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="ReadTimeout"):
        gemini(handler).complete(REQUEST)
    assert len(tries) == len(WAITS_SECONDS) + 1


def test_a_used_up_daily_quota_is_not_tried_again() -> None:
    quota = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
    tries: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        tries.append(1)
        return httpx.Response(429, json={"error": {"details": [{"violations": [quota]}]}})

    with pytest.raises(LLMError, match="daily quota of test-model is used up"):
        gemini(handler).complete(REQUEST)
    assert len(tries) == 1


class FakeTime:
    """A clock that moves only when somebody waits."""

    def __init__(self) -> None:
        self.now = 0.0

    def wait(self, seconds: float) -> None:
        self.now += seconds


def test_no_minute_has_more_requests_than_allowed() -> None:
    clock = FakeTime()
    limiter = RateLimiter(3, clock.wait, lambda: clock.now)
    starts = []
    for _ in range(10):
        limiter.wait_for_turn()
        starts.append(clock.now)
        clock.now += 1  # each request takes one second
    assert starts == [0, 1, 2, 60, 61, 62, 120, 121, 122, 180]


def test_new_tries_count_towards_the_limit() -> None:
    clock = FakeTime()
    http = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    client = GeminiClient(KEY, RateLimiter(2, clock.wait, lambda: clock.now), http, wait=lambda _: None)
    with pytest.raises(LLMError):
        client.complete(REQUEST)
    assert clock.now == 120  # 5 tries at 2 a minute


def test_a_wrong_request_is_not_tried_again() -> None:
    waits: list[float] = []
    with pytest.raises(LLMError, match="HTTP 400 bad"):
        gemini(lambda _: httpx.Response(400, text="bad"), waits).complete(REQUEST)
    assert waits == []


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (gemini_reply(version="newer-model"), "newer-model answered"),
        (gemini_reply(finish="MAX_TOKENS"), "MAX_TOKENS"),
        (gemini_reply(text="not json"), "not valid JSON"),
        (httpx.Response(200, json={"modelVersion": "test-model"}), "no reply"),
    ],
)
def test_an_unusable_reply_is_an_error(reply: httpx.Response, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        gemini(lambda _: reply).complete(REQUEST)


# The cache and the key


def test_a_repeated_request_comes_from_the_cache_with_its_first_time(tmp_path: Path) -> None:
    client = FakeLLM(FORM)
    first = CachedLLM(client, tmp_path).complete(REQUEST)
    second = CachedLLM(client, tmp_path).complete(REQUEST)
    assert len(client.requests) == 1
    assert second == replace(first, from_cache=True)


@pytest.mark.parametrize(
    "change",
    [{"model": "other"}, {"thinking_level": "high"}, {"max_output_tokens": 5}, {"prompt": "x"}, {"instructions": "x"}],
)
def test_any_change_asks_again(tmp_path: Path, change: dict) -> None:
    client = FakeLLM(FORM)
    CachedLLM(client, tmp_path).complete(REQUEST)
    assert not CachedLLM(client, tmp_path).complete(replace(REQUEST, **change)).from_cache


def test_an_error_is_not_saved(tmp_path: Path) -> None:
    with pytest.raises(LLMError):
        CachedLLM(gemini(lambda _: httpx.Response(400)), tmp_path).complete(REQUEST)
    assert list(tmp_path.iterdir()) == []


def test_the_key_is_not_in_logs_errors_or_cache_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    CachedLLM(gemini(lambda _: gemini_reply()), tmp_path).complete(REQUEST)
    with pytest.raises(LLMError) as error:
        gemini(lambda _: httpx.Response(400, text=f"wrong key {KEY}")).complete(REQUEST)
    assert "wrong key <key>" in str(error.value)
    assert KEY not in caplog.text
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and KEY not in files[0].read_text(encoding="utf-8")


def test_the_key_is_read_from_the_env_file_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATOR_API_KEY", KEY)
    env_file = tmp_path / ".env"
    env_file.write_text("GENERATOR_PROVIDER=gemini\nGENERATOR_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="GENERATOR_API_KEY is missing"):
        build_llm(CONFIG, env_file, tmp_path)


def test_the_provider_must_match_and_be_known(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"GENERATOR_PROVIDER=other\nGENERATOR_API_KEY={KEY}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be gemini"):
        build_llm(CONFIG, env_file, tmp_path)
    with pytest.raises(ValueError, match="no client"):
        build_llm(replace(CONFIG, provider="other"), env_file, tmp_path)
