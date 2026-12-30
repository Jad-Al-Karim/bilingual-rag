"""Every answer must be saved once, a stopped run must continue, and failed quotes must be readable."""

import csv
import io
from pathlib import Path

import httpx
import pytest

from src.build_test_set import Question
from src.chunk import Chunk, load_clean_texts
from src.citations import CHECKS, FOUND, place_quote
from src.config import load_config
from src.evaluate import QUESTIONS_FILE, RESULTS_DIR, load_questions
from src.experiment_a import read_csv
from src.experiment_c import (
    ANSWERS_DIR,
    CONFIGS_DIR,
    FAILED_FILE,
    FROZEN_PROMPTS,
    NO_RETRIEVAL,
    NO_RETRIEVAL_INSTRUCTIONS,
    SETUPS,
    SUMMARY_FILE,
    answer_without_retrieval,
    failed_quote_rows,
    load_answers,
    make_summary,
    prompt_checksum,
    run_checksum,
    run_setup,
    summary_row,
)
from src.generate import (
    NOT_FOUND_ENGLISH,
    WAITS_SECONDS,
    Citation,
    GeminiClient,
    LLMError,
    LLMReply,
    LLMRequest,
    RateLimiter,
    RateLimitError,
)
from src.index import collection_name
from src.pipeline import Answer
from src.quote_differences import compare_quote
from src.retrieve import RetrievedChunk

BEST = load_config(CONFIGS_DIR / "best.yaml")
QUESTIONS = [Question(f"q{n}", f"سؤال {n}", "ar", n != 3, "", []) for n in (1, 2, 3)]
CHUNK = RetrievedChunk("doc", 0, 40, "x" * 40, ["المادة 1", "المادة 2"], 0.5)


def make_answer(found: bool = True, check: str = FOUND) -> Answer:
    citations = [Citation(CHUNK, "وثيقة", ("المادة 1",), "نص منقول", check)] if found else []
    return Answer("جواب", found, citations, [CHUNK], 0.1, 1.0, False, "test-model")


class FakeAsk:
    """Answer every question, but raise the given error at one of them the first time."""

    def __init__(self, stop_at: str = "", error: Exception | None = None) -> None:
        self.stop_at, self.error = stop_at, error
        self.asked: list[str] = []

    def __call__(self, question: Question) -> Answer:
        self.asked.append(question.id)
        if question.id == self.stop_at and self.error:
            error, self.error = self.error, None
            raise error
        return make_answer(found=question.answerable)


# --- Stopping and continuing ---


def test_a_run_continues_after_a_rate_limit_without_repeating_questions(tmp_path: Path) -> None:
    path = tmp_path / "best.jsonl"
    ask = FakeAsk("q2", RateLimitError("limit"))
    with pytest.raises(RateLimitError):
        run_setup("best", "v1", QUESTIONS, ask, path)
    assert ask.asked == ["q1", "q2"]  # it stopped at once
    assert [row["id"] for row in load_answers(path)] == ["q1"]
    ask.asked.clear()
    assert run_setup("best", "v1", QUESTIONS, ask, path) == []
    assert ask.asked == ["q2", "q3"]
    assert [row["id"] for row in load_answers(path)] == ["q1", "q2", "q3"]
    ask.asked.clear()
    run_setup("best", "v1", QUESTIONS, ask, path)
    assert ask.asked == []


def test_another_error_skips_one_question_and_the_next_run_fills_it_in_order(tmp_path: Path) -> None:
    path = tmp_path / "best.jsonl"
    ask = FakeAsk("q2", LLMError("bad reply"))
    assert run_setup("best", "v1", QUESTIONS, ask, path) == ["q2"]
    assert [row["id"] for row in load_answers(path)] == ["q1", "q3"]
    ask.asked.clear()
    assert run_setup("best", "v1", QUESTIONS, ask, path) == []
    assert ask.asked == ["q2"]
    assert [row["id"] for row in load_answers(path)] == ["q1", "q2", "q3"]


def test_answers_of_another_prompt_or_config_are_not_mixed(tmp_path: Path) -> None:
    path = tmp_path / "best.jsonl"
    run_setup("best", "v1", QUESTIONS, FakeAsk(), path)
    with pytest.raises(ValueError, match="another prompt or config"):
        run_setup("best", "v2", QUESTIONS, FakeAsk(), path)
    assert run_checksum(BEST) != run_checksum(load_config(CONFIGS_DIR / "qwen3_0_6b_480.yaml"))


@pytest.mark.parametrize(
    ("status", "text", "error", "tries"),
    [
        (429, "GenerateRequestsPerDay", RateLimitError, 1),
        (429, "per minute", RateLimitError, len(WAITS_SECONDS) + 1),
        (503, "busy", LLMError, len(WAITS_SECONDS) + 1),
    ],
)
def test_the_client_says_when_the_reason_is_a_rate_limit(status: int, text: str, error: type, tries: int) -> None:
    seen: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        seen.append(1)
        return httpx.Response(status, text=text)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = GeminiClient("key", RateLimiter(1000), http, wait=lambda _: None)
    with pytest.raises(LLMError) as caught:
        client.complete(LLMRequest("gemini", "m", "low", 10, "", "", {}))
    assert (type(caught.value), len(seen)) == (error, tries)


# --- The prompts and the setup without retrieval ---


def test_the_prompts_are_the_frozen_ones() -> None:
    assert prompt_checksum() == FROZEN_PROMPTS


class FixedLLM:
    def __init__(self, form: dict) -> None:
        self.form = form
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMReply:
        self.requests.append(request)
        return LLMReply(self.form, "test-model", 1.5)


def test_without_retrieval_the_llm_gets_no_passages_and_cites_nothing() -> None:
    llm = FixedLLM({"found": True, "answer": "Fifty."})
    result = answer_without_retrieval("What is the pass mark?", llm, BEST)
    assert (result.text, result.found, result.citations, result.chunks) == ("Fifty.", True, [], [])
    request = llm.requests[0]
    assert request.instructions == NO_RETRIEVAL_INSTRUCTIONS
    assert request.prompt == "Question: What is the pass mark?\nLanguage of the answer: English"
    assert (request.model, request.thinking_level) == (BEST.generation.model, BEST.generation.thinking_level)


@pytest.mark.parametrize("form", [{"found": False, "answer": ""}, {"found": True, "answer": " "}])
def test_without_retrieval_the_llm_can_refuse(form: dict) -> None:
    result = answer_without_retrieval("What?", FixedLLM(form), BEST)
    assert (result.text, result.found) == (NOT_FOUND_ENGLISH, False)


def test_the_worst_setup_has_the_lowest_main_score() -> None:
    rows = read_csv(RESULTS_DIR / "retrieval.csv")
    assert min(rows, key=lambda row: float(row["all_hit_rate_1500"]))["config"] == SETUPS["worst"]


def test_setups_with_the_same_collection_run_one_after_the_other() -> None:
    names = [collection_name(load_config(CONFIGS_DIR / f"{config}.yaml")) for setup, config in SETUPS.items() if setup != NO_RETRIEVAL]
    changes = sum(first != second for first, second in zip(names, names[1:]))
    assert changes == len(set(names)) - 1


# --- Counting ---


def test_refusals_and_quote_checks_are_counted(tmp_path: Path) -> None:
    results = {"q1": make_answer(check="missing"), "q2": make_answer(found=False), "q3": make_answer(found=False)}
    path = tmp_path / "best.jsonl"
    run_setup("best", "v1", QUESTIONS, lambda question: results[question.id], path)
    row = summary_row("best", load_answers(path))
    assert (row["answerable"], row["wrong_refusals"], row["unanswerable"], row["correct_refusals"]) == (2, 1, 1, 1)
    assert (row["citations"], row["quote_found"], row["quote_missing"], row["answers_with_fallback"]) == (1, 0, 1, 1)
    assert row["median_seconds"] == 1.1


# --- Failed quotes ---


@pytest.mark.parametrize(
    ("quote", "closest", "differences"),
    [
        ("ب ج خطأ هـ", "ب ج د هـ", "خطأ -> د"),
        ("ب ج هـ و", "ب ج د هـ و", "(nothing) -> د"),
        ("ب ج زائد د هـ", "ب ج د هـ", "زائد -> (nothing)"),
        ("ب ج خطأ", "ب ج د", "خطأ -> د"),
        ("خطأ د هـ", "ج د هـ", "خطأ -> ج"),
        ("ب ج د", "ب ج د", ""),
    ],
)
def test_the_words_that_differ_are_listed(quote: str, closest: str, differences: str) -> None:
    result = compare_quote(quote, "أ ب ج د هـ و ز")
    assert (result.closest_text, result.differences) == (closest, differences)
    assert (result.similarity == 1) == (not differences)


def test_a_quote_with_no_word_of_the_chunk_has_no_closest_text() -> None:
    assert compare_quote("The pass mark", "علامة النجاح") == compare_quote("Fifty", "خمسون")
    assert compare_quote("The pass mark", "علامة النجاح").closest_text == ""


def test_the_real_miscopied_quote_of_q05_shows_the_wrong_word() -> None:
    text = load_clean_texts()["bachelor_degree_2017_ar"][21248:22076]
    quote = "عدد الساعات التي سجلها الطالب في ذلك الفصل باستهناء الفصل الصيفي."
    assert compare_quote(quote, text).differences == "باستهناء -> باستثناء"


def test_only_failed_quotes_are_listed() -> None:
    citation = {"doc_id": "doc", "start": 0, "end": 11, "cited_articles": ["المادة 1", "المادة 2"]}
    row = {"setup": "best", "id": "q1", "language": "ar"}
    checks = [citation | {"quote": "ب ج خطأ", "quote_check": check} for check in CHECKS]
    lines = failed_quote_rows([row | {"citations": checks}], {"doc": "أ ب ج د هـ و"})
    assert [line["check"] for line in lines] == ["missing", "repeated", "too_short"]
    assert (lines[0]["quote"], lines[0]["differences"], lines[0]["cited_articles"]) == ("ب ج خطأ", "خطأ -> د", "المادة 1، المادة 2")


# --- The saved results of the real run ---


def as_csv(rows: list[dict]) -> str:
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def test_all_200_answers_are_saved_with_the_frozen_prompts() -> None:
    expected = [(question.id, question.answerable) for question in load_questions(QUESTIONS_FILE)]
    assert len(expected) == 50
    for setup, config in SETUPS.items():
        rows = load_answers(ANSWERS_DIR / f"{setup}.jsonl")
        assert [(row["id"], row["answerable"]) for row in rows] == expected
        checksum = run_checksum(load_config(CONFIGS_DIR / f"{config}.yaml"))
        assert {(row["setup"], row["run_checksum"], row["model_version"]) for row in rows} == {(setup, checksum, BEST.generation.model)}
        assert all(bool(row["citations"]) == (row["found"] and setup != NO_RETRIEVAL) for row in rows)
        assert all(len(row["chunks"]) == (0 if setup == NO_RETRIEVAL else 5) for row in rows)


def test_every_saved_quote_check_can_be_worked_out_again() -> None:
    texts = load_clean_texts()
    for setup in SETUPS:
        for row in load_answers(ANSWERS_DIR / f"{setup}.jsonl"):
            for saved in row["citations"]:
                text = texts[saved["doc_id"]]
                chunk = Chunk(saved["doc_id"], saved["start"], saved["end"], text[saved["start"] : saved["end"]], saved["chunk_articles"])
                place = place_quote(saved["quote"], chunk, text)
                assert (list(place.articles), place.check) == (saved["cited_articles"], saved["quote_check"])


def test_the_summary_files_are_up_to_date() -> None:
    summary, failed = make_summary()
    assert (RESULTS_DIR / SUMMARY_FILE).read_text(encoding="utf-8") == as_csv(summary)
    path = RESULTS_DIR / FAILED_FILE
    assert path.exists() == bool(failed)
    assert not failed or path.read_text(encoding="utf-8") == as_csv(failed)
