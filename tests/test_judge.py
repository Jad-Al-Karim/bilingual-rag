"""The judge must stay one model, continue after a daily limit, and never show a score of a test answer."""

import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from src.build_test_set import Evidence, Question
from src.chunk import load_clean_texts
from src.evaluate import load_questions
from src.experiment_c import NO_RETRIEVAL, load_answers
from src.generate import WAITS_SECONDS, LLMError, RateLimiter, RateLimitError
from src import make_label_file
from src.judge import CORRECTNESS, FAITHFULNESS, FORMS, JUDGE_CONFIG, JUDGEMENTS_FILE, Task, check_saved, article_around, faithfulness_score, load_tasks, make_tasks, run_tasks
from src.judge_client import GroqClient, JudgeReply, build_judge, load_judge_config, seconds_in
from src.judge_trial import days_needed, make_wrong
from src.make_label_file import KEY_FILE, LABEL_COLUMNS, LABELS_FILE, QUOTAS, make_files
from src.measure_quotes import TUNING_FILE

CONFIG = load_judge_config(JUDGE_CONFIG)
TASKS = [Task("best", f"q{n}", CORRECTNESS, f"prompt {n}") for n in (1, 2, 3)]
VERDICT = {"reason": "The secret reason", "verdict": "incorrect"}
QUESTION = Question("q1", "سؤال", "ar", True, "المرجع", [Evidence("doc", 0, 4, "دليل")])
ROW = {"id": "q1", "found": True, "answerable": True, "answer": "الجواب", "chunks": [{"doc_id": "doc", "start": 5, "end": 9}]}
TEXTS, TITLES = {"doc": "دليل نص آخر"}, {"doc": "وثيقة"}


def groq_reply(form: dict = VERDICT, model: str = CONFIG.model, finish: str = "stop") -> httpx.Response:
    data = {
        "model": model,
        "system_fingerprint": "fp",
        "choices": [{"finish_reason": finish, "message": {"content": json.dumps(form)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 60}},
    }
    return httpx.Response(200, json=data, headers={"x-ratelimit-limit-requests": "100"})


class Network:
    """Give the replies in order, and remember the requests and waits."""

    def __init__(self, *replies: httpx.Response) -> None:
        self.replies = list(replies)
        self.sent: list[httpx.Request] = []
        self.waits: list[float] = []

    def client(self) -> GroqClient:
        def handler(request: httpx.Request) -> httpx.Response:
            self.sent.append(request)
            return self.replies.pop(0)

        http = httpx.Client(transport=httpx.MockTransport(handler))
        return GroqClient("secret-key", CONFIG, RateLimiter(1000), http, self.waits.append)


DAILY = httpx.Response(429, text="Rate limit reached: tokens per day (TPD)", headers={"retry-after": "4000"})
MINUTE = httpx.Response(429, text="Rate limit reached: tokens per minute (TPM)", headers={"retry-after": "12"})


# --- One run, one judge, several days ---


def test_the_run_continues_after_a_daily_limit_without_repeating(tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    first = Network(groq_reply(), DAILY)
    with pytest.raises(RateLimitError, match="daily limit"):
        run_tasks(TASKS, first.client(), CONFIG, path)
    assert len(first.sent) == 2  # it stopped at once
    assert [row["id"] for row in load_answers(path)] == ["q1"]
    second = Network(groq_reply(), groq_reply())
    assert run_tasks(TASKS, second.client(), CONFIG, path) == []
    asked = [json.loads(request.content)["messages"][0]["content"] for request in second.sent]
    assert asked == ["prompt 2", "prompt 3"]
    third = Network()
    assert run_tasks(TASKS, third.client(), CONFIG, path) == []


@pytest.mark.parametrize("change", [{"model": "openai/gpt-oss-20b"}, {"reasoning_effort": "low"}, {"temperature": 0.5}])
def test_a_started_run_refuses_another_judge(tmp_path: Path, change: dict) -> None:
    path = tmp_path / "judgements.jsonl"
    run_tasks(TASKS[:1], Network(groq_reply()).client(), CONFIG, path)
    network = Network()
    with pytest.raises(ValueError, match="One run must use one judge"):
        run_tasks(TASKS, network.client(), replace(CONFIG, **change), path)
    assert network.sent == []
    run_tasks(TASKS[:1], network.client(), replace(CONFIG, requests_per_minute=1), path)  # only the speed


def test_a_changed_answer_is_not_mixed_with_its_old_judgement(tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    run_tasks(TASKS[:1], Network(groq_reply()).client(), CONFIG, path)
    with pytest.raises(ValueError, match="another judge, prompt or answer"):
        run_tasks([replace(TASKS[0], prompt="new answer")], Network().client(), CONFIG, path)


def test_a_reply_of_another_model_is_never_saved(tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    failed = run_tasks(TASKS[:2], Network(groq_reply(model="other"), groq_reply()).client(), CONFIG, path)
    assert ([task.id for task in failed], [row["id"] for row in load_answers(path)]) == (["q1"], ["q2"])


def test_no_verdict_is_printed_during_the_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    run_tasks(TASKS, Network(*[groq_reply() for _ in TASKS]).client(), CONFIG, tmp_path / "j.jsonl")
    shown = capsys.readouterr().out
    assert "best q1 correctness saved" in shown
    assert VERDICT["verdict"] not in shown and VERDICT["reason"] not in shown


# --- The client ---


def test_the_request_asks_one_model_for_a_strict_form() -> None:
    network = Network(groq_reply())
    reply = network.client().complete("prompt", CORRECTNESS, FORMS[CORRECTNESS])
    body = json.loads(network.sent[0].content)
    assert (body["model"], body["temperature"], body["reasoning_effort"]) == ("openai/gpt-oss-120b", 0.0, "medium")
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "secret-key" not in network.sent[0].content.decode()
    assert (reply.form, reply.prompt_tokens, reply.cached_tokens, reply.completion_tokens) == (VERDICT, 100, 60, 20)


def test_a_limit_per_minute_is_waited_for() -> None:
    network = Network(MINUTE, groq_reply())
    assert network.client().complete("prompt", CORRECTNESS, {}).form == VERDICT
    assert 12 in network.waits


@pytest.mark.parametrize(("reply", "tries"), [(httpx.Response(400, text="bad secret-key"), 1), (httpx.Response(503), len(WAITS_SECONDS) + 1)])
def test_errors_are_reported_without_the_key(reply: httpx.Response, tries: int) -> None:
    network = Network(*[reply] * tries)
    with pytest.raises(LLMError) as error:
        network.client().complete("prompt", CORRECTNESS, {})
    assert (len(network.sent), type(error.value)) == (tries, LLMError)
    assert "secret-key" not in str(error.value)


def test_a_reply_that_is_cut_off_is_an_error() -> None:
    with pytest.raises(LLMError, match="incomplete: length"):
        Network(groq_reply(finish="length")).client().complete("prompt", CORRECTNESS, {})


@pytest.mark.parametrize(("text", "seconds"), [("7.66s", 7.66), ("2m59.5s", 179.5), ("1h2m", 3720), ("120ms", 0.12), ("12", 12), ("0", 0)])
def test_times_are_read(text: str, seconds: float) -> None:
    assert seconds_in(text) == pytest.approx(seconds)


def test_the_judge_must_be_from_another_provider(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("GENERATOR_PROVIDER=groq\nJUDGE_PROVIDER=Groq\nJUDGE_API_KEY=k\n", encoding="utf-8")
    with pytest.raises(ValueError, match="generator's provider"):
        build_judge(CONFIG, env)


# --- What is judged ---


def test_an_answer_gets_two_separate_requests() -> None:
    faithfulness, correctness = make_tasks("best", ROW, QUESTION, TEXTS, TITLES)
    assert (faithfulness.kind, correctness.kind) == (FAITHFULNESS, CORRECTNESS)
    assert "Passage 1\nDocument: وثيقة\nText:\nنص آ" in faithfulness.prompt and "المرجع" not in faithfulness.prompt
    assert "المرجع" in correctness.prompt and "دليل" in correctness.prompt and "Passage 1" not in correctness.prompt
    assert all("best" not in task.prompt for task in (faithfulness, correctness))


def test_correctness_is_checked_against_the_whole_article() -> None:
    question = next(question for question in load_questions(TUNING_FILE) if question.id == "t01")
    evidence, text = question.evidence[0], load_clean_texts()[question.evidence[0].doc_id]
    article = article_around(evidence, text)
    assert "(22)" in article and "(22)" not in evidence.text  # the exception that the first trial called wrong
    assert article.startswith("المادة (12)") and "المادة (13)" not in article
    assert article_around(Evidence("doc", 0, 4, "دليل"), "دليل نص") == "دليل"


def test_without_retrieval_only_correctness_is_scored() -> None:
    assert [task.kind for task in make_tasks(NO_RETRIEVAL, ROW, QUESTION, TEXTS, TITLES)] == [CORRECTNESS]


def test_refusals_and_answers_without_a_reference_are_left_to_code() -> None:
    assert make_tasks("best", ROW | {"found": False}, QUESTION, TEXTS, TITLES) == []
    assert make_tasks(NO_RETRIEVAL, ROW | {"answerable": False}, QUESTION, TEXTS, TITLES) == []


def test_the_real_answers_give_263_requests_mixed_by_question() -> None:
    tasks = load_tasks()
    assert (sum(t.kind == FAITHFULNESS for t in tasks), sum(t.kind == CORRECTNESS for t in tasks)) == (112, 151)
    assert len({task.key for task in tasks}) == len(tasks)
    assert {task.setup for task in tasks[:20]} == {"best", "best_rerank", "worst", NO_RETRIEVAL}


def test_faithfulness_is_the_share_of_supported_claims() -> None:
    assert faithfulness_score({"claims": [{"supported": True}, {"supported": False}, {"supported": True}, {"supported": True}]}) == 0.75


# --- The trial ---


def test_a_mistake_is_planted_only_where_its_words_are() -> None:
    assert make_wrong("t04", "within thirty days.") == "within sixty days."
    with pytest.raises(ValueError, match="does not have the words"):
        make_wrong("t04", "within a month.")


def test_the_days_come_from_the_limit_that_is_reached_first() -> None:
    assert days_needed(500_000, 90, 200_000, 100) == 3
    assert days_needed(100_000, 263, 200_000, 100) == 3
    assert days_needed(100_000, 90, 200_000, 100) == 1


# --- The full run and the 30 answers for the owner ---


def test_every_answer_was_judged_once_by_the_same_judge() -> None:
    rows, tasks = load_answers(JUDGEMENTS_FILE), load_tasks()
    # Only keys are compared, so a failing test cannot show a verdict.
    assert Counter((row["setup"], row["id"], row["kind"]) for row in rows) == Counter(task.key for task in tasks)
    check_saved(rows, tasks, CONFIG)


def read_labels(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_the_30_answers_are_varied_and_have_their_evidence() -> None:
    labels, key = make_files()
    assert (len(labels), len({row["id"] for row in key})) == (30, 30)
    assert Counter(row["setup"] for row in key) == {setup: sum(quota) for setup, quota in QUOTAS.items()}
    assert all(row[column] == "" for row in labels for column in LABEL_COLUMNS)
    assert all(row["question"] and row["answer"] and row["reference_answer"] and row["article"] for row in labels)
    without = {row["label_id"] for row in key if row["setup"] == NO_RETRIEVAL}
    assert {row["label_id"] for row in labels if row["passages"] == "NO PASSAGES"} == without
    # Excel would read a cell that starts like this as a formula.
    assert not any(str(value).startswith(("=", "+", "-", "@")) for row in labels for value in row.values())


def test_the_saved_label_file_has_no_setup_and_no_judge_score() -> None:
    labels, key = make_files()
    saved = read_labels(LABELS_FILE)
    assert [row["label_id"] for row in saved] == [row["label_id"] for row in labels]
    assert set(saved[0]) == {"label_id", *LABEL_COLUMNS, "question", "answer", "reference_answer", "article", "passages"}
    assert read_labels(KEY_FILE) == key
    assert "JUDGEMENTS_FILE" not in Path(make_label_file.__file__).read_text(encoding="utf-8")


def test_labels_are_never_written_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "labels.csv"
    monkeypatch.setattr(make_label_file, "LABELS_FILE", path)
    monkeypatch.setattr(make_label_file, "KEY_FILE", tmp_path / "key.csv")
    assert make_label_file.main() == 0
    rows = read_labels(path)
    rows[3]["human_correctness"] = "correct"
    make_label_file.write_for_excel(path, rows)
    before = path.read_bytes()
    assert make_label_file.main() == 1
    assert path.read_bytes() == before
