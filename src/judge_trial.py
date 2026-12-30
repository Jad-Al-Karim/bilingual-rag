"""Try the judge on tuning answers, and estimate what the full run needs.

These verdicts may be shown: no tuning question is in the test set or in the 30 answers of H4.
Two answers were made wrong on purpose, because a judge that accepts everything is useless.

Usage: python -m src.judge_trial --config configs/best.yaml
"""

import argparse
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from src.build_test_set import Question
from src.chunk import load_clean_texts
from src.config import load_config
from src.evaluate import RESULTS_DIR, load_questions
from src.experiment_c import NO_RETRIEVAL, answer_row, answer_without_retrieval, load_answers
from src.generate import RateLimitError, build_llm, load_titles
from src.judge import CORRECTNESS, FAITHFULNESS, JUDGE_CONFIG, Row, Task, faithfulness_score, load_tasks, make_tasks, run_tasks
from src.judge_client import GroqClient, JudgeReply, build_judge, load_judge_config
from src.measure_quotes import TUNING_FILE
from src.pipeline import load_pipeline

TRIAL_FILE = RESULTS_DIR / "judge_trial.jsonl"
WITH_RETRIEVAL = ("t01", "t04", "t05", "t08")
WITHOUT_RETRIEVAL = ("t01", "t04")
# question -> (right words, wrong words). They replace part of the real answer.
MADE_WRONG = {
    "t03": ("لا، لا يحق للطالب", "نعم، يحق للطالب"),
    "t04": ("thirty days", "sixty days"),
}


class LimitRecorder:
    """Pass requests on, and remember the limits in the newest reply."""

    def __init__(self, client: GroqClient) -> None:
        self._client = client
        self.limits: dict[str, str] = {}

    def complete(self, prompt: str, form_name: str, form: dict) -> JudgeReply:
        """Ask the real client."""
        reply = self._client.complete(prompt, form_name, form)
        self.limits = reply.limits
        return reply


def make_wrong(question_id: str, answer: str) -> str:
    """Put the planted mistake into a real answer."""
    right, wrong = MADE_WRONG[question_id]
    if answer.count(right) != 1:
        raise ValueError(f"The answer to {question_id} does not have the words to replace")
    return answer.replace(right, wrong)


def trial_answers(config_path: Path) -> list[tuple[str, Question, Row]]:
    """Return the answers to try. The replies of the generator come from its cache if they are there."""
    config = load_config(config_path)
    questions = {question.id: question for question in load_questions(TUNING_FILE)}
    pipeline, llm = load_pipeline(config), build_llm(config.generation)
    answers = []
    for id_ in WITH_RETRIEVAL:
        answers.append(("best", questions[id_], answer_row("best", "", questions[id_], pipeline.answer(questions[id_].question))))
    for id_ in WITHOUT_RETRIEVAL:
        result = answer_without_retrieval(questions[id_].question, llm, config)
        answers.append((NO_RETRIEVAL, questions[id_], answer_row(NO_RETRIEVAL, "", questions[id_], result)))
    for id_ in MADE_WRONG:
        row = answer_row("made_wrong", "", questions[id_], pipeline.answer(questions[id_].question))
        answers.append(("made_wrong", questions[id_], row | {"answer": make_wrong(id_, row["answer"])}))
    return answers


def estimate(rows: Sequence[Row], trial: Sequence[Task], full: Sequence[Task]) -> list[str]:
    """Return the expected tokens of the full run, for each kind of request.

    The prompt grows with its length, so tokens per character come from the trial. The length of
    the replies is the mean of the trial.
    """
    lengths = {task.key: len(task.prompt) for task in trial}
    lines, total = [], 0.0
    for kind in (FAITHFULNESS, CORRECTNESS):
        some = [row for row in rows if row["kind"] == kind]
        per_letter = sum(row["prompt_tokens"] for row in some) / sum(lengths[row["setup"], row["id"], kind] for row in some)
        reply = statistics.fmean(row["completion_tokens"] for row in some)
        prompts = [len(task.prompt) * per_letter for task in full if task.kind == kind]
        tokens = sum(prompts) + reply * len(prompts)
        total += tokens
        lines.append(
            f"{kind}: {len(prompts)} requests, about {statistics.fmean(prompts):.0f} tokens in and {reply:.0f} out each, "
            f"largest prompt {max(prompts):.0f}, together {tokens:,.0f}"
        )
    return [*lines, f"All: {len(full)} requests, about {total:,.0f} tokens"]


def days_needed(tokens: float, requests: int, tokens_per_day: int, requests_per_day: int) -> int:
    """Return the number of days, from whichever limit is reached first."""
    return math.ceil(max(tokens / tokens_per_day, requests / requests_per_day))


def show(answers: Sequence[tuple[str, Question, Row]], rows: Sequence[Row]) -> None:
    """Print each answer with its verdicts and reasons."""
    judged = {(row["setup"], row["id"], row["kind"]): row["result"] for row in rows}
    for setup, question, answer in answers:
        print(f"\n### {question.id} ({question.language}), {setup}\nQ: {question.question}\nReference: {question.reference_answer}\nAnswer: {answer['answer']}")
        claims = judged.get((setup, question.id, FAITHFULNESS))
        if claims:
            print(f"FAITHFULNESS {faithfulness_score(claims):.2f}")
            for claim in claims["claims"]:
                print(f"  [{'supported' if claim['supported'] else 'NOT SUPPORTED'}, passage {claim['passage']}] {claim['claim']}\n      {claim['reason']}")
        correct = judged.get((setup, question.id, CORRECTNESS))
        if correct:
            print(f"CORRECTNESS {correct['verdict']}\n      {correct['reason']}")


def main() -> int:
    """Run the trial, show it, and print the estimate."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Try the judge on tuning answers")
    parser.add_argument("--config", type=Path, required=True)
    answers = trial_answers(parser.parse_args().config)
    config = load_judge_config(JUDGE_CONFIG)
    texts, titles = load_clean_texts(), load_titles()
    tasks = [task for setup, question, row in answers for task in make_tasks(setup, row, question, texts, titles)]
    judge = LimitRecorder(build_judge(config))
    try:
        run_tasks(tasks, judge, config, TRIAL_FILE)
    except RateLimitError as error:
        print(f"STOPPED: {error}")
    rows = load_answers(TRIAL_FILE)
    show(answers, rows)
    print(f"\nTokens in the trial: {sum(row['prompt_tokens'] + row['completion_tokens'] for row in rows):,}, cached {sum(row['cached_tokens'] for row in rows):,}")
    print("\n".join(estimate(rows, tasks, load_tasks())))
    print(f"Limits in the newest reply: {judge.limits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
