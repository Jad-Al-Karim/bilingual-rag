"""Write docs/answer-results.md: how good the answers of experiment C are, and how far to trust the judge.

All numbers come from the saved answers, judgements and labels. No model is needed.

Usage: python -m src.answer_report
"""

import random
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.agreement import (
    LABELS,
    WEAK_BELOW,
    Comparison,
    chance_agreement,
    cohens_kappa,
    is_weak,
    kappa_interval,
    load_comparisons,
    of_kind,
    raw_agreement,
    read_labels,
)
from src.experiment_a import show, table
from src.experiment_c import ANSWERS_DIR, NO_RETRIEVAL, SETUPS, load_answers
from src.judge import CORRECTNESS, FAITHFULNESS, JUDGEMENTS_FILE, faithfulness_score
from src.make_label_file import LABELS_FILE
from src.metrics import CONFIDENCE, RESAMPLES, SEED, Estimate, bootstrap, percentile
from src.retrieval_report import DOCS_DIR

REPORT = "answer-results.md"
BEST = "best"
TITLES = {
    "best": "Best (recommended)",
    "best_rerank": "Best with reranker",
    "worst": "Worst search",
    NO_RETRIEVAL: "No retrieval",
}
REFUSED = "refused"
OUTCOMES = ("correct", "partly_correct", "incorrect", REFUSED)

# Written by the coding agent after the comparison, from the passages. They change no label or score.
READINGS = {
    "a04": "the answer is supported. The list is of things that are not covered. Its heading is in another passage that the "
    "judge also had, so the judge is wrong.",
    "a07": "the answer is supported. The original prints 3.65 as `65ر3`, and the judge did not accept that, so the judge is wrong.",
    "a09": "the answer is supported. Passage 3 has the two weeks and the dean.",
    "a13": "the answer is supported. Passage 1 has the same rule, for bachelor students. The judge's label fits, but its reason "
    "is wrong: the passage says two working weeks, not two working days.",
    "a15": "the answer is supported. Passage 1 has the same rule in point 5.",
    "a23": "the answer is supported. Passage 3 has the six semesters, consecutive or separate.",
    "a24": "the answer is supported. Passage 4 has the same sentence.",
    "a27": "the answer is supported. Passage 1 has the 60% average of the two papers.",
}

Row = dict[str, Any]


@dataclass(frozen=True)
class Scored:
    """One saved answer with what the judge or the code says about it."""

    id: str
    language: str
    answerable: bool
    found: bool
    outcome: str | None  # one of OUTCOMES, or None for a question that the documents do not answer
    faithfulness: float | None  # None without an answer or without passages
    seconds: float


def score_answers(rows: Sequence[Row], results: Mapping[tuple[str, str, str], Row]) -> list[Scored]:
    """Join the answers of one setup with their judgements."""
    scored = []
    for row in rows:
        outcome = faithfulness = None
        if row["answerable"]:
            outcome = results[row["setup"], row["id"], CORRECTNESS]["verdict"] if row["found"] else REFUSED
        if row["found"] and row["setup"] != NO_RETRIEVAL:
            faithfulness = faithfulness_score(results[row["setup"], row["id"], FAITHFULNESS])
        seconds = row["retrieval_seconds"] + row["generation_seconds"]
        scored.append(Scored(row["id"], row["language"], row["answerable"], row["found"], outcome, faithfulness, seconds))
    return scored


def load_scored() -> dict[str, list[Scored]]:
    """Read the 200 answers and their judgements."""
    results = {(row["setup"], row["id"], row["kind"]): row["result"] for row in load_answers(JUDGEMENTS_FILE)}
    return {setup: score_answers(load_answers(ANSWERS_DIR / f"{setup}.jsonl"), results) for setup in SETUPS}


def correct_values(rows: Sequence[Scored]) -> list[bool]:
    """Return True or False for each answerable question. A refusal is not correct."""
    return [row.outcome == "correct" for row in rows if row.answerable]


def faithful_values(rows: Sequence[Scored]) -> list[float]:
    """Return the faithfulness of each answer that has one."""
    return [row.faithfulness for row in rows if row.faithfulness is not None]


def paired_gaps(rows: Sequence[Scored], base: Sequence[Scored], kind: str) -> list[float]:
    """Return setup minus best for each question that has this score in both."""
    pairs = list(zip(rows, base, strict=True))
    if any(a.id != b.id for a, b in pairs):
        raise ValueError("The two setups have different questions")
    if kind == CORRECTNESS:
        return [(a.outcome == "correct") - (b.outcome == "correct") for a, b in pairs if a.answerable]
    return [a.faithfulness - b.faithfulness for a, b in pairs if a.faithfulness is not None and b.faithfulness is not None]


def median_estimate(values: Sequence[float]) -> Estimate:
    """Return the median with a 95% bootstrap interval. A few slow replies would distort a mean."""
    generator = random.Random(SEED)
    medians = [statistics.median(generator.choices(values, k=len(values))) for _ in range(RESAMPLES)]
    tail = (1 - CONFIDENCE) / 2
    return Estimate(statistics.median(values), percentile(medians, tail), percentile(medians, 1 - tail))


def perfect_low(number: int) -> float:
    """Return the lower end of the exact 95% interval when all of `number` cases succeeded.

    The bootstrap gives 1.000 to 1.000 then, because it can only draw successes again.
    """
    return ((1 - CONFIDENCE) / 2) ** (1 / number)


def share(values: Sequence[float]) -> str:
    """Return the count, the share and its interval, such as "38 of 40: 0.950 (0.875 to 1.000)"."""
    return f"{sum(values)} of {len(values)}: {show(bootstrap(values))}"


def faithfulness_title(compared: Sequence[Comparison]) -> str:
    """Return the column title. If agreement is weak, no faithfulness number is shown without the figures."""
    pairs = [item.pair for item in of_kind(compared, FAITHFULNESS)]
    kappa = cohens_kappa(pairs)
    if not is_weak(kappa):
        return "Faithfulness"
    number = "not defined" if kappa is None else f"{kappa:.3f}"
    same = sum(human == judge for human, judge in pairs)
    return f"Faithfulness (unconfirmed: owner and judge agree on {same} of {len(pairs)}, kappa {number})"


def results_table(scored: Mapping[str, Sequence[Scored]], faithful_title: str) -> str:
    """Return correctness and faithfulness of each setup."""
    body = []
    for setup, rows in scored.items():
        faithful = faithful_values(rows)
        answered = [row.outcome == "correct" for row in rows if row.answerable and row.found]
        faithful_cell = f"{show(bootstrap(faithful))}, {len(faithful)} answers" if faithful else "no passages"
        body.append([TITLES[setup], share(correct_values(rows)), share(answered), faithful_cell])
    return table(["Setup", "Correct, all answerable questions", "Correct, only answered questions", faithful_title], body)


def outcome_table(scored: Mapping[str, Sequence[Scored]]) -> str:
    """Return how many answers got each verdict."""
    counts = {setup: Counter(row.outcome for row in rows if row.answerable) for setup, rows in scored.items()}
    body = [[TITLES[setup], *(str(count[outcome]) for outcome in OUTCOMES)] for setup, count in counts.items()]
    return table(["Setup", "Correct", "Partly correct", "Incorrect", "Refused"], body)


def gap_rows(scored: Mapping[str, Sequence[Scored]]) -> list[tuple[str, Estimate, Estimate | None]]:
    """Return each other setup with its two differences from the best one."""
    lines = []
    for setup in scored:
        if setup != BEST:
            correct, faithful = (paired_gaps(scored[setup], scored[BEST], kind) for kind in (CORRECTNESS, FAITHFULNESS))
            lines.append((setup, bootstrap(correct), bootstrap(faithful) if faithful else None))
    return lines


def gap_table(lines: Sequence[tuple[str, Estimate, Estimate | None]], faithful_title: str) -> str:
    """Return the differences as a table."""
    body = [[TITLES[setup], show(correct, "+"), show(faithful, "+") if faithful else "no passages"] for setup, correct, faithful in lines]
    return table(["Setup minus best", "Correctness", faithful_title], body)


def clear_gaps(lines: Sequence[tuple[str, Estimate, Estimate | None]]) -> str:
    """Say for each setup whether the correctness difference can be told from chance."""
    words = []
    for setup, gap, _ in lines:
        verdict = "clearly better" if gap.low > 0 else "clearly worse" if gap.high < 0 else "no clear difference, because the interval includes 0"
        words.append(f"- **{TITLES[setup]}** compared with the best setup, correctness: {verdict}.")
    return "\n".join(words)


def language_table(scored: Mapping[str, Sequence[Scored]]) -> str:
    """Return correctness for each language of the question."""
    body = [
        [TITLES[setup], *(share(correct_values([row for row in rows if row.language == language])) for language in ("ar", "en"))]
        for setup, rows in scored.items()
    ]
    return table(["Setup", "Arabic questions", "English questions"], body)


def refusal_table(scored: Mapping[str, Sequence[Scored]]) -> str:
    """Return wrong refusals (lower is better) and correct refusals (higher is better)."""
    body = [
        [TITLES[setup], *(share([not row.found for row in rows if row.answerable == answerable]) for answerable in (True, False))]
        for setup, rows in scored.items()
    ]
    return table(["Setup", "Wrong refusals (lower is better)", "Correct refusals (higher is better)"], body)


def latency_table(scored: Mapping[str, Sequence[Scored]]) -> str:
    """Return the time per question for each setup."""
    body = []
    for setup, rows in scored.items():
        seconds = [row.seconds for row in rows]
        body.append([TITLES[setup], show(median_estimate(seconds)), f"{percentile(seconds, 0.95):.3f}"])
    return table(["Setup", "Median seconds", "95% of answers within, seconds"], body)


def agreement_table(compared: Sequence[Comparison]) -> str:
    """Return raw agreement and kappa for the two scores."""
    body = []
    for kind in (CORRECTNESS, FAITHFULNESS):
        pairs = [item.pair for item in of_kind(compared, kind)]
        kappa = cohens_kappa(pairs)
        cell = "not defined" if kappa is None else show(Estimate(kappa, *kappa_interval(pairs)))
        same = share([human == judge for human, judge in pairs])
        body.append([kind.capitalize(), same, f"{chance_agreement(pairs):.3f}", cell, "**weak**" if is_weak(kappa) else "not weak"])
    return table(["Score", "Raw agreement", "Expected by chance", "Cohen's kappa", f"Below {WEAK_BELOW:.2f}?"], body)


def verdict_on_judge(compared: Sequence[Comparison], kind: str) -> str:
    """State plainly whether the agreement is weak."""
    pairs = [item.pair for item in of_kind(compared, kind)]
    kappa = cohens_kappa(pairs)
    number = "Kappa cannot be calculated" if kappa is None else f"Kappa is {kappa:.3f}"
    if is_weak(kappa):
        return f"**Agreement on {kind} is weak.** {number}, and the cutoff is {WEAK_BELOW:.2f}. The labels do not support trusting these scores."
    return f"**Agreement on {kind} is not weak.** {number}, and the cutoff is {WEAK_BELOW:.2f}."


def counts_table(compared: Sequence[Comparison], kind: str) -> str:
    """Return how often each pair of labels occurs."""
    counts = Counter(item.pair for item in of_kind(compared, kind))
    body = [[f"Owner: {human}", *(str(counts[human, judge]) for judge in LABELS[kind])] for human in LABELS[kind]]
    return table(["", *(f"Judge: {judge}" for judge in LABELS[kind])], body)


def judge_reasons(item: Comparison) -> str:
    """Return the reasons that the judge gave, on one line."""
    if item.kind == CORRECTNESS:
        return " ".join(item.result["reason"].split())
    return " / ".join(" ".join(claim["reason"].split()) for claim in item.result["claims"])


def disagreement_list(compared: Sequence[Comparison], labels: Mapping[str, Mapping[str, str]], kind: str) -> str:
    """Return every answer that got two different labels, with the judge's reasons."""
    blocks = []
    for item in of_kind(compared, kind):
        if item.human == item.judge:
            continue
        saved = labels[item.label_id]
        blocks.append(
            f"**{item.label_id}** ({item.question_id}, {TITLES[item.setup]}). Owner: `{item.human}`. Judge: `{item.judge}`.\n\n"
            f"- Question: {saved['question']}\n"
            f"- Answer: {' '.join(saved['answer'].split())}\n"
            f"- Judge's reasons: {judge_reasons(item)}\n"
            f"- Agent's reading: {READINGS.get(item.label_id, 'none written.')}"
        )
    return "\n\n".join(blocks) or "None."


def make_report(scored: Mapping[str, Sequence[Scored]], compared: Sequence[Comparison], labels: Sequence[Mapping[str, str]]) -> str:
    """Return the whole report as Markdown."""
    by_label = {row["label_id"]: row for row in labels}
    correctness, faithfulness = (of_kind(compared, kind) for kind in (CORRECTNESS, FAITHFULNESS))
    not_correct = sum(item.human != "correct" for item in correctness)
    gaps = gap_rows(scored)
    faithful_title = faithfulness_title(compared)
    parts = [
        "# Answer results",
        "Written by `python -m src.answer_report` from the files in `results/` and `eval/`. Do not edit.",
        "Four setups answered the same 50 test questions with `gemini-3.5-flash-lite`. The documents answer 40 of them. "
        "`openai/gpt-oss-120b` judged the answers, and the owner labelled 30 of them without seeing its scores.",
        "## Can the judge be trusted?",
        agreement_table(compared),
        f"- {verdict_on_judge(compared, CORRECTNESS)} But only {not_correct} of the {len(correctness)} answers are not `correct` "
        "by the owner's label, so this says little about how well the judge finds mistakes.\n"
        f"- {verdict_on_judge(compared, FAITHFULNESS)} Read the faithfulness columns below as unconfirmed.",
        "Details and every disagreement are at the end.",
        "## Correctness and faithfulness",
        results_table(scored, faithful_title),
        "- **Correct:** the share of answers that the judge calls `correct`. In the first column a refusal counts as not correct.\n"
        "- **Faithfulness:** the mean share of claims in an answer that the passages support. Refusals are left out.\n"
        "- **In brackets:** the 95% interval, from drawing the questions again at random (bootstrap).",
        "The verdicts on the 40 answerable questions:",
        outcome_table(scored),
        "### Compared with the best setup",
        "Question by question. For faithfulness, only questions that both setups answered count.",
        gap_table(gaps, faithful_title),
        clear_gaps(gaps),
        "### By language of the question",
        language_table(scored),
        "The two groups are small and have different questions, so a gap between the languages may come from the questions.",
        "## Refusals",
        "A wrong refusal is a \"not found\" reply to one of the 40 questions that the documents answer. A correct refusal is "
        "the same reply to one of the 10 that they do not. Code counts both, so the judge does not matter here.",
        refusal_table(scored),
        "## Latency",
        "Search and generation together, for all 50 questions, on our machine with a hosted LLM.",
        latency_table(scored),
        "The setups ran one after the other, so a slow moment of the LLM service can change one of them. Small differences "
        "do not show that a setup is faster.",
        "## The judge and the owner in detail",
        "The rule was approved by the owner before the comparison. The two correctness scores use the same words. For "
        "faithfulness, the judge's share of supported claims becomes `supported` (all), `not_supported` (none) or `partly` "
        f"(between). The {len(correctness) - len(faithfulness)} labelled answers without passages have no faithfulness. "
        "Kappa is the agreement beyond chance: 1 is perfect and 0 is no better than chance. The labels were not changed.",
        f"### Correctness: {len(correctness)} answers",
        counts_table(compared, CORRECTNESS),
        "Disagreements:",
        disagreement_list(compared, by_label, CORRECTNESS),
        f"### Faithfulness: {len(faithfulness)} answers",
        counts_table(compared, FAITHFULNESS),
        "Disagreements. **The agent's reading** is by the coding agent that wrote this report, after it saw both labels. It is "
        "not a third independent label, and it changes no score.",
        disagreement_list(compared, by_label, FAITHFULNESS),
        "## What these numbers do not show",
        "- **That faithfulness is measured well.** The owner and the judge do not agree enough, and this check cannot say who is "
        "right. There is no second person to label the answers, so the scores stay unconfirmed.\n"
        f"- **That an interval of 1.000 to 1.000 is certain.** The bootstrap can only draw the same successes again. The exact "
        f"95% interval starts at {perfect_low(30):.3f} for 30 of 30, and at {perfect_low(10):.3f} for 10 of 10.\n"
        "- **How the setups do on unseen questions.** The same questions were used to choose the search setup.\n"
        "- **How they do for real students.** The questions were drafted with AI help and reviewed by the owner, and some use "
        "the words of the documents, so the scores may be too good.\n"
        "- **How the judge does on all answers.** The 30 labelled answers have more from the two weak setups than a fair draw "
        "would, and one person labelled them.\n"
        "- **What a second run would give.** Each answer was written once and judged once.",
    ]
    return "\n\n".join(parts) + "\n"


def load_report() -> str:
    """Make the report from the saved files."""
    return make_report(load_scored(), load_comparisons(), read_labels(LABELS_FILE))


def main() -> int:
    """Save the report and print it."""
    sys.stdout.reconfigure(encoding="utf-8")
    report = load_report()
    (DOCS_DIR / REPORT).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
