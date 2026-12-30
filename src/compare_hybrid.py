"""Compare both versions of hybrid search with the same setup without BM25, question by question.

It reads the files that src.evaluate saved, and writes results/hybrid.md. No model is needed.

Usage: python -m src.compare_hybrid
       python -m src.compare_hybrid --questions new   only dense and the frozen fix, on the new questions
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from src.evaluate import PAIRS, QUESTION_SETS, load_questions
from src.experiment_a import GROUPS, METRICS, read_csv, score_table, show, table
from src.metrics import bootstrap

DENSE = "bge_m3_256"
HYBRID = "bge_m3_256_hybrid"
TUNED = "bge_m3_256_hybrid_tuned"
TITLES = {
    DENSE: "Dense",
    HYBRID: "Hybrid, as first built",
    TUNED: "Hybrid with the fix (TUNED after seeing the failures)",
}
TUNED_WARNING = (
    "**The third setup was tuned after seeing the failures.** Its word rules were chosen because of what went "
    "wrong on these same questions, so its scores here are too good to trust. Only new questions can test it fairly."
)
REPORT = "hybrid.md"

Line = dict[str, str]  # the saved scores of one question
Pair = tuple[Line, Line]  # the same question with dense search, then with the changed search


def load_pairs(folder: Path, name: str = HYBRID) -> list[Pair]:
    """Return both lines of each question. Both setups must have the same questions."""
    dense, hybrid = (read_csv(folder / "per_question" / f"{setup}.csv") for setup in (DENSE, name))
    if [line["id"] for line in dense] != [line["id"] for line in hybrid]:
        raise ValueError("The two setups were not scored on the same questions. Run src.evaluate again for both.")
    return list(zip(dense, hybrid))


def rank(line: Line) -> str:
    """Return the rank at which the evidence was found, which is 1 / reciprocal rank."""
    reciprocal = float(line["reciprocal_rank"])
    return str(round(1 / reciprocal)) if reciprocal else "not found"


def gain(pair: Pair, column: str = "reciprocal_rank") -> float:
    """Return how much the changed search adds to one score of one question."""
    dense, hybrid = pair
    return float(hybrid[column]) - float(dense[column])


def gap_table(pairs: Sequence[Pair]) -> str:
    """Return hybrid minus dense for each group of questions and each score."""
    rows = []
    for group, title in GROUPS.items():
        members = [pair for pair in pairs if group in ("all", pair[0]["pair"])]
        gaps = [bootstrap([gain(pair, metric.question_column) for pair in members]) for metric in METRICS]
        rows.append([f"{title} ({len(members)})", *(show(gap, "+") for gap in gaps)])
    return table(["Questions", *(metric.title for metric in METRICS)], rows)


def question_table(pairs: Sequence[Pair], texts: dict[str, str], changed: str) -> str:
    """Return one line per question: where its evidence was, and where it is now."""
    if not pairs:
        return "None."

    def change(pair: Pair, column: str) -> str:
        return {1: "gained", 0: "same", -1: "lost"}[round(gain(pair, column))]

    rows = []
    for pair in pairs:
        dense, hybrid = pair
        hits = [change(pair, "hit_1500"), change(pair, "hit_at_5")]
        rows.append([dense["id"], dense["pair"], rank(dense), rank(hybrid), *hits, texts[dense["id"]]])
    header = ["Question", "Pair", "Rank, dense", f"Rank, {changed}", "Hit at 1,500 tokens", "Hit@5", "Text"]
    return table(header, rows)


def compare_with_dense(title: str, pairs: Sequence[Pair], texts: dict[str, str], changed: str = "hybrid") -> list[str]:
    """Return the part of a report about one change to dense search, named by changed."""
    improved = sorted((pair for pair in pairs if gain(pair) > 0), key=gain, reverse=True)
    worse = sorted((pair for pair in pairs if gain(pair) < 0), key=gain)
    counts = []
    for pair_name in PAIRS.values():
        better, lower, total = (sum(pair[0]["pair"] == pair_name for pair in some) for some in (improved, worse, pairs))
        counts.append(f"- {pair_name}: {better} improved, {lower} got worse, {total - better - lower} stayed the same")
    return [
        f"## {title}, minus dense",
        gap_table(pairs),
        "\n".join(counts),
        f"### Improved ({len(improved)})",
        question_table(improved, texts, changed),
        f"### Got worse ({len(worse)})",
        question_table(worse, texts, changed),
    ]


def make_report(folder: Path, texts: dict[str, str]) -> str:
    """Return the whole comparison as Markdown."""
    summary = {row["config"]: row for row in read_csv(folder / "retrieval.csv")}
    missing = [name for name in TITLES if name not in summary]
    if missing:
        raise ValueError(f"No results for {missing}. Run src.evaluate with these configs first.")
    rows = {title: summary[name] for name, title in TITLES.items()}

    parts = [
        "# Hybrid search: dense, and dense with BM25 and RRF",
        "Written by `python -m src.compare_hybrid`. Do not edit.",
        TUNED_WARNING,
        "Do not compare the times: the setups were not run close together.",
        "The configs are " + ", ".join(f"`{name}`" for name in TITLES) + ", in the order of the tables.",
    ]
    for group, title in GROUPS.items():
        parts += [f"## {title} ({summary[DENSE][f'{group}_questions']})", score_table(rows, group)]
    parts += [
        "## How to read the comparisons",
        "Gaps are taken per question, with a 95% interval. If the interval includes 0, the gap may be chance. "
        "A question improved if its evidence is found at a better rank, and got worse if the rank is worse. "
        "The biggest change in 1 / rank is first.",
    ]
    for name in (HYBRID, TUNED):
        parts += compare_with_dense(TITLES[name], load_pairs(folder, name), texts)
    return "\n\n".join(parts) + "\n"


def make_new_report(folder: Path, texts: dict[str, str]) -> str:
    """Return dense against the frozen fix, on questions written after the freeze."""
    summary = {row["config"]: row for row in read_csv(folder / "retrieval.csv")}
    titles = {DENSE: "Dense", TUNED: "Hybrid with the fix (frozen)"}
    rows = {title: summary[name] for name, title in titles.items()}
    parts = [
        "# New questions: dense, and the frozen hybrid search",
        "Written by `python -m src.compare_hybrid --questions new`. Do not edit.",
        "These questions were added after the configs were frozen, so no choice was made with them. "
        "Do not compare these scores with those of the 40 old questions: the questions are different.",
    ]
    for group, title in GROUPS.items():
        parts += [f"## {title} ({summary[DENSE][f'{group}_questions']})", score_table(rows, group)]
    parts.append("Gaps below are taken per question, with a 95% interval. If the interval includes 0, the gap may be chance.")
    parts += compare_with_dense(titles[TUNED], load_pairs(folder, TUNED), texts)
    return "\n\n".join(parts) + "\n"


def main() -> int:
    """Print the report and save it."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Compare hybrid search with dense search")
    parser.add_argument("--questions", choices=QUESTION_SETS, default="test")
    name = parser.parse_args().questions
    questions_file, folder = QUESTION_SETS[name]
    texts = {question.id: question.question for question in load_questions(questions_file)}
    report = (make_new_report if name == "new" else make_report)(folder, texts)
    (folder / REPORT).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
