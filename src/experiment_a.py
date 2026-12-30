"""Compare the 9 setups of experiment A: 3 embedding models x 3 chunk sizes.

It reads the files that src.evaluate saved, and writes results/experiment_a.md.
Every setup must be indexed and evaluated first. Nothing here needs a model.

Usage: python -m src.experiment_a
"""

import csv
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.evaluate import PAIRS, RESULTS_DIR
from src.metrics import Estimate, bootstrap

SETUPS = [f"{model}_{size}" for model in ("bge_m3", "e5_large", "qwen3_0_6b") for size in (128, 256, 480)]
REPORT = "experiment_a.md"
TIME_WARNING = (
    "Do not rank the setups by time. The same setup (bge_m3_256) had a median of 0.097 s in one run "
    "and 0.030 s in the next, which is more than most of the gaps below."
)


@dataclass(frozen=True)
class Metric:
    """One quality score, with its column name in both kinds of results file."""

    title: str
    summary_column: str
    question_column: str


METRICS = [
    Metric("Hit-rate at 1,500 tokens", "hit_rate_1500", "hit_1500"),
    Metric("Hit-rate@5", "hit_rate_at_5", "hit_at_5"),
    Metric("MRR", "mrr", "reciprocal_rank"),
]
GROUPS = {"all": "All questions", PAIRS["ar"]: "Arabic question, Arabic text", PAIRS["en"]: "English question, Arabic text"}

Scores = Mapping[str, Sequence[float]]  # setup -> one score per question, in the same order


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a results file as one dictionary per line."""
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_rows(folder: Path) -> dict[str, dict[str, str]]:
    """Return the results row of each setup. A missing setup is an error."""
    rows = {row["config"]: row for row in read_csv(folder / "retrieval.csv")}
    missing = [name for name in SETUPS if name not in rows]
    if missing:
        raise ValueError(f"No results for {missing}. Run src.index and src.evaluate with these configs first.")
    return {name: rows[name] for name in SETUPS}


def load_questions(folder: Path) -> dict[str, list[dict[str, str]]]:
    """Return the lines per question of each setup, which must be the same questions in the same order."""
    lines = {name: read_csv(folder / "per_question" / f"{name}.csv") for name in SETUPS}
    if len({tuple(line["id"] for line in setup) for setup in lines.values()}) != 1:
        raise ValueError("The setups were not scored on the same questions. Run src.evaluate again for all of them.")
    return lines


def paired_gap(first: Sequence[float], second: Sequence[float]) -> Estimate:
    """Return the mean of first minus second, with its 95% interval.

    Both setups answered the same questions, so the difference is taken per question. Hard
    questions are hard for both, and this removes that shared part of the uncertainty.
    """
    return bootstrap([a - b for a, b in zip(first, second, strict=True)])


def find_leader(scores: Scores) -> str:
    """Return the setup with the highest mean. With a tie it is the first one."""
    return max(scores, key=lambda name: sum(scores[name]) / len(scores[name]))


def gaps_to_leader(scores: Scores) -> dict[str, Estimate]:
    """Return how far each other setup is behind the leader."""
    leader = find_leader(scores)
    return {name: paired_gap(scores[leader], values) for name, values in scores.items() if name != leader}


def conclude(scores: Scores) -> str:
    """Name a winner only if its whole interval is above 0 against every other setup."""
    leader = find_leader(scores)
    unclear = [name for name, gap in gaps_to_leader(scores).items() if gap.low <= 0]
    if not unclear:
        return f"Clear winner: {leader}."
    return f"No winner. {leader} has the highest score (or shares it), but is not clearly better than: {', '.join(unclear)}."


def show(estimate: Estimate, sign: str = "") -> str:
    """Return an estimate as "0.975 (0.925 to 1.000)"."""
    return f"{estimate.mean:{sign}.3f} ({estimate.low:{sign}.3f} to {estimate.high:{sign}.3f})"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Return a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def score_table(rows: Mapping[str, Mapping[str, str]], group: str) -> str:
    """Return the 9 rows for one group of questions."""

    def cell(row: Mapping[str, str], metric: Metric) -> str:
        column = f"{group}_{metric.summary_column}"
        return show(Estimate(*(float(row[column + end]) for end in ("", "_low", "_high"))))

    body = [
        [name, *(cell(row, metric) for metric in METRICS), f"{float(row['median_seconds']):.3f} s"]
        for name, row in rows.items()
    ]
    return table(["Setup", *(metric.title for metric in METRICS), "Median time (all questions)"], body)


def make_report(folder: Path) -> str:
    """Return the whole comparison as Markdown."""
    rows, lines = load_rows(folder), load_questions(folder)
    parts = ["# Experiment A: 3 embedding models x 3 chunk sizes", "Written by `python -m src.experiment_a`. Do not edit.", TIME_WARNING]
    for group, title in GROUPS.items():
        parts += [f"## {title} ({rows[SETUPS[0]][f'{group}_questions']})", score_table(rows, group)]

    parts += [
        "## Is the best setup clearly better?",
        "Each line is the score of the best setup minus the score of another, question by question, with a 95% "
        "interval. If the interval includes 0, the gap may be chance. With this many comparisons, "
        "a few intervals can miss 0 by chance alone.",
    ]
    for metric in METRICS:
        scores = {name: [float(line[metric.question_column]) for line in setup] for name, setup in lines.items()}
        gaps = [[name, show(gap, "+")] for name, gap in gaps_to_leader(scores).items()]
        parts += [f"### {metric.title}", conclude(scores), table(["Compared with", f"{find_leader(scores)} is ahead by"], gaps)]
    return "\n\n".join(parts) + "\n"


def main() -> int:
    """Print the report and save it."""
    sys.stdout.reconfigure(encoding="utf-8")
    report = make_report(RESULTS_DIR)
    (RESULTS_DIR / REPORT).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
