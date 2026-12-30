"""Compare dense search with and without the reranker, and apply the rule set before the run.

It reads the files that src.evaluate and src.time_rerank saved, and writes results/rerank.md.
The rule is in docs/progress.md (S13). No model is needed.

Usage: python -m src.compare_rerank
"""

import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.compare_hybrid import DENSE, Pair, compare_with_dense, gain, load_pairs
from src.evaluate import QUESTION_SETS, RESULTS_DIR, load_questions
from src.experiment_a import GROUPS, read_csv, score_table, show, table
from src.metrics import bootstrap, percentile
from src.time_rerank import PASSES, TIMES_FILE

RERANKED = "bge_m3_256_rerank"
REPORT = "rerank.md"
SET_TITLES = {"test": "The 40 old questions", "new": "The 20 new questions"}
MAX_MEDIAN_SECONDS = 1.0

Check = tuple[str, str, bool]  # what the rule asks for, what was measured, and if it is true


def apply_rule(old: Sequence[Pair], new: Sequence[Pair], rerank_seconds: Sequence[float]) -> list[Check]:
    """Return the four checks. The reranker is kept only if all of them are true."""
    old_mrr, new_mrr = (bootstrap([gain(pair) for pair in pairs]) for pairs in (old, new))
    hit_changes = {
        f"{name} {title}": sum(gain(pair, column) for pair in pairs)
        for name, pairs in (("old", old), ("new", new))
        for column, title in (("hit_1500", "hit@1,500"), ("hit_at_5", "hit@5"))
    }
    median = statistics.median(rerank_seconds)
    return [
        ("Old questions: the whole interval of the MRR difference is above 0", show(old_mrr, "+"), old_mrr.low > 0),
        ("New questions: the mean MRR difference is above 0", show(new_mrr, "+"), new_mrr.mean > 0),
        (
            "No hit-rate is lower than with dense search, in either set",
            "questions gained or lost: " + ", ".join(f"{name} {change:+.0f}" for name, change in hit_changes.items()),
            min(hit_changes.values()) >= 0,
        ),
        (f"The median reranking time is at most {MAX_MEDIAN_SECONDS:.1f} s", f"{median:.3f} s", median <= MAX_MEDIAN_SECONDS),
    ]


def time_table(times: Sequence[Mapping[str, str]]) -> str:
    """Return the time per question of both steps, for each set and for all."""
    rows = []
    for name, title in [*SET_TITLES.items(), ("all", "All 60")]:
        lines = [line for line in times if name in ("all", line["set"])]
        cells = []
        for column in ("search_seconds", "rerank_seconds"):
            seconds = [float(line[column]) for line in lines]
            cells += [f"{statistics.median(seconds):.3f} s", f"{percentile(seconds, 0.95):.3f} s"]
        rows.append([title, *cells])
    return table(["Questions", "Dense search, median", "95% within", "Reranking (added), median", "95% within"], rows)


def make_report(folders: Mapping[str, Path], texts: Mapping[str, dict[str, str]], times: Sequence[Mapping[str, str]]) -> str:
    """Return the comparison as Markdown, with separate tables for the two sets."""
    pairs = {name: load_pairs(folder, RERANKED) for name, folder in folders.items()}
    checks = apply_rule(pairs["test"], pairs["new"], [float(line["rerank_seconds"]) for line in times])
    keep = all(passed for _, _, passed in checks)
    parts = [
        "# Reranker: dense search, with and without bge-reranker-v2-m3",
        "Written by `python -m src.compare_rerank`. Do not edit.",
        "The settings and the rule were fixed in `docs/progress.md` before any run. The dense ranks of all questions "
        "were known then, so neither set is completely fair for the choice of 20 candidates.",
        "## Decision",
        f"**{'Keep' if keep else 'Do not keep'} the reranker.** The rule needs all four to be true.",
        table(["Rule", "Measured", "True?"], [[rule, measured, "yes" if passed else "**no**"] for rule, measured, passed in checks]),
        "## Time per question on this machine",
        f"Every question was timed {PASSES} times, after a warm-up and without loading the models. "
        "Use only this table for time: the times in the tables below are from separate runs.",
        time_table(times),
    ]
    for name, title in SET_TITLES.items():
        summary = {row["config"]: row for row in read_csv(folders[name] / "retrieval.csv")}
        rows = {"Dense": summary[DENSE], "Dense, reranked": summary[RERANKED]}
        parts.append(f"# {title}")
        for group, group_title in GROUPS.items():
            parts += [f"## {group_title} ({summary[DENSE][f'{group}_questions']})", score_table(rows, group)]
        parts.append("Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.")
        parts += compare_with_dense("Dense, reranked", pairs[name], texts[name], "reranked")
    return "\n\n".join(parts) + "\n"


def load_report() -> str:
    """Make the report from the saved files."""
    folders = {name: folder for name, (_, folder) in QUESTION_SETS.items()}
    texts = {name: {q.id: q.question for q in load_questions(path)} for name, (path, _) in QUESTION_SETS.items()}
    return make_report(folders, texts, read_csv(RESULTS_DIR / TIMES_FILE))


def main() -> int:
    """Print the report and save it."""
    sys.stdout.reconfigure(encoding="utf-8")
    report = load_report()
    (RESULTS_DIR / REPORT).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
