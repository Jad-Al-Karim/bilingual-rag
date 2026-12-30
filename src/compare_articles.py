"""Compare splitting by article with splitting by sentence, and apply the rule set before the run.

It reads the files that src.evaluate saved, and writes results/article.md. The rule is in
docs/progress.md (S14). No model is needed.

Usage: python -m src.compare_articles
"""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.compare_hybrid import DENSE, Pair, compare_with_dense, gain, load_pairs
from src.evaluate import QUESTION_SETS, RESULTS_DIR, load_questions
from src.experiment_a import GROUPS, paired_gap, read_csv, score_table, show, table
from src.metrics import bootstrap

ARTICLE = "bge_m3_256_article"
SMALL = "bge_m3_128"  # only scored on the old questions
REPORT = "article.md"
SET_TITLES = {"test": "The 40 old questions", "new": "The 20 new questions"}

Check = tuple[str, str, bool]  # what the rule asks for, what was measured, and if it is true


def apply_rule(old: Sequence[Pair], new: Sequence[Pair]) -> list[Check]:
    """Return the three checks. Article splitting is kept only if all of them are true."""
    old_mrr, new_mrr = (bootstrap([gain(pair) for pair in pairs]) for pairs in (old, new))
    hit_changes = {
        f"{name} {title}": sum(gain(pair, column) for pair in pairs)
        for name, pairs in (("old", old), ("new", new))
        for column, title in (("hit_1500", "hit@1,500"), ("hit_at_5", "hit@5"))
    }
    return [
        ("Old questions: the whole interval of the MRR difference is above 0", show(old_mrr, "+"), old_mrr.low > 0),
        ("New questions: the mean MRR difference is above 0", show(new_mrr, "+"), new_mrr.mean > 0),
        (
            "No hit-rate is lower than with splitting by sentence, in either set",
            "questions gained or lost: " + ", ".join(f"{name} {change:+.0f}" for name, change in hit_changes.items()),
            min(hit_changes.values()) >= 0,
        ),
    ]


def small_chunk_gap(folder: Path) -> str:
    """Return the MRR of article splitting minus 128-token sentence splitting.

    Article chunks are small, so a gain could come from size alone. This is not in the rule.
    """
    article, small = (read_csv(folder / "per_question" / f"{name}.csv") for name in (ARTICLE, SMALL))
    if [line["id"] for line in article] != [line["id"] for line in small]:
        raise ValueError("The two setups were not scored on the same questions. Run src.evaluate again for both.")
    scores = [[float(line["reciprocal_rank"]) for line in lines] for lines in (article, small)]
    return show(paired_gap(*scores), "+")


def make_report(folders: Mapping[str, Path], texts: Mapping[str, dict[str, str]]) -> str:
    """Return the comparison as Markdown, with separate tables for the two sets."""
    pairs = {name: load_pairs(folder, ARTICLE) for name, folder in folders.items()}
    checks = apply_rule(pairs["test"], pairs["new"])
    keep = all(passed for _, _, passed in checks)
    parts = [
        "# Splitting by article, compared with splitting by sentence",
        "Written by `python -m src.compare_articles`. Do not edit.",
        "Both setups use dense search with BGE-M3 and at most 256 tokens. Where a table says \"dense\", it means "
        "the setup that splits by sentence. The settings and the rule were fixed in `docs/progress.md` before any "
        "run, but all questions had been used in earlier experiments, so neither set is completely fair.",
        "## Decision",
        f"**{'Keep' if keep else 'Do not keep'} splitting by article.** The rule needs all three to be true.",
        table(["Rule", "Measured", "True?"], [[rule, measured, "yes" if passed else "**no**"] for rule, measured, passed in checks]),
        "## Is it only the smaller size?",
        "Article chunks are smaller, so the setup with 128 tokens is shown beside them for the old questions. "
        f"MRR by article minus MRR at 128 tokens: {small_chunk_gap(folders['test'])}. This is not part of the rule.",
        "Do not compare the times: the setups were not run close together.",
    ]
    for name, title in SET_TITLES.items():
        summary = {row["config"]: row for row in read_csv(folders[name] / "retrieval.csv")}
        rows = {"By sentence, 256": summary[DENSE], "By article, 256": summary[ARTICLE]}
        if SMALL in summary:
            rows["By sentence, 128"] = summary[SMALL]
        parts.append(f"# {title}")
        for group, group_title in GROUPS.items():
            parts += [f"## {group_title} ({summary[DENSE][f'{group}_questions']})", score_table(rows, group)]
        parts.append("Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.")
        parts += compare_with_dense("By article", pairs[name], texts[name], "by article")
    return "\n\n".join(parts) + "\n"


def load_report() -> str:
    """Make the report from the saved files."""
    folders = {name: folder for name, (_, folder) in QUESTION_SETS.items()}
    texts = {name: {q.id: q.question for q in load_questions(path)} for name, (path, _) in QUESTION_SETS.items()}
    return make_report(folders, texts)


def main() -> int:
    """Print the report and save it."""
    sys.stdout.reconfigure(encoding="utf-8")
    report = load_report()
    (RESULTS_DIR / REPORT).write_text(report, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
