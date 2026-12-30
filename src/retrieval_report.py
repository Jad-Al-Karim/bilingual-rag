"""Write docs/retrieval-results.md: every retrieval experiment, and the setup we recommend.

All numbers come from the files that src.evaluate and src.time_rerank saved, so the report cannot
say something the results do not. No model is needed.

Usage: python -m src.retrieval_report
"""

import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.compare_hybrid import DENSE, HYBRID, TUNED, gain, load_pairs
from src.compare_articles import ARTICLE
from src.compare_rerank import RERANKED
from src.evaluate import QUESTION_SETS, RESULTS_DIR
from src.experiment_a import GROUPS, METRICS, SETUPS, read_csv, show, table
from src.metrics import Estimate, bootstrap
from src.time_rerank import TIMES_FILE

DOCS_DIR = RESULTS_DIR.parent / "docs"
REPORT = "retrieval-results.md"
CHART = "retrieval-chart.svg"
MODELS = {"bge_m3": "BGE-M3", "e5_large": "E5-large", "qwen3_0_6b": "Qwen3-0.6B"}
CHANGES = {
    HYBRID: "Hybrid search, first version",
    TUNED: "Hybrid search with the fix",
    RERANKED: "Reranker",
    ARTICLE: "Splitting by article",
}
SETS = {"test": "old", "new": "new"}

SEEN = (
    "**These are not scores on unseen questions.** Every question scored in this report, the 40 old ones and the 20 "
    "new ones, was used in making the choices below. The new questions were unseen only when they first tested "
    "hybrid search. After that they were also used to judge the reranker and splitting by article. The setup may "
    "do worse on questions from real students."
)


@dataclass(frozen=True)
class Gap:
    """How much one setup scores above the recommended one, on one set of questions."""

    config: str
    question_set: str  # "old" or "new"
    scores: list[Estimate]  # in the order of METRICS


def setup_title(config: str) -> str:
    """Return a name such as "BGE-M3, 256 tokens" for the reader."""
    if config in CHANGES:
        return CHANGES[config]
    model, size = config.rsplit("_", 1)
    return f"{MODELS[model]}, {size} tokens"


def load_gaps(folders: Mapping[str, Path]) -> list[Gap]:
    """Compare every saved setup with the recommended one, question by question."""
    gaps = []
    for name, folder in folders.items():
        saved = [row["config"] for row in read_csv(folder / "retrieval.csv")]
        for config in [*SETUPS, *CHANGES]:
            if config == DENSE or config not in saved:
                continue
            pairs = load_pairs(folder, config)
            scores = [bootstrap([gain(pair, metric.question_column) for pair in pairs]) for metric in METRICS]
            gaps.append(Gap(config, SETS[name], scores))
    return gaps


def score_cells(row: Mapping[str, str], group: str) -> list[str]:
    """Return the three saved scores of one setup, each with its interval."""
    return [
        show(Estimate(*(float(row[f"{group}_{metric.summary_column}{end}"]) for end in ("", "_low", "_high"))))
        for metric in METRICS
    ]


def scores_table(rows: Mapping[str, Mapping[str, str]], configs: Sequence[str], group: str) -> str:
    """Return one line per setup for one group of questions."""
    body = [[setup_title(config), *score_cells(rows[config], group)] for config in configs if config in rows]
    return table(["Setup", *(metric.title for metric in METRICS)], body)


def gap_table(gaps: Sequence[Gap]) -> str:
    """Return one line per setup and set of questions, minus the recommended setup."""
    body = [[setup_title(gap.config), gap.question_set, *(show(score, "+") for score in gap.scores)] for gap in gaps]
    return table(["Setup", "Questions", *(metric.title for metric in METRICS)], body)


def clear_gaps(gaps: Sequence[Gap]) -> str:
    """List every difference whose whole interval is on one side of 0."""
    lines = []
    for number, metric in enumerate(METRICS):
        for word, is_clear in (("better", lambda score: score.low > 0), ("worse", lambda score: score.high < 0)):
            names = [f"{setup_title(gap.config)} ({gap.question_set})" for gap in gaps if is_clear(gap.scores[number])]
            lines.append(f"- {metric.title}, {word} than the recommended setup: {'; '.join(names) or 'none'}.")
    return "\n".join(lines)


def make_chart(gaps: Sequence[Gap]) -> str:
    """Draw the MRR differences with their intervals as an SVG, on a white background."""
    left, right, top, step = 250, 820, 92, 26
    low, high = -0.3, 0.3
    colors = {"old": "#257de0", "new": "#f47230"}
    bottom = top + step * len(gaps)

    def x(value: float) -> float:
        return left + (value - low) / (high - low) * (right - left)

    def text(px: float, py: float, words: str, extra: str = "") -> str:
        return f'<text x="{px:.1f}" y="{py:.1f}" {extra}>{words}</text>'

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {bottom + 60}" width="860" height="{bottom + 60}" '
        'font-family="system-ui, sans-serif" font-size="13" fill="#191919" role="img">',
        "<title>MRR of each setup minus the recommended setup, with 95% intervals</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(16, 26, "MRR compared with the recommended setup", 'font-size="16" font-weight="600"'),
        text(16, 46, "BGE-M3, 256 tokens, dense search, split by sentence. If a line crosses 0, the gap may be chance.", 'fill="#666666"'),
    ]
    for px, (name, words) in zip((left, left + 150), (("old", "40 old questions"), ("new", "20 new questions"))):
        parts += [f'<circle cx="{px}" cy="68" r="5" fill="{colors[name]}"/>', text(px + 11, 72, words)]
    for tick in (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3):
        color = "#666666" if tick == 0 else "#e2e2e2"
        parts.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top}" y2="{bottom}" stroke="{color}"/>')
        parts.append(text(x(tick), bottom + 18, f"{tick:+.1f}" if tick else "0", 'text-anchor="middle" fill="#666666"'))
    parts.append(text(x(low), bottom + 42, "← worse", 'fill="#666666"'))
    parts.append(text(x(high), bottom + 42, "better →", 'text-anchor="end" fill="#666666"'))
    for number, gap in enumerate(gaps):
        y, score, color = top + step * (number + 0.5), gap.scores[-1], colors[gap.question_set]
        parts += [
            text(left - 14, y + 4, setup_title(gap.config), 'text-anchor="end"'),
            f'<line x1="{x(score.low):.1f}" x2="{x(score.high):.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>',
            f'<circle cx="{x(score.mean):.1f}" cy="{y}" r="5" fill="{color}" stroke="#ffffff" stroke-width="2"/>',
        ]
    return "\n".join([*parts, "</svg>"]) + "\n"


def make_report(folders: Mapping[str, Path], times: Sequence[Mapping[str, str]]) -> str:
    """Return the whole report as Markdown."""
    rows = {name: {row["config"]: row for row in read_csv(folder / "retrieval.csv")} for name, folder in folders.items()}
    gaps = load_gaps(folders)
    model_gaps = [gap for gap in gaps if gap.config in SETUPS]
    change_gaps = [gap for gap in gaps if gap.config in CHANGES]
    rerank_seconds = statistics.median(float(line["rerank_seconds"]) for line in times)
    chosen = [
        [f"{SETS[name]}: {title}", rows[name][DENSE][f"{group}_questions"], *score_cells(rows[name][DENSE], group)]
        for name in folders
        for group, title in GROUPS.items()
    ]
    header = [metric.title for metric in METRICS]
    parts = [
        "# Retrieval results",
        "Written by `python -m src.retrieval_report` from the files in `results/`. Do not edit.",
        "## Recommended setup",
        "**Dense search with BGE-M3, chunks of at most 256 tokens, split by sentence.** It is saved as "
        "`configs/best.yaml`. No BM25, no reranker, no splitting by article.",
        table(["Questions", "Number", *header], chosen),
        SEEN,
        "It is a working choice, not a proven winner. The first experiment found no clear winner, and the owner chose "
        "this setup. Each later change was compared with it, and none was kept.",
        "## How to read the numbers",
        "- **Hit-rate at 1,500 tokens:** how often the best chunks that fit in 1,500 tokens hold at least 80% of the evidence.\n"
        "- **Hit-rate@5:** the same for the best 5 chunks. Small chunks have a disadvantage, because 5 of them hold less text.\n"
        "- **MRR:** the mean of 1 / rank, where rank is how many chunks are needed to find the evidence. 1 is perfect.\n"
        "- **In brackets:** the 95% interval, from drawing the questions again at random (bootstrap).\n"
        "- **Differences** are taken question by question. If the interval includes 0, the gap may be chance.\n"
        "- **Old and new** questions differ, so their scores cannot be compared with each other.",
        "## All differences in one chart",
        f"![MRR of each setup minus the recommended setup, with 95% intervals]({CHART})",
        "The numbers are in the last column of the two tables of differences below.",
        "## Experiment A: embedding model and chunk size",
        "Three models with three chunk sizes, on the 40 old questions.",
        scores_table(rows["test"], SETUPS, "all"),
        "Each setup minus the recommended one:",
        gap_table(model_gaps),
        "## Changes that were tried and not kept",
        "Each one changes the recommended setup in one way. The table shows the change minus the recommended setup.",
        gap_table(change_gaps),
        "- **Hybrid search, first version:** BM25 combined with dense search. It made English questions worse, because "
        "BM25 matched them to Arabic text on pieces of words such as `s`.\n"
        "- **Hybrid search with the fix:** the fix was made after seeing those failures, so its result on the old "
        "questions is not a fair test. The new questions were unseen for this test, and it was worse there.\n"
        "- **Reranker:** `bge-reranker-v2-m3` on the 20 best chunks. This is the nearest miss: MRR was higher on both sets, "
        "and clearly higher on the new one. The rule set before the run also asked for a clear gain on the old "
        f"questions, which it did not show. It adds a median of {rerank_seconds:.3f} s per question on our machine.\n"
        "- **Splitting by article:** one chunk per المادة. No clear change in MRR, and the hit-rates on the old questions fell. "
        "The rule set before the run did not allow a lower hit-rate.",
        "Details of each question are in `results/hybrid.md`, `results/new_questions/hybrid.md`, `results/rerank.md` and "
        "`results/article.md`.",
        "## Results by language pair",
        "All documents are in Arabic, so there are two pairs. The groups are small and have different questions, so a lower "
        "score for English does not prove that English is harder.",
    ]
    for name in folders:
        for group in ("ar_ar", "en_ar"):
            number = rows[name][DENSE][f"{group}_questions"]
            parts += [
                f"### {GROUPS[group]}: {number} {SETS[name]} questions",
                scores_table(rows[name], [*SETUPS, *CHANGES], group),
            ]
    parts += [
        "## What the intervals let us claim",
        "These are all the differences whose interval does not include 0:",
        clear_gaps(gaps),
        "## What they do not let us claim",
        "- **That this setup is the best.** Several setups are not clearly different from it, and some have a higher MRR.\n"
        "- **That the others are equal to it.** An interval that includes 0 can also hide a real gap. With 40 or 20 "
        "questions, only large gaps show clearly.\n"
        f"- **That every clear gap is real.** The tables of differences have {len(gaps) * len(METRICS)} intervals, and "
        "none was corrected for that. A few can miss 0 by chance.\n"
        "- **How it does on new questions.** The intervals describe chance in drawing questions like these. They do not "
        "include the effect of choosing the setup with the same questions.\n"
        "- **How it does for real students.** The questions were drafted with AI help and reviewed by the owner, and some use "
        "the words of the documents, so the scores may be too good.\n"
        "- **Much about English on the new questions.** There are only "
        f"{rows['new'][DENSE]['en_ar_questions']} of them.\n"
        "- **That an interval of 1.000 to 1.000 means perfect search.** It means that no question in that group was missed.\n"
        "- **Which setup is faster.** The setups were timed in separate runs, so their times are left out.",
        "A fair final score needs new questions, written after this choice and used only once.",
    ]
    return "\n\n".join(parts) + "\n"


def load_report() -> tuple[str, str]:
    """Make the report and the chart from the saved files."""
    folders = {name: folder for name, (_, folder) in QUESTION_SETS.items()}
    return make_report(folders, read_csv(RESULTS_DIR / TIMES_FILE)), make_chart(load_gaps(folders))


def main() -> int:
    """Save the report and the chart, and print the report."""
    sys.stdout.reconfigure(encoding="utf-8")
    report, chart = load_report()
    (DOCS_DIR / REPORT).write_text(report, encoding="utf-8", newline="\n")
    (DOCS_DIR / CHART).write_text(chart, encoding="utf-8", newline="\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
