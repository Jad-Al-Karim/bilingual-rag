"""The report must say only what the saved results say, and best.yaml must be what it recommends."""

import re

import pytest

from src.compare_hybrid import DENSE
from src.config import load_config
from src.evaluate import QUESTION_SETS, RESULTS_DIR
from src.experiment_a import SETUPS, read_csv
from src.index import collection_name
from src.metrics import Estimate, bootstrap
from src.retrieval_report import CHANGES, CHART, DOCS_DIR, REPORT, SEEN, Gap, clear_gaps, load_report, make_chart, setup_title

CONFIGS_DIR = RESULTS_DIR.parent / "configs"
# The reports in docs/ are private, so a copy from GitHub does not have them.
if not all((DOCS_DIR / name).exists() for name in (REPORT, CHART)):
    pytest.skip("the report in docs/ is private and not in this copy", allow_module_level=True)

TEXT = (DOCS_DIR / REPORT).read_text(encoding="utf-8")
FOLDERS = {"old": QUESTION_SETS["test"][1], "new": QUESTION_SETS["new"][1]}
CONFIGS = {setup_title(config): config for config in [*SETUPS, *CHANGES]}
SUMMARY_COLUMNS = ("hit_rate_1500", "hit_rate_at_5", "mrr")
QUESTION_COLUMNS = ("hit_1500", "hit_at_5", "reciprocal_rank")
CELL = re.compile(r"([+-]?\d\.\d{3}) \(([+-]?\d\.\d{3}) to ([+-]?\d\.\d{3})\)")


def section(title: str) -> str:
    """Return the text from one heading to the next."""
    return TEXT.split(f"{title}\n", 1)[1].split("\n#", 1)[0]


def table_lines(text: str) -> list[list[str]]:
    """Return the cells of each table line that has scores."""
    lines = [[cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
    return [line for line in lines if any(CELL.fullmatch(cell) for cell in line)]


def numbers(cells: list[str]) -> list[float]:
    return [float(number) for cell in cells for number in CELL.fullmatch(cell).groups()]


def saved_scores(question_set: str, config: str, group: str) -> list[float]:
    """Read the scores directly from the CSV, without the code that writes the report."""
    row = next(row for row in read_csv(FOLDERS[question_set] / "retrieval.csv") if row["config"] == config)
    return [float(row[f"{group}_{column}{end}"]) for column in SUMMARY_COLUMNS for end in ("", "_low", "_high")]


def saved_gaps(question_set: str, config: str) -> list[float]:
    """Work out the differences again from the lines per question."""
    lines, base = (read_csv(FOLDERS[question_set] / "per_question" / f"{name}.csv") for name in (config, DENSE))
    assert [line["id"] for line in lines] == [line["id"] for line in base]
    gaps = [bootstrap([float(a[column]) - float(b[column]) for a, b in zip(lines, base)]) for column in QUESTION_COLUMNS]
    return [number for gap in gaps for number in (gap.mean, gap.low, gap.high)]


def check(shown: list[str], saved: list[float]) -> None:
    assert numbers(shown) == pytest.approx(saved, abs=0.00056)  # 3 decimals shown, 4 saved


def test_the_report_and_chart_are_up_to_date() -> None:
    assert (TEXT, (DOCS_DIR / CHART).read_text(encoding="utf-8")) == load_report()


def test_every_number_in_the_tables_matches_the_results() -> None:
    checked = 0
    groups = {"All questions": "all", "Arabic question, Arabic text": "ar_ar", "English question, Arabic text": "en_ar"}
    for label, count, *cells in table_lines(section("## Recommended setup")):
        question_set, group = label.split(": ")
        check(cells, saved_scores(question_set, DENSE, groups[group]))
        row = next(row for row in read_csv(FOLDERS[question_set] / "retrieval.csv") if row["config"] == DENSE)
        assert count == row[f"{groups[group]}_questions"]
        checked += 1
    experiment, change = section("## Experiment A: embedding model and chunk size"), section("## Changes that were tried and not kept")
    for line in table_lines(experiment) + table_lines(change):
        if line[1] in FOLDERS:
            check(line[2:], saved_gaps(line[1], CONFIGS[line[0]]))
        else:
            check(line[1:], saved_scores("old", CONFIGS[line[0]], "all"))
        checked += 1
    for title, group in (("Arabic question, Arabic text", "ar_ar"), ("English question, Arabic text", "en_ar")):
        for question_set in FOLDERS:
            count = saved_count(question_set, group)
            for label, *cells in table_lines(section(f"### {title}: {count} {question_set} questions")):
                check(cells, saved_scores(question_set, CONFIGS[label], group))
                checked += 1
    assert checked == len(table_lines(TEXT))  # no table was left out


def saved_count(question_set: str, group: str) -> str:
    return read_csv(FOLDERS[question_set] / "retrieval.csv")[0][f"{group}_questions"]


def test_every_saved_setup_is_in_the_report() -> None:
    for folder in FOLDERS.values():
        assert {row["config"] for row in read_csv(folder / "retrieval.csv")} <= set(CONFIGS.values())
    changes = {line[0] for line in table_lines(section("## Changes that were tried and not kept"))}
    assert changes == set(CHANGES.values())


def test_the_report_says_that_no_scored_question_was_unseen() -> None:
    assert SEEN in section("## Recommended setup")
    assert "What they do not let us claim" in TEXT


def test_the_best_config_is_the_recommended_one() -> None:
    best = load_config(CONFIGS_DIR / "best.yaml")
    assert best == load_config(CONFIGS_DIR / f"{DENSE}.yaml")
    assert (best.embedding.model, best.chunk_size, best.chunking) == ("BAAI/bge-m3", 256, "sentence")
    assert (best.hybrid, best.rerank) == (None, None)
    assert collection_name(best) == "bge-m3-256"
    assert "**Dense search with BGE-M3, chunks of at most 256 tokens, split by sentence.**" in TEXT


def test_only_an_interval_on_one_side_of_zero_is_called_clear() -> None:
    better, worse, unclear = Estimate(0.2, 0.1, 0.3), Estimate(-0.2, -0.3, -0.1), Estimate(0.1, 0.0, 0.2)
    lines = clear_gaps([Gap("bge_m3_128", "old", [better, worse, unclear])]).splitlines()
    assert [line.endswith("BGE-M3, 128 tokens (old).") for line in lines] == [True, False, False, True, False, False]
    assert [line.endswith(": none.") for line in lines] == [False, True, True, False, True, True]


def test_the_chart_puts_a_gap_of_zero_on_the_zero_line() -> None:
    zero = Estimate(0.0, -0.3, 0.3)
    chart = make_chart([Gap("bge_m3_128", "old", [zero] * 3)])
    assert '<circle cx="535.0" cy="105.0"' in chart
    assert '<line x1="250.0" x2="820.0" y1="105.0"' in chart
