"""The report must say only what the saved answers, judgements and labels say.

The numbers are worked out again here from the raw files, without the code that writes the report.
"""

import csv
import json
import re
import statistics

import pytest

from src.agreement import Comparison
from src.answer_report import (
    READINGS,
    REPORT,
    TITLES,
    Scored,
    clear_gaps,
    correct_values,
    load_report,
    median_estimate,
    paired_gaps,
    perfect_low,
    verdict_on_judge,
)
from src.evaluate import RESULTS_DIR
from src.judge import CORRECTNESS, FAITHFULNESS
from src.metrics import Estimate, bootstrap
from src.retrieval_report import DOCS_DIR

EVAL_DIR = RESULTS_DIR.parent / "eval"
# The reports in docs/ are private, so a copy from GitHub does not have them.
if not (DOCS_DIR / REPORT).exists():
    pytest.skip("the report in docs/ is private and not in this copy", allow_module_level=True)

TEXT = (DOCS_DIR / REPORT).read_text(encoding="utf-8")
SETUPS = {title: setup for setup, title in TITLES.items()}
NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")


def read_lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_table(path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


ANSWERS = {setup: read_lines(RESULTS_DIR / "answers" / f"{setup}.jsonl") for setup in TITLES}
JUDGED = {(row["setup"], row["id"], row["kind"]): row["result"] for row in read_lines(RESULTS_DIR / "judgements.jsonl")}


def section(title: str) -> str:
    """Return the text from one heading to the next."""
    return TEXT.split(f"{title}\n", 1)[1].split("\n#", 1)[0]


def table_after(words: str) -> dict[str, list[str]]:
    """Return the first table after these words: the first cell of each line, and its other cells."""
    lines = TEXT.split(words, 1)[1].split("\n|", 1)[1].split("\n\n", 1)[0].splitlines()[2:]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return {first: rest for first, *rest in cells}


def numbers(cell: str) -> list[float]:
    return [float(number) for number in NUMBER.findall(cell)]


def interval(values: list) -> list[float]:
    estimate = bootstrap(values)
    return [estimate.mean, estimate.low, estimate.high]


def share(values: list) -> list[float]:
    return [sum(values), len(values), *interval(values)]


def close(saved: list[float]):
    return pytest.approx(saved, abs=0.00051)  # 3 decimals are shown


def is_correct(setup: str, row: dict) -> bool:
    return row["found"] and JUDGED[setup, row["id"], CORRECTNESS]["verdict"] == "correct"


def faithfulness(setup: str) -> dict[str, float]:
    results = {row["id"]: JUDGED.get((setup, row["id"], FAITHFULNESS)) for row in ANSWERS[setup]}
    return {id_: statistics.fmean(c["supported"] for c in result["claims"]) for id_, result in results.items() if result}


def answerable(setup: str, language: str = "") -> list[dict]:
    return [row for row in ANSWERS[setup] if row["answerable"] and language in row["language"]]


def test_the_report_is_up_to_date() -> None:
    assert TEXT == load_report()


def test_correctness_and_faithfulness_match_the_judgements() -> None:
    lines = table_after("## Correctness and faithfulness")
    assert set(lines) == set(SETUPS)
    for title, (every, answered, faithful) in lines.items():
        setup = SETUPS[title]
        rows = answerable(setup)
        assert numbers(every) == close(share([is_correct(setup, row) for row in rows]))
        assert numbers(answered) == close(share([is_correct(setup, row) for row in rows if row["found"]]))
        scores = list(faithfulness(setup).values())
        assert numbers(faithful) == close([*interval(scores), len(scores)] if scores else [])


def test_the_verdicts_are_counted_right() -> None:
    for title, cells in table_after("The verdicts on the 40 answerable questions:").items():
        setup = SETUPS[title]
        verdicts = [JUDGED[setup, row["id"], CORRECTNESS]["verdict"] if row["found"] else "refused" for row in answerable(setup)]
        assert [int(cell) for cell in cells] == [verdicts.count(v) for v in ("correct", "partly_correct", "incorrect", "refused")]
        assert len(verdicts) == 40


def test_the_differences_match_the_judgements() -> None:
    lines = table_after("### Compared with the best setup")
    assert {SETUPS[title] for title in lines} == set(TITLES) - {"best"}
    best = faithfulness("best")
    for title, (correct, faithful) in lines.items():
        setup = SETUPS[title]
        gaps = [int(is_correct(setup, a)) - int(is_correct("best", b)) for a, b in zip(answerable(setup), answerable("best"))]
        assert numbers(correct) == close(interval(gaps))
        scores = faithfulness(setup)
        common = [scores[id_] - best[id_] for id_ in scores if id_ in best]
        assert numbers(faithful) == close(interval(common) if common else [])


def test_the_languages_refusals_and_times_match_the_answers() -> None:
    for title, cells in table_after("### By language of the question").items():
        for language, cell in zip(("ar", "en"), cells, strict=True):
            rows = answerable(SETUPS[title], language)
            assert numbers(cell) == close(share([is_correct(SETUPS[title], row) for row in rows]))
    counted = {row["setup"]: row for row in read_table(RESULTS_DIR / "experiment_c.csv")}
    for title, (wrong, right) in table_after("## Refusals").items():
        saved = counted[SETUPS[title]]
        assert numbers(wrong)[:2] == [int(saved["wrong_refusals"]), int(saved["answerable"])]
        assert numbers(right)[:2] == [int(saved["correct_refusals"]), int(saved["unanswerable"])]
        rows = ANSWERS[SETUPS[title]]
        assert numbers(wrong) == close(share([not row["found"] for row in rows if row["answerable"]]))
        assert numbers(right) == close(share([not row["found"] for row in rows if not row["answerable"]]))
    for title, (median, slow) in table_after("## Latency").items():
        saved = counted[SETUPS[title]]
        middle, low, high = numbers(median)
        assert (middle, float(slow)) == close((float(saved["median_seconds"]), float(saved["p95_seconds"])))
        assert low <= middle <= high


def test_the_agreement_matches_the_labels_and_every_disagreement_is_listed() -> None:
    key = {row["label_id"]: (row["setup"], row["id"]) for row in read_table(EVAL_DIR / "human_labels_key.csv")}
    lines = table_after("## Can the judge be trusted?")
    for kind in (CORRECTNESS, FAITHFULNESS):
        pairs = {}
        for row in read_table(EVAL_DIR / "human_labels.csv"):
            if row[f"human_{kind}"] == "none":
                continue
            result = JUDGED[(*key[row["label_id"]], kind)]
            if kind == CORRECTNESS:
                judge = result["verdict"]
            else:
                marks = {claim["supported"] for claim in result["claims"]}
                judge = {(True,): "supported", (False,): "not_supported"}.get(tuple(marks), "partly")
            pairs[row["label_id"]] = (row[f"human_{kind}"], judge)
        humans, judges = zip(*pairs.values())
        same = [human == judge for human, judge in pairs.values()]
        chance = sum(humans.count(label) * judges.count(label) for label in set(humans)) / len(pairs) ** 2
        kappa = (statistics.fmean(same) - chance) / (1 - chance)
        agreement, by_chance, shown, weak = lines[kind.capitalize()]
        assert numbers(agreement) == close(share(same))
        assert [float(by_chance), numbers(shown)[0]] == close([chance, kappa])
        assert weak == ("**weak**" if kappa < 0.6 else "not weak")
        listed = re.findall(r"^\*\*(a\d\d)\*\* .*Owner: `(\w+)`\. Judge: `(\w+)`", section(f"### {kind.capitalize()}: {len(pairs)} answers"), re.M)
        assert listed == [(name, *pair) for name, pair in pairs.items() if pair[0] != pair[1]]


def test_every_faithfulness_disagreement_has_a_reading_marked_as_the_agents() -> None:
    text = section("### Faithfulness: 22 answers")
    assert set(re.findall(r"^\*\*(a\d\d)\*\*", text, re.M)) == set(READINGS)
    assert "not a third independent label" in " ".join(text.split())


def test_weak_agreement_is_stated_plainly() -> None:
    def pairs(*labels: tuple[str, str]) -> list[Comparison]:
        return [Comparison("a01", "best", "q01", FAITHFULNESS, human, judge, {}) for human, judge in labels]

    weak = pairs(("partly", "supported"), ("supported", "supported"))
    good = pairs(("partly", "partly"), ("supported", "supported"))
    assert verdict_on_judge(weak, FAITHFULNESS).startswith("**Agreement on faithfulness is weak.**")
    assert verdict_on_judge(good, FAITHFULNESS).startswith("**Agreement on faithfulness is not weak.**")
    assert "**Agreement on faithfulness is weak.**" in section("## Can the judge be trusted?")


def test_every_faithfulness_column_has_the_agreement_figures() -> None:
    headers = [line for line in TEXT.splitlines() if line.startswith("| Setup") and "Faithfulness" in line]
    assert len(headers) == 2
    assert all("Faithfulness (unconfirmed: owner and judge agree on 14 of 22, kappa 0.129)" in line for line in headers)


def scored(id_: str, outcome: str | None, faithful: float | None) -> Scored:
    return Scored(id_, "ar", outcome is not None, outcome != "refused", outcome, faithful, 1.0)


def test_a_refusal_is_not_correct_and_has_no_faithfulness_gap() -> None:
    best = [scored("q1", "correct", 1.0), scored("q2", "refused", None), scored("q3", None, None)]
    other = [scored("q1", "refused", None), scored("q2", "correct", 0.5), scored("q3", None, None)]
    assert correct_values(best) == [True, False]
    assert paired_gaps(other, best, CORRECTNESS) == [-1, 1]
    assert paired_gaps(other, best, FAITHFULNESS) == []
    with pytest.raises(ValueError, match="different questions"):
        paired_gaps(best[::-1], best, CORRECTNESS)


def test_only_an_interval_on_one_side_of_zero_is_called_clear() -> None:
    gaps = [("best_rerank", Estimate(0.1, 0.0, 0.2), None), ("worst", Estimate(-0.2, -0.3, -0.1), None), ("no_retrieval", Estimate(0.2, 0.1, 0.3), None)]
    lines = clear_gaps(gaps).splitlines()
    assert ["no clear" in lines[0], "clearly worse" in lines[1], "clearly better" in lines[2]] == [True] * 3


def test_the_median_interval_and_the_exact_interval() -> None:
    assert median_estimate([2.0] * 5) == Estimate(2.0, 2.0, 2.0)
    assert perfect_low(1) == pytest.approx(0.025)  # with one case, a chance of 2.5% still gives a success 2.5% of the time
    assert perfect_low(30) ** 30 == pytest.approx(0.025)
