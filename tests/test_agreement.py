"""Kappa must match examples worked out by hand, and the owner's labels must stay as they were."""

from pathlib import Path

import pytest

from src import agreement
from src.agreement import (
    WEAK_BELOW,
    cohens_kappa,
    compare,
    is_weak,
    judge_label,
    kappa_interval,
    load_comparisons,
    of_kind,
    raw_agreement,
    read_labels,
)
from src.judge import CORRECTNESS, FAITHFULNESS
from src.make_label_file import LABELS_FILE

# The labels in commit 34c55e7 (H4), before the comparison: faithfulness, then correctness.
SAVED_LABELS = """
a01:none:incorrect a02:supported:correct a03:supported:correct a04:partly:correct a05:supported:correct
a06:none:partly_correct a07:partly:correct a08:supported:correct a09:partly:correct a10:supported:correct
a11:supported:correct a12:none:correct a13:partly:correct a14:supported:correct a15:partly:correct
a16:none:correct a17:none:incorrect a18:supported:correct a19:none:correct a20:none:incorrect
a21:supported:correct a22:supported:correct a23:partly:correct a24:not_supported:correct a25:supported:correct
a26:none:correct a27:partly:correct a28:supported:correct a29:supported:correct a30:supported:correct
""".split()

# 10 answers: 4 both yes, 3 both no, 2 yes/no, 1 no/yes. They agree on 7 of 10.
# The owner says yes 6 times and the judge 5 times, so chance is 0.6 * 0.5 + 0.4 * 0.5 = 0.5.
# Kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
EXAMPLE = [("yes", "yes")] * 4 + [("no", "no")] * 3 + [("yes", "no")] * 2 + [("no", "yes")]


def claims(*supported: bool) -> dict:
    return {"claims": [{"supported": value} for value in supported]}


def test_kappa_matches_the_example_worked_out_by_hand() -> None:
    assert raw_agreement(EXAMPLE) == pytest.approx(0.7)
    assert cohens_kappa(EXAMPLE) == pytest.approx(0.4)


def test_kappa_of_perfect_and_of_opposite_labels() -> None:
    assert cohens_kappa([("a", "a"), ("b", "b")]) == 1
    assert cohens_kappa([("a", "b"), ("b", "a")]) == -1


def test_one_label_for_everything_has_no_kappa_and_counts_as_weak() -> None:
    kappa = cohens_kappa([("correct", "correct")] * 5)
    assert kappa is None
    assert is_weak(kappa)


def test_the_approved_cutoff() -> None:
    assert WEAK_BELOW == 0.60
    assert is_weak(0.599)
    assert not is_weak(0.60)


def test_the_kappa_interval_is_repeatable_and_holds_the_value() -> None:
    low, high = kappa_interval(EXAMPLE, resamples=500)
    assert (low, high) == kappa_interval(EXAMPLE, resamples=500)
    assert low < 0.4 < high


@pytest.mark.parametrize(
    ("result", "label"),
    [(claims(True, True), "supported"), (claims(True, False), "partly"), (claims(False, False), "not_supported")],
)
def test_the_share_of_claims_becomes_the_owners_words(result: dict, label: str) -> None:
    assert judge_label(FAITHFULNESS, result) == label


def test_answers_are_joined_by_the_key_and_no_passages_are_left_out() -> None:
    labels = [
        {"label_id": "a01", "human_faithfulness": "partly", "human_correctness": "correct"},
        {"label_id": "a02", "human_faithfulness": "none", "human_correctness": "incorrect"},
    ]
    key = [{"label_id": "a01", "setup": "best", "id": "q9"}, {"label_id": "a02", "setup": "no_retrieval", "id": "q1"}]
    judgements = [
        {"setup": "no_retrieval", "id": "q1", "kind": CORRECTNESS, "result": {"verdict": "correct"}},
        {"setup": "best", "id": "q9", "kind": CORRECTNESS, "result": {"verdict": "correct"}},
        {"setup": "best", "id": "q9", "kind": FAITHFULNESS, "result": claims(True)},
    ]
    found = [(item.label_id, item.kind, item.human, item.judge) for item in compare(labels, key, judgements)]
    assert found == [
        ("a01", FAITHFULNESS, "partly", "supported"),
        ("a01", CORRECTNESS, "correct", "correct"),
        ("a02", CORRECTNESS, "incorrect", "correct"),
    ]


def test_an_unknown_label_is_an_error() -> None:
    labels = [{"label_id": "a01", "human_faithfulness": "yes", "human_correctness": "correct"}]
    with pytest.raises(ValueError, match="a01 has an unknown faithfulness label"):
        compare(labels, [{"label_id": "a01", "setup": "best", "id": "q9"}], [])


def test_the_owners_labels_are_unchanged() -> None:
    now = [f"{row['label_id']}:{row['human_faithfulness']}:{row['human_correctness']}" for row in read_labels(LABELS_FILE)]
    assert now == SAVED_LABELS
    source = Path(agreement.__file__).read_text(encoding="utf-8")
    assert "write" not in source.replace("never writes them", "")


def test_all_30_answers_are_compared() -> None:
    compared = load_comparisons()
    assert len(of_kind(compared, CORRECTNESS)) == 30
    assert len(of_kind(compared, FAITHFULNESS)) == 22
