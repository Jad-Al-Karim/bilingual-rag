"""The metrics must give the numbers that were worked out by hand below."""

import random
import time

import pytest

from src.build_test_set import Evidence, Question
from src.chunk import Chunk
from src.metrics import (
    bootstrap,
    coverage,
    first_hit_rank,
    is_hit,
    percentile,
    score_question,
    summarize,
    timed_retrieve,
    within_budget,
)
from src.retrieve import RetrievedChunk


class WordCounter:
    """Count words instead of tokens, so the sizes below are easy to check."""

    def count(self, text: str) -> int:
        return len(text.split())


def chunk(doc_id: str, start: int, end: int, tokens: int = 1) -> Chunk:
    """A chunk at this position. Its text only matters for its number of tokens."""
    return Chunk(doc_id, start, end, "w " * tokens, [])


def passage(doc_id: str, start: int, text: str = "abcdefghij") -> Evidence:
    """Evidence of 10 letters, so each letter is 10%."""
    return Evidence(doc_id, start, start + len(text), text)


def question(name: str, *evidence: Evidence) -> Question:
    return Question(name, "?", "en", bool(evidence), "", list(evidence))


# THE EXAMPLE, WORKED OUT BY HAND. Each passage has 10 letters, so a hit needs 8 of them.
#
# Q1: evidence is a[100:110].
#   rank 1  b[0:50]     600 tokens  other document             0%
#   rank 2  a[50:108]   600 tokens  letters 100 to 107        80%  -> first hit, exactly at the limit
#   Budget: 600 + 600 = 1200, both fit -> hit.  Top 5 -> hit.  Reciprocal rank 1/2.
#
# Q2: evidence is a[200:210] OR b[300:310].
#   rank 1  a[0:50]     700 tokens                       a  0%  b   0%
#   rank 2  a[200:207]  700 tokens                       a 70%  b   0%
#   rank 3  b[300:305]  200 tokens                       a 70%  b  50%  (70 and 50 do not add up)
#   rank 4  b[305:310]  100 tokens                       a 70%  b 100%  -> first hit
#   Budget: 700 + 700 = 1400, and 1600 with rank 3 is too much. Ranks 1 and 2 -> no hit.
#   Top 5 -> hit.  Reciprocal rank 1/4.
#
# Q3: evidence is a[400:410].
#   ranks 1 to 5  b, 100 tokens each                           0%
#   rank 6        a[390:420]  100 tokens                     100%  -> first hit
#   Budget: 6 x 100 = 600 -> hit.  Top 5 -> no hit.  Reciprocal rank 1/6.
#
# Q4: evidence is a[500:510].
#   rank 1  a[500:507]  100 tokens                            70%  -> never a hit, all scores are 0
#
# Hit-rate at 1,500 tokens = Q1, Q3          = 2/4 = 0.5
# Hit-rate@5               = Q1, Q2          = 2/4 = 0.5
# MRR = (1/2 + 1/4 + 1/6 + 0) / 4 = (11/12) / 4    = 11/48
# Seconds 0.1, 0.2, 0.3, 0.9: median (0.2 + 0.3) / 2 = 0.25; 95% of 4 is 3.8, so the 4th value, 0.9
EXAMPLE = [
    (question("Q1", passage("a", 100)), [chunk("b", 0, 50, 600), chunk("a", 50, 108, 600)], 0.1),
    (
        question("Q2", passage("a", 200), passage("b", 300)),
        [chunk("a", 0, 50, 700), chunk("a", 200, 207, 700), chunk("b", 300, 305, 200), chunk("b", 305, 310, 100)],
        0.2,
    ),
    (
        question("Q3", passage("a", 400)),
        [chunk("b", start, start + 10, 100) for start in range(0, 50, 10)] + [chunk("a", 390, 420, 100)],
        0.3,
    ),
    (question("Q4", passage("a", 500)), [chunk("a", 500, 507, 100)], 0.9),
]


def test_each_question_matches_the_example() -> None:
    scores = [score_question(asked, chunks, seconds, WordCounter()) for asked, chunks, seconds in EXAMPLE]
    assert [score.hit_at_budget for score in scores] == [True, False, True, False]
    assert [score.hit_at_5 for score in scores] == [True, True, False, False]
    assert [score.reciprocal_rank for score in scores] == pytest.approx([1 / 2, 1 / 4, 1 / 6, 0])


def test_the_summary_matches_the_example() -> None:
    summary = summarize([score_question(asked, chunks, seconds, WordCounter()) for asked, chunks, seconds in EXAMPLE])
    assert summary.questions == 4
    assert summary.hit_rate_at_budget.mean == 0.5
    assert summary.hit_rate_at_5.mean == 0.5
    assert summary.mrr.mean == pytest.approx(11 / 48)
    assert summary.median_seconds == pytest.approx(0.25)
    assert summary.p95_seconds == 0.9


def test_exactly_80_percent_is_a_hit_and_less_is_not() -> None:
    assert is_hit([passage("a", 0)], [chunk("a", 0, 8)])
    assert not is_hit([passage("a", 0)], [chunk("a", 0, 7)])


def test_any_listed_passage_counts_in_any_order() -> None:
    first, second = passage("a", 0), passage("b", 0)
    for found in (chunk("a", 0, 10), chunk("b", 0, 10)):
        assert is_hit([first, second], [found])
        assert is_hit([second, first], [found])


def test_the_same_positions_in_another_document_do_not_count() -> None:
    assert coverage(passage("a", 0), [chunk("b", 0, 10)]) == 0


def test_overlapping_chunks_count_each_letter_once() -> None:
    # Letters 0 to 4 and 2 to 6 are 7 different letters, not 10.
    assert coverage(passage("a", 0), [chunk("a", 0, 5), chunk("a", 2, 7)]) == 0.7


def test_spaces_and_line_breaks_are_not_counted() -> None:
    # "ab \n cd" has 4 letters. The two chunks leave out the 3 characters between them.
    assert coverage(passage("a", 0, "ab \n cd"), [chunk("a", 0, 2), chunk("a", 5, 7)]) == 1


def test_evidence_split_over_chunks_is_found_at_the_last_one_needed() -> None:
    assert first_hit_rank([passage("a", 0)], [chunk("a", 0, 5), chunk("b", 0, 9), chunk("a", 5, 10)]) == 3


def test_the_budget_can_be_filled_exactly_but_not_passed() -> None:
    exact = [chunk("a", 0, 1, 1000), chunk("a", 1, 2, 500)]
    assert within_budget(exact, WordCounter()) == exact
    assert within_budget([exact[0], chunk("a", 1, 2, 501)], WordCounter()) == exact[:1]


def test_the_budget_stops_at_the_first_chunk_that_does_not_fit() -> None:
    chunks = [chunk("a", 0, 1, 1000), chunk("a", 1, 2, 600), chunk("a", 2, 3, 10)]
    assert within_budget(chunks, WordCounter()) == chunks[:1]


def test_nothing_retrieved_scores_zero() -> None:
    score = score_question(question("Q", passage("a", 0)), [], 0.1, WordCounter())
    assert (score.hit_at_budget, score.hit_at_5, score.reciprocal_rank) == (False, False, 0)


def test_an_unanswerable_question_is_refused() -> None:
    with pytest.raises(ValueError, match="Q has no evidence"):
        score_question(question("Q"), [chunk("a", 0, 10)], 0.1, WordCounter())


def test_no_scores_is_an_error_not_a_zero() -> None:
    with pytest.raises(ValueError):
        summarize([])


def test_latency_is_the_time_of_the_search() -> None:
    found = [RetrievedChunk("a", 0, 1, "w", [], 1.0)]

    class SlowRetriever:
        def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
            time.sleep(0.05)
            return found[:top_k]

    chunks, seconds = timed_retrieve(SlowRetriever(), "?", 1)
    assert chunks == found
    assert 0.04 < seconds < 1


def test_percentile_by_hand() -> None:
    # 95% of 20 values is 19 values, so the 19th smallest.
    assert percentile(list(range(20, 0, -1)), 0.95) == 19


def test_the_interval_is_repeatable_and_ignores_the_global_random_state() -> None:
    scores = [1, 0, 1, 1, 0, 1, 0.5, 0.25]
    random.seed(1)
    first = bootstrap(scores)
    random.seed(2)
    assert bootstrap(scores) == first
    assert bootstrap(scores, seed=7, resamples=50) != bootstrap(scores, seed=8, resamples=50)


def test_interval_of_two_scores_by_hand() -> None:
    # Two draws from 0 and 1 have mean 0, 0.5 or 1, with chances 1/4, 1/2 and 1/4.
    # Each end has far more than 2.5%, so the interval is everything from 0 to 1.
    estimate = bootstrap([0, 1])
    assert (estimate.mean, estimate.low, estimate.high) == (0.5, 0, 1)


def test_equal_scores_give_an_interval_without_width() -> None:
    estimate = bootstrap([True] * 40)
    assert (estimate.mean, estimate.low, estimate.high) == (1, 1, 1)


def test_the_margin_agrees_with_the_project_plan() -> None:
    # The plan says about 12 points for 80% of 40: 1.96 * sqrt(0.8 * 0.2 / 40) = 0.124.
    estimate = bootstrap([1] * 32 + [0] * 8)
    assert estimate.mean - estimate.low == pytest.approx(0.124, abs=0.026)  # one question is 0.025
    assert estimate.high - estimate.mean == pytest.approx(0.124, abs=0.026)
