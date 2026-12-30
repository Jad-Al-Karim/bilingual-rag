"""Score how well a retriever finds the evidence of the test questions.

A hit means that the chunks, together, contain at least 80% of one accepted evidence passage.
All three quality scores use this one rule. Nothing here needs an LLM.
"""

import math
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass

from src.build_test_set import Evidence, Question
from src.chunk import Chunk, TokenCounter
from src.retrieve import RetrievedChunk, Retriever

MIN_COVERAGE = 0.8
TOKEN_BUDGET = 1500
TOP_K = 5

CONFIDENCE = 0.95
RESAMPLES = 10_000
SEED = 42  # fixed, so the same scores always give the same interval


@dataclass(frozen=True)
class QuestionScore:
    """The scores of one question."""

    question_id: str
    hit_at_budget: bool
    hit_at_5: bool
    reciprocal_rank: float  # 1 / rank of the first hit, or 0 without a hit
    seconds: float


@dataclass(frozen=True)
class Estimate:
    """A mean over the questions, with its confidence interval."""

    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Summary:
    """The scores of one setup."""

    questions: int
    hit_rate_at_budget: Estimate
    hit_rate_at_5: Estimate
    mrr: Estimate
    median_seconds: float
    p95_seconds: float


def coverage(evidence: Evidence, chunks: Sequence[Chunk]) -> float:
    """Return the share of the evidence, from 0 to 1, that the chunks contain together.

    Spaces and line breaks are not counted, because chunks leave out the gaps between them.
    Each character counts once, also when two chunks overlap.
    """
    letters = {evidence.start + offset for offset, letter in enumerate(evidence.text) if not letter.isspace()}
    if not letters:
        raise ValueError("The evidence is empty")
    same_document = [chunk for chunk in chunks if chunk.doc_id == evidence.doc_id]
    covered = {place for place in letters if any(chunk.start <= place < chunk.end for chunk in same_document)}
    return len(covered) / len(letters)


def is_hit(passages: Sequence[Evidence], chunks: Sequence[Chunk]) -> bool:
    """Return True if any one passage is covered enough. Parts of two passages do not add up."""
    return any(coverage(passage, chunks) >= MIN_COVERAGE for passage in passages)


def within_budget(chunks: Sequence[Chunk], counter: TokenCounter, budget: int = TOKEN_BUDGET) -> list[Chunk]:
    """Return the best chunks that fit in the budget together.

    It stops at the first chunk that does not fit. Skipping it for a smaller one further down
    would give the LLM a worse match in place of a better one.
    """
    kept: list[Chunk] = []
    used = 0
    for chunk in chunks:
        used += counter.count(chunk.text)
        if used > budget:
            break
        kept.append(chunk)
    return kept


def first_hit_rank(passages: Sequence[Evidence], chunks: Sequence[Chunk]) -> int | None:
    """Return the smallest k for which the top k chunks are a hit, or None.

    The top k count together, so evidence split over two small chunks is found at the second one.
    """
    for rank in range(1, len(chunks) + 1):
        if is_hit(passages, chunks[:rank]):
            return rank
    return None


def score_question(
    question: Question, chunks: Sequence[Chunk], seconds: float, counter: TokenCounter
) -> QuestionScore:
    """Score the ranked chunks of one question, best first.

    Give the ranking of ALL chunks if possible. In a short list, a late hit is missed and the
    budget may not be filled, so setups scored with different lengths cannot be compared.
    """
    if not question.evidence:
        raise ValueError(f"{question.id} has no evidence, so its search cannot be scored")
    rank = first_hit_rank(question.evidence, chunks)
    return QuestionScore(
        question_id=question.id,
        hit_at_budget=is_hit(question.evidence, within_budget(chunks, counter)),
        hit_at_5=is_hit(question.evidence, chunks[:TOP_K]),
        reciprocal_rank=1 / rank if rank else 0.0,
        seconds=seconds,
    )


def timed_retrieve(retriever: Retriever, question: str, top_k: int) -> tuple[list[RetrievedChunk], float]:
    """Return the chunks and how many seconds the search took, including embedding the question."""
    started = time.perf_counter()
    chunks = retriever.retrieve(question, top_k)
    return chunks, time.perf_counter() - started


def percentile(values: Sequence[float], share: float) -> float:
    """Return the smallest value that at least this share of the values do not exceed."""
    if not values:
        raise ValueError("There are no values")
    return sorted(values)[max(math.ceil(share * len(values)), 1) - 1]


def bootstrap(values: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED) -> Estimate:
    """Return the mean with a 95% percentile bootstrap interval.

    We have one small set of questions. Drawing new sets of the same size from it, with
    repeats, shows how much the mean would move if the questions had been different.
    To compare two setups, give the difference for each question instead of the scores.
    """
    if not values:
        raise ValueError("There are no scores")
    generator = random.Random(seed)  # our own generator, so other code cannot change the result
    means = [statistics.fmean(generator.choices(values, k=len(values))) for _ in range(resamples)]
    tail = (1 - CONFIDENCE) / 2
    return Estimate(statistics.fmean(values), percentile(means, tail), percentile(means, 1 - tail))


def summarize(scores: Sequence[QuestionScore]) -> Summary:
    """Combine the scores of all questions, or of one language pair."""
    seconds = [score.seconds for score in scores]
    return Summary(
        questions=len(scores),
        hit_rate_at_budget=bootstrap([score.hit_at_budget for score in scores]),
        hit_rate_at_5=bootstrap([score.hit_at_5 for score in scores]),
        mrr=bootstrap([score.reciprocal_rank for score in scores]),
        median_seconds=statistics.median(seconds),
        p95_seconds=percentile(seconds, 0.95),
    )
