"""The reranker must only reorder the candidates, and the rule must be the one set before the run."""

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from src.compare_hybrid import DENSE, Pair
from src.compare_rerank import REPORT, RERANKED, apply_rule, load_report
from src.config import RerankConfig, describe, load_config
from src.evaluate import QUESTION_SETS, RESULTS_DIR, load_questions
from src.experiment_a import read_csv
from src.hybrid import HybridRetriever
from src.rerank import CrossEncoderReranker, RerankingRetriever, build_search, rerank
from src.retrieve import DenseRetriever, RetrievedChunk
from src.time_rerank import PASSES, TIMES_FILE, time_all

CONFIGS_DIR = RESULTS_DIR.parent / "configs"
CONFIG = load_config(CONFIGS_DIR / f"{RERANKED}.yaml")
FROZEN = "dc5e898b7f9a94f12b873572360bd7a1821f49c5df7670fc63ab95e59c6a4c4b"  # if this fails, undo the change and make a new config


class FixedRetriever:
    """Always return A, B, C, D, E, and remember how many were asked for."""

    def __init__(self) -> None:
        self.asked: list[int] = []

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        self.asked.append(top_k)
        return [RetrievedChunk(name, 0, 1, name, [], 0.9 - place / 10) for place, name in enumerate("ABCDE")][:top_k]


class TableReranker:
    """Look up the score of each text, and remember what was scored."""

    def __init__(self, **scores: float) -> None:
        self.scores = scores
        self.seen: list[list[str]] = []

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        self.seen.append(list(texts))
        return [self.scores.get(text, 0.0) for text in texts]


def names(chunks: list[RetrievedChunk]) -> str:
    return "".join(chunk.doc_id for chunk in chunks)


def test_only_the_candidates_are_reordered() -> None:
    reranker = TableReranker(A=1.0, B=2.0, C=3.0, E=99.0)
    result = RerankingRetriever(FixedRetriever(), reranker, candidates=3).retrieve("سؤال", top_k=5)
    assert names(result) == "CBADE"
    assert reranker.seen == [["A", "B", "C"]]
    assert [chunk.score for chunk in result[:3]] == [3.0, 2.0, 1.0]


def test_the_first_chunks_do_not_depend_on_top_k() -> None:
    first = FixedRetriever()
    retriever = RerankingRetriever(first, TableReranker(C=1.0), candidates=3)
    everything = retriever.retrieve("سؤال", top_k=5)
    for top_k in (1, 2, 3, 4):
        assert retriever.retrieve("سؤال", top_k) == everything[:top_k]
    assert first.asked == [5, 3, 3, 3, 4]


def test_equal_scores_keep_the_dense_order_and_nothing_stays_nothing() -> None:
    chunks = FixedRetriever().retrieve("سؤال", 5)
    assert names(rerank("سؤال", chunks, TableReranker())) == "ABCDE"
    assert rerank("سؤال", [], TableReranker()) == []


def test_a_wrong_number_of_scores_is_an_error() -> None:
    class Broken:
        def score(self, question: str, texts: Sequence[str]) -> list[float]:
            return [1.0]

    with pytest.raises(ValueError):
        rerank("سؤال", FixedRetriever().retrieve("سؤال", 5), Broken())


def test_a_wrong_top_k_is_an_error() -> None:
    with pytest.raises(ValueError, match="top_k"):
        RerankingRetriever(FixedRetriever(), TableReranker(), candidates=3).retrieve("سؤال", 0)


def test_the_reranker_works_after_any_search() -> None:
    first = HybridRetriever([FixedRetriever(), FixedRetriever()], chunk_count=5, rrf_k=60)
    assert names(RerankingRetriever(first, TableReranker(D=1.0), candidates=4).retrieve("سؤال", 5)) == "DABCE"


def test_a_config_without_the_section_is_not_reranked() -> None:
    dense = load_config(CONFIGS_DIR / f"{DENSE}.yaml")
    assert isinstance(build_search(dense, None, None), DenseRetriever)
    assert replace(CONFIG, rerank=None) == dense


def test_the_approved_settings_have_not_changed(tmp_path: Path) -> None:
    assert CONFIG.rerank == RerankConfig(
        model="BAAI/bge-reranker-v2-m3",
        revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        candidates=20,
        max_length=512,
        half_precision=True,
        batch_size=20,
    )
    assert CONFIG.generation.top_k == 5
    text = (CONFIGS_DIR / f"{RERANKED}.yaml").read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == FROZEN
    path = tmp_path / "printed.yaml"
    path.write_text(describe(CONFIG), encoding="utf-8")
    assert load_config(path) == CONFIG


@pytest.mark.parametrize("name", ["candidates", "max_length", "batch_size"])
def test_a_wrong_setting_is_an_error(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        replace(CONFIG.rerank, **{name: 0})


def test_the_real_model_gives_the_scores_of_its_model_card() -> None:
    # Published on the model page, from another library: -8.1875 and 5.26171875.
    panda = (
        "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, "
        "is a bear species endemic to China."
    )
    scores = CrossEncoderReranker(CONFIG.rerank).score("what is panda?", ["hi", panda])
    assert scores == pytest.approx([-8.1875, 5.26171875], abs=0.05)


def pair(before: float, after: float, lost_hit: bool = False) -> Pair:
    """One question whose reciprocal rank changes, and that can lose its hits."""
    dense = {"hit_1500": "1", "hit_at_5": "1", "reciprocal_rank": str(before)}
    hit = "0" if lost_hit else "1"
    return dense, {"hit_1500": hit, "hit_at_5": hit, "reciprocal_rank": str(after)}


BETTER, SAME, WORSE = pair(0.5, 1.0), pair(1.0, 1.0), pair(1.0, 0.5)


@pytest.mark.parametrize(
    ("old", "new", "seconds", "expected"),
    [
        ([BETTER] * 10, [BETTER] * 5, [0.5], [True, True, True, True]),
        ([BETTER] + [SAME] * 9, [BETTER] * 5, [0.5], [False, True, True, True]),  # the interval reaches 0
        ([BETTER] * 10, [SAME] * 5, [0.5], [True, False, True, True]),
        ([BETTER] * 10, [BETTER, BETTER, WORSE], [0.5], [True, True, True, True]),
        ([BETTER] * 10, [BETTER, pair(0.5, 1.0, lost_hit=True)], [0.5], [True, True, False, True]),
        ([BETTER] * 10, [BETTER] * 5, [0.1, 1.01, 5.0], [True, True, True, False]),
        ([BETTER] * 10, [BETTER] * 5, [0.1, 1.0, 5.0], [True, True, True, True]),
    ],
)
def test_the_rule_is_the_one_in_the_plan(old: list[Pair], new: list[Pair], seconds: list[float], expected: list[bool]) -> None:
    assert [passed for _, _, passed in apply_rule(old, new, seconds)] == expected


def test_timing_warms_up_once_and_times_only_the_candidates() -> None:
    first, reranker = FixedRetriever(), TableReranker()
    rows = time_all([("test", "q1", "a"), ("new", "n1", "b")], first, reranker, candidates=3)
    assert [(row["set"], row["id"], row["pass"]) for row in rows[:3]] == [("test", "q1", 1), ("new", "n1", 1), ("test", "q1", 2)]
    assert len(rows) == 2 * PASSES
    assert first.asked == [3] * (2 * PASSES + 1)


def test_the_saved_results_cover_every_question_and_the_report_is_up_to_date() -> None:
    # The runs need the GPU, so this checks the files that the real runs saved.
    timed = [(line["set"], line["id"]) for line in read_csv(RESULTS_DIR / TIMES_FILE)]
    for name, (path, folder) in QUESTION_SETS.items():
        expected = [question.id for question in load_questions(path) if question.answerable]
        assert [line["id"] for line in read_csv(folder / "per_question" / f"{RERANKED}.csv")] == expected
        assert sorted(id_ for set_name, id_ in timed if set_name == name) == sorted(expected * PASSES)
    assert (RESULTS_DIR / REPORT).read_text(encoding="utf-8") == load_report()
