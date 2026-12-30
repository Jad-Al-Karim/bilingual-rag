"""RRF must match an example worked out by hand, and the saved comparison must match its files."""

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from src.build_test_set import Evidence, Question
from src.chunk import Chunk
from src.compare_hybrid import DENSE, HYBRID, REPORT, TUNED, TUNED_WARNING, load_pairs, make_new_report, make_report
from src.config import HybridConfig, describe, load_config
from src.evaluate import QUESTION_SETS, QUESTIONS_FILE, RESULTS_DIR, evaluate, load_questions, write_csv
from src.experiment_a import read_csv
from src.hybrid import HybridRetriever, build_retriever, fuse
from src.index import index_chunks, open_database
from src.metrics import bootstrap
from src.retrieve import DenseRetriever, RetrievedChunk, open_collection, stored_chunks

CONFIGS_DIR = RESULTS_DIR.parent / "configs"
DENSE_CONFIG = load_config(CONFIGS_DIR / f"{DENSE}.yaml")
HYBRID_CONFIG = load_config(CONFIGS_DIR / f"{HYBRID}.yaml")
TUNED_CONFIG = load_config(CONFIGS_DIR / f"{TUNED}.yaml")

# Frozen before the new questions were written. If this fails, undo the change and make a new config.
FROZEN = {
    "configs/bge_m3_256.yaml": "31a62844d4a4410639b4329a2b4829a642804e005b5a2a7303173d2d042c5860",
    "configs/bge_m3_256_hybrid.yaml": "538f50697b46d52e3b33b6e06ff8c6225b7391d27c99ade27c42744eb7652093",
    "configs/bge_m3_256_hybrid_tuned.yaml": "55bca253c375ad769d272452aec8708ebf5893dd0d1af62434be3324aa8b55bd",
    "data/stopwords/ar.txt": "49b1196f02f342b3a8d21e5ffc46a5170debf88160eb6723e8811ddd21dbd805",
    "data/stopwords/en.txt": "ee7869b110a0a4e51e5486242bbf53b7f53cf017c08875748e9a1324cd41186e",
}


def ranking(names: str, score: float = 0.5) -> list[RetrievedChunk]:
    """One chunk per letter, best first. The letter is both the document and the text."""
    return [RetrievedChunk(name, 0, 1, name, [], score) for name in names]


class FixedRetriever:
    """Always return the same ranking, and remember how many chunks were asked for."""

    def __init__(self, names: str) -> None:
        self.names = names
        self.asked: list[int] = []

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        self.asked.append(top_k)
        return ranking(self.names)[:top_k]


def test_rrf_matches_the_example_worked_out_by_hand() -> None:
    # Dense: A, B, C. BM25: C, A. With k = 60:
    #   A = 1/61 + 1/62 = 0.032522    C = 1/63 + 1/61 = 0.032266    B = 1/62 = 0.016129
    fused = fuse([ranking("ABC", score=0.9), ranking("CA", score=12.0)], rrf_k=60)
    assert [chunk.doc_id for chunk in fused] == ["A", "C", "B"]
    assert [round(chunk.score, 6) for chunk in fused] == [0.032522, 0.032266, 0.016129]


def test_with_equal_points_the_first_ranking_decides() -> None:
    assert [chunk.doc_id for chunk in fuse([ranking("AB"), ranking("BA")], rrf_k=60)] == ["A", "B"]


def test_an_empty_bm25_ranking_keeps_the_dense_order() -> None:
    assert [chunk.doc_id for chunk in fuse([ranking("BCA"), []], rrf_k=60)] == ["B", "C", "A"]


def test_the_first_chunks_do_not_depend_on_top_k() -> None:
    dense, bm25 = FixedRetriever("ABCD"), FixedRetriever("DC")
    hybrid = HybridRetriever([dense, bm25], chunk_count=4, rrf_k=60)
    everything = hybrid.retrieve("سؤال", top_k=4)
    assert len(everything) == 4
    for top_k in (1, 2, 3):
        assert hybrid.retrieve("سؤال", top_k) == everything[:top_k]
    assert set(dense.asked) == set(bm25.asked) == {4}


def test_a_wrong_top_k_is_an_error() -> None:
    with pytest.raises(ValueError, match="top_k"):
        HybridRetriever([FixedRetriever("A")], chunk_count=1, rrf_k=60).retrieve("سؤال", 0)


class SameVectorEmbedder:
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, place / 10] for place in range(len(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def test_the_config_chooses_the_search_and_the_stored_text_is_unchanged(tmp_path: Path) -> None:
    chunks = [Chunk("a", 0, 5, "حضور", []), Chunk("a", 9, 20, "أُنذِر الطالب", ["المادة 1"]), Chunk("b", 0, 3, "رسوم", [])]
    embedder = SameVectorEmbedder()
    index_chunks(database := open_database(tmp_path / "chroma"), DENSE_CONFIG, chunks, embedder)
    collection = open_collection(database, HYBRID_CONFIG)  # both configs share one collection

    dense = build_retriever(DENSE_CONFIG, collection, embedder)
    hybrid = build_retriever(HYBRID_CONFIG, collection, embedder)
    assert isinstance(dense, DenseRetriever)
    assert dense.retrieve("انذر", 3)[0].text == "حضور"
    best = hybrid.retrieve("انذر", 3)[0]
    assert (best.text, best.articles) == ("أُنذِر الطالب", ["المادة 1"])
    assert stored_chunks(collection) == chunks


@pytest.mark.parametrize("name", FROZEN)
def test_the_frozen_files_have_not_changed(name: str) -> None:
    text = (RESULTS_DIR.parent / name).read_text(encoding="utf-8")  # as text, because Git can change line endings
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == FROZEN[name]


def test_the_tuned_config_only_changes_the_word_rule() -> None:
    assert TUNED_CONFIG == replace(HYBRID_CONFIG, hybrid=replace(HYBRID_CONFIG.hybrid, bm25_words="standard"))


def test_the_hybrid_config_only_adds_the_hybrid_section(tmp_path: Path) -> None:
    assert HYBRID_CONFIG.hybrid == HybridConfig(bm25_k1=1.5, bm25_b=0.75, rrf_k=60)
    assert replace(HYBRID_CONFIG, hybrid=None) == DENSE_CONFIG
    path = tmp_path / "printed.yaml"
    path.write_text(describe(HYBRID_CONFIG), encoding="utf-8")
    assert load_config(path) == HYBRID_CONFIG


@pytest.mark.parametrize(
    "hybrid",
    [None, {"rrf_k": 60}, {"bm25_k1": 0.0, "bm25_b": 0.75, "rrf_k": 60}, {"bm25_k1": 1.5, "bm25_b": 1.1, "rrf_k": 60}, {"bm25_k1": 1.5, "bm25_b": 0.75, "rrf_k": 0}],
)
def test_a_wrong_hybrid_section_is_an_error(tmp_path: Path, hybrid: dict | None) -> None:
    values = yaml.safe_load((CONFIGS_DIR / f"{HYBRID}.yaml").read_text(encoding="utf-8")) | {"hybrid": hybrid}
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def save_example(folder: Path) -> dict[str, str]:
    """Save a small made-up result: q1 improves from rank 7 to 1, q2 gets worse from 1 to 2, q3 is equal."""
    class OneTokenCounter:
        def count(self, text: str) -> int:
            return 250  # 6 chunks fit in the budget

    evidence = [Evidence("X", 0, 1, "X")]
    languages = {"q1": "ar", "q2": "en", "q3": "en"}
    questions = [Question(name, f"text {name}", language, True, "", evidence) for name, language in languages.items()]

    class ByQuestion:
        def __init__(self, orders: dict[str, str]) -> None:
            self.orders = orders

        def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
            return ranking(self.orders.get(question, "ABCDEFX"))[:top_k]

    orders = {
        DENSE: {"text q1": "ABCDEFX", "text q2": "XABCDEF", "text q3": "AXBCDEF"},
        HYBRID: {"text q1": "XABCDEF", "text q2": "AXBCDEF", "text q3": "BXACDEF"},
        TUNED: {"text q1": "XABCDEF", "text q2": "XABCDEF", "text q3": "AXBCDEF"},
    }
    for name, config in ((DENSE, DENSE_CONFIG), (HYBRID, HYBRID_CONFIG), (TUNED, TUNED_CONFIG)):
        evaluate(name, config, questions, ByQuestion(orders[name]), OneTokenCounter(), 7, folder)
    return {question.id: question.question for question in questions}


def test_the_report_lists_what_improved_and_got_worse(tmp_path: Path) -> None:
    report = make_report(tmp_path, save_example(tmp_path))
    report, tuned = report.split("## Hybrid with the fix (TUNED after seeing the failures), minus dense")
    assert TUNED_WARNING in report
    assert "### Improved (1)" in tuned and "### Got worse (0)\n\nNone." in tuned
    assert "- ar_ar: 1 improved, 0 got worse, 0 stayed the same" in report
    assert "- en_ar: 0 improved, 1 got worse, 1 stayed the same" in report
    improved, worse = report.split("### Improved (1)")[1].split("### Got worse (1)")
    assert "| q1 | ar_ar | 7 | 1 | gained | gained | text q1 |" in improved
    assert "| q2 | en_ar | 1 | 2 | same | same | text q2 |" in worse
    assert "q3" not in improved + worse


def test_different_questions_cannot_be_compared(tmp_path: Path) -> None:
    save_example(tmp_path)
    path = tmp_path / "per_question" / f"{HYBRID}.csv"
    write_csv(path, read_csv(path)[:2])
    with pytest.raises(ValueError, match="same questions"):
        load_pairs(tmp_path)


@pytest.mark.parametrize("name", [HYBRID, TUNED])
def test_the_saved_hybrid_row_agrees_with_its_questions(name: str) -> None:
    # The run needs the GPU, so this checks the files that the real run saved.
    [row] = [row for row in read_csv(RESULTS_DIR / "retrieval.csv") if row["config"] == name]
    lines = read_csv(RESULTS_DIR / "per_question" / f"{name}.csv")
    assert [row[f"{group}_questions"] for group in ("all", "ar_ar", "en_ar")] == ["40", "24", "16"]
    columns = {"hit_rate_1500": "hit_1500", "hit_rate_at_5": "hit_at_5", "mrr": "reciprocal_rank"}
    for group in ("all", "ar_ar", "en_ar"):
        for score, column in columns.items():
            estimate = bootstrap([float(line[column]) for line in lines if group in ("all", line["pair"])])
            saved = [float(row[f"{group}_{score}{end}"]) for end in ("", "_low", "_high")]
            assert all(math.isclose(a, b, abs_tol=0.00005001) for a, b in zip(saved, (estimate.mean, estimate.low, estimate.high)))


def test_the_saved_report_is_up_to_date() -> None:
    texts = {question.id: question.question for question in load_questions(QUESTIONS_FILE)}
    assert (RESULTS_DIR / REPORT).read_text(encoding="utf-8") == make_report(RESULTS_DIR, texts)


def test_the_saved_report_of_the_new_questions_is_up_to_date() -> None:
    path, folder = QUESTION_SETS["new"]
    texts = {question.id: question.question for question in load_questions(path)}
    assert (folder / REPORT).read_text(encoding="utf-8") == make_new_report(folder, texts)
