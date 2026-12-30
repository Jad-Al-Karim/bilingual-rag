"""One config must give one results row, and the same quality scores each time."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from src.build_test_set import Evidence, Question, save
from src.chunk import Chunk, load_clean_texts
from src.config import load_config
from src.evaluate import (
    QUESTIONS_FILE,
    QUESTION_SETS,
    RESULTS_DIR,
    WARM_UP,
    check_evidence,
    check_index,
    evaluate,
    load_questions,
    save_summary,
)
from src.index import index_chunks, open_database
from src.metrics import bootstrap
from src.retrieve import RetrievedChunk

CONFIG = load_config(RESULTS_DIR.parent / "configs" / "bge_m3_256.yaml")

# Three chunks of 1,000 "tokens", so only the first one fits in the budget of 1,500.
CHUNKS = [RetrievedChunk("a", start, start + 10, "w " * 1000, [], 0.5) for start in (0, 10, 20)]


def question(name: str, language: str, start: int | None) -> Question:
    """A question whose evidence is one of the chunks above, or an unanswerable one."""
    evidence = [] if start is None else [Evidence("a", start, start + 10, "abcdefghij")]
    return Question(name, f"question {name}", language, start is not None, "", evidence)


# By hand, with the chunks always in the order 0, 10, 20:
#   q1 ar  rank 1  budget hit      1/1
#   q2 ar  rank 2  no budget hit   1/2
#   q3 en  rank 3  no budget hit   1/3
# All: hit-rate 1/3, hit@5 1, MRR 11/18. Arabic: 1/2, 1, 3/4. English: 0, 1, 1/3.
QUESTIONS = [
    question("q1", "ar", 0),
    question("q2", "ar", 10),
    question("q3", "en", 20),
    question("q4", "en", None),
]


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split())


class FixedRetriever:
    """Always return the same chunks, and remember what was asked."""

    def __init__(self, chunks: list[RetrievedChunk] = CHUNKS) -> None:
        self.chunks = chunks
        self.asked: list[tuple[str, int]] = []

    def retrieve(self, question: str, top_k: int) -> list[RetrievedChunk]:
        self.asked.append((question, top_k))
        return self.chunks[:top_k]


def run(folder: Path, name: str = "setup", retriever: FixedRetriever | None = None) -> dict:
    return evaluate(name, CONFIG, QUESTIONS, retriever or FixedRetriever(), WordCounter(), len(CHUNKS), folder)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def without_time(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{name: value for name, value in row.items() if "seconds" not in name} for row in rows]


def test_the_row_matches_the_example_and_its_language_pairs(tmp_path: Path) -> None:
    row = run(tmp_path)
    assert (row["config"], row["model"], row["chunk_size"]) == ("setup", "BAAI/bge-m3", 256)
    scores = ("questions", "hit_rate_1500", "hit_rate_at_5", "mrr")
    assert [row[f"all_{name}"] for name in scores] == [3, 0.3333, 1, 0.6111]
    assert [row[f"ar_ar_{name}"] for name in scores] == [2, 0.5, 1, 0.75]
    assert [row[f"en_ar_{name}"] for name in scores] == [1, 0, 1, 0.3333]


def test_there_is_one_line_per_answerable_question(tmp_path: Path) -> None:
    run(tmp_path)
    rows = read(tmp_path / "per_question" / "setup.csv")
    assert [(row["id"], row["pair"], row["hit_1500"], row["hit_at_5"]) for row in rows] == [
        ("q1", "ar_ar", "1", "1"),
        ("q2", "ar_ar", "0", "1"),
        ("q3", "en_ar", "0", "1"),
    ]
    assert [float(row["reciprocal_rank"]) for row in rows] == [1, 1 / 2, 1 / 3]


def test_running_twice_keeps_one_row_with_the_same_quality(tmp_path: Path) -> None:
    files = [tmp_path / "retrieval.csv", tmp_path / "per_question" / "setup.csv"]
    run(tmp_path)
    first = [without_time(read(path)) for path in files]
    run(tmp_path)
    assert [without_time(read(path)) for path in files] == first
    assert len(first[0]) == 1


def test_another_config_adds_a_row_and_a_rerun_keeps_the_order(tmp_path: Path) -> None:
    for name in ("one", "two", "one"):
        run(tmp_path, name)
    assert [row["config"] for row in read(tmp_path / "retrieval.csv")] == ["one", "two"]


def test_it_warms_up_once_and_asks_for_all_chunks(tmp_path: Path) -> None:
    retriever = FixedRetriever()
    run(tmp_path, retriever=retriever)
    assert retriever.asked == [(text, 3) for text in (WARM_UP, "question q1", "question q2", "question q3")]


@pytest.mark.parametrize("chunks", [CHUNKS[:2], [CHUNKS[0], CHUNKS[0], CHUNKS[1]]])
def test_an_incomplete_ranking_is_refused_and_nothing_is_saved(tmp_path: Path, chunks: list[RetrievedChunk]) -> None:
    with pytest.raises(ValueError, match="did not return all 3 chunks"):
        run(tmp_path, retriever=FixedRetriever(chunks))
    assert list(tmp_path.iterdir()) == []


def test_a_results_file_with_other_columns_is_not_changed(tmp_path: Path) -> None:
    path = tmp_path / "retrieval.csv"
    path.write_text("config,score\nold,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="other columns"):
        save_summary(path, {"config": "new", "mrr": 1.0})
    assert path.read_text(encoding="utf-8") == "config,score\nold,1\n"


def test_questions_are_read_back_as_they_were_saved(tmp_path: Path) -> None:
    save(QUESTIONS, tmp_path / "questions.jsonl")
    assert load_questions(tmp_path / "questions.jsonl") == QUESTIONS


def test_evidence_that_is_not_at_its_position_is_refused() -> None:
    check_evidence(QUESTIONS[:1], {"a": "abcdefghij"})
    for texts in ({"a": "Xabcdefghij"}, {}):
        with pytest.raises(ValueError, match="q1: evidence is not in a"):
            check_evidence(QUESTIONS[:1], texts)


def test_an_index_of_other_chunks_is_refused(tmp_path: Path) -> None:
    class ConstantEmbedder:
        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    chunks = [Chunk("a", 0, 3, "one", []), Chunk("a", 4, 7, "two", [])]
    collection = index_chunks(open_database(tmp_path / "chroma"), CONFIG, chunks, ConstantEmbedder())
    check_index(collection, chunks)
    for other in (chunks[:1], [chunks[0], replace(chunks[1], text="new")]):
        with pytest.raises(ValueError, match="out of date"):
            check_index(collection, other)


def test_the_real_questions_match_the_frozen_text() -> None:
    questions = load_questions(QUESTIONS_FILE)
    check_evidence(questions, load_clean_texts())
    assert sum(question.answerable for question in questions) == 40


def test_the_new_questions_match_the_text_and_have_their_own_results() -> None:
    path, folder = QUESTION_SETS["new"]
    questions = load_questions(path)
    check_evidence(questions, load_clean_texts())
    assert folder != RESULTS_DIR
    for name in ("bge_m3_256", "bge_m3_256_hybrid_tuned"):
        assert [line["id"] for line in read(folder / "per_question" / f"{name}.csv")] == [q.id for q in questions if q.answerable]


def test_the_saved_bge_m3_row_agrees_with_its_questions() -> None:
    # The run needs the GPU, so this checks the files that the real run saved.
    [row] = [row for row in read(RESULTS_DIR / "retrieval.csv") if row["config"] == "bge_m3_256"]
    lines = read(RESULTS_DIR / "per_question" / "bge_m3_256.csv")
    answerable = [question.id for question in load_questions(QUESTIONS_FILE) if question.answerable]
    assert [line["id"] for line in lines] == answerable
    assert [row[f"{group}_questions"] for group in ("all", "ar_ar", "en_ar")] == ["40", "24", "16"]
    columns = {"hit_rate_1500": "hit_1500", "hit_rate_at_5": "hit_at_5", "mrr": "reciprocal_rank"}
    for group in ("all", "ar_ar", "en_ar"):
        for name, column in columns.items():
            estimate = bootstrap([float(line[column]) for line in lines if group in ("all", line["pair"])])
            saved = [float(row[f"{group}_{name}{end}"]) for end in ("", "_low", "_high")]
            assert saved == pytest.approx([estimate.mean, estimate.low, estimate.high], abs=0.00005001)
