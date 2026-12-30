"""Measure how long dense search and reranking take per question on this machine.

Both are timed in one program, one after the other, because times of separate runs cannot be
compared. Loading the models is not counted. It writes results/rerank_times.csv.

Usage: python -m src.time_rerank --config configs/bge_m3_256_rerank.yaml
"""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from src.config import load_config
from src.embed import SentenceTransformerEmbedder
from src.evaluate import QUESTION_SETS, RESULTS_DIR, WARM_UP, Row, load_questions, write_csv
from src.hybrid import build_retriever
from src.index import open_database
from src.rerank import CrossEncoderReranker, Reranker, rerank
from src.retrieve import Retriever, open_collection

PASSES = 3
TIMES_FILE = "rerank_times.csv"


def time_question(question: str, first: Retriever, reranker: Reranker, candidates: int) -> tuple[float, float]:
    """Return the seconds of the first search, and of reranking its candidates."""
    started = time.perf_counter()
    found = first.retrieve(question, candidates)
    searched = time.perf_counter()
    rerank(question, found, reranker)  # returns plain numbers, so the GPU has finished
    return searched - started, time.perf_counter() - searched


def time_all(
    questions: Sequence[tuple[str, str, str]], first: Retriever, reranker: Reranker, candidates: int
) -> list[Row]:
    """Time each (set, id, question) in every pass. The first call is a warm-up and is not kept."""
    time_question(WARM_UP, first, reranker, candidates)
    rows: list[Row] = []
    for number in range(1, PASSES + 1):
        for set_name, question_id, text in questions:
            search, reranking = time_question(text, first, reranker, candidates)
            times = {"search_seconds": round(search, 4), "rerank_seconds": round(reranking, 4)}
            rows.append({"set": set_name, "id": question_id, "pass": number, **times})
    return rows


def main() -> int:
    """Time every answerable question of both sets."""
    parser = argparse.ArgumentParser(description="Time dense search and reranking")
    parser.add_argument("--config", type=Path, required=True)
    config = load_config(parser.parse_args().config)
    if config.rerank is None:
        parser.error("This config has no rerank section")
    first = build_retriever(config, open_collection(open_database(), config), SentenceTransformerEmbedder(config.embedding))
    reranker = CrossEncoderReranker(config.rerank)
    questions = [
        (set_name, question.id, question.question)
        for set_name, (path, _) in QUESTION_SETS.items()
        for question in load_questions(path)
        if question.answerable
    ]
    rows = time_all(questions, first, reranker, config.rerank.candidates)
    write_csv(RESULTS_DIR / TIMES_FILE, rows)
    print(f"Device: {reranker.device}. Saved {len(rows)} lines in results/{TIMES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
