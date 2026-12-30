"""Run one setup on the test questions and save its scores.

One YAML config gives one row in results/retrieval.csv, and one line for each question in
results/per_question/. Running a config again replaces its row. Nothing here needs an LLM.

Usage: python -m src.evaluate --config configs/bge_m3_256.yaml
       python -m src.evaluate --config configs/bge_m3_256.yaml --questions new
"""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from chromadb.api.models.Collection import Collection

from src.build_test_set import EVAL_DIR, FILES, NEW_FILE, Evidence, Question
from src.chunk import BgeM3TokenCounter, Chunk, TokenCounter, load_clean_texts
from src.config import Config, describe, load_config
from src.embed import SentenceTransformerEmbedder
from src.index import chunk_id, make_chunks, open_database
from src.metrics import QuestionScore, Summary, score_question, summarize, timed_retrieve
from src.rerank import build_search
from src.retrieve import Retriever, open_collection

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
QUESTIONS_FILE = EVAL_DIR / FILES["questions_draft.csv"]
# --questions -> the questions, and the folder of their results. Scores of different questions
# cannot be compared, so the new ones never go into the same file.
QUESTION_SETS = {
    "test": (QUESTIONS_FILE, RESULTS_DIR),
    "new": (EVAL_DIR / NEW_FILE, RESULTS_DIR / "new_questions"),
}

# Question language -> language pair. All documents are Arabic, so there are only two pairs.
PAIRS = {"ar": "ar_ar", "en": "en_ar"}
WARM_UP = "سؤال للتجربة"  # not a test question, so no test question is searched twice

Row = dict[str, str | int | float]


def load_questions(path: Path) -> list[Question]:
    """Read the questions that src.build_test_set saved."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        Question(**{**values, "evidence": [Evidence(**passage) for passage in values["evidence"]]})
        for values in map(json.loads, lines)
    ]


def check_evidence(questions: Sequence[Question], texts: dict[str, str]) -> None:
    """Stop if evidence is not at its position. Wrong positions would look like bad searches."""
    for question in questions:
        for passage in question.evidence:
            if texts.get(passage.doc_id, "")[passage.start : passage.end] != passage.text:
                raise ValueError(f"{question.id}: evidence is not in {passage.doc_id}. Run src.build_test_set again.")


def check_index(collection: Collection, chunks: Sequence[Chunk]) -> None:
    """Stop if the index was made from other text or other chunks than we have now."""
    stored = collection.get(include=["documents"])
    if dict(zip(stored["ids"], stored["documents"])) != {chunk_id(chunk): chunk.text for chunk in chunks}:
        raise ValueError(f"Collection {collection.name} is out of date. Run python -m src.index with this config again.")


def score_questions(
    questions: Sequence[Question], retriever: Retriever, counter: TokenCounter, chunk_count: int
) -> list[QuestionScore]:
    """Search and score each question, using the ranking of all chunks."""
    # The first search after loading a model can be slower, and would spoil the latency.
    retriever.retrieve(WARM_UP, chunk_count)
    scores = []
    for question in questions:
        chunks, seconds = timed_retrieve(retriever, question.question, chunk_count)
        # Chroma's search is approximate, so it could leave chunks out without an error.
        if len({chunk_id(chunk) for chunk in chunks}) != chunk_count:
            raise ValueError(f"{question.id}: the search did not return all {chunk_count} chunks")
        scores.append(score_question(question, chunks, seconds, counter))
    return scores


def quality_columns(group: str, summary: Summary) -> Row:
    """Return the scores of one group of questions, each with its 95% interval."""
    estimates = {
        "hit_rate_1500": summary.hit_rate_at_budget,
        "hit_rate_at_5": summary.hit_rate_at_5,
        "mrr": summary.mrr,
    }
    row: Row = {f"{group}_questions": summary.questions}
    for name, estimate in estimates.items():
        row[f"{group}_{name}"] = round(estimate.mean, 4)
        row[f"{group}_{name}_low"] = round(estimate.low, 4)
        row[f"{group}_{name}_high"] = round(estimate.high, 4)
    return row


def summary_row(name: str, config: Config, questions: Sequence[Question], scores: Sequence[QuestionScore]) -> Row:
    """Return the results row of one setup: all questions first, then each language pair."""
    everything = summarize(scores)
    row: Row = {
        "config": name,
        "model": config.embedding.model,
        "revision": config.embedding.revision,
        "chunk_size": config.chunk_size,
        **quality_columns("all", everything),
    }
    for language, pair in PAIRS.items():
        group = [score for question, score in zip(questions, scores) if question.language == language]
        row |= quality_columns(pair, summarize(group))
    row["median_seconds"] = round(everything.median_seconds, 4)
    row["p95_seconds"] = round(everything.p95_seconds, 4)
    return row


def question_rows(questions: Sequence[Question], scores: Sequence[QuestionScore]) -> list[Row]:
    """Return one line per question, not rounded, so the summary can be worked out again."""
    return [
        {
            "id": score.question_id,
            "pair": PAIRS[question.language],
            "hit_1500": int(score.hit_at_budget),
            "hit_at_5": int(score.hit_at_5),
            "reciprocal_rank": score.reciprocal_rank,
            "seconds": round(score.seconds, 4),
        }
        for question, score in zip(questions, scores)
    ]


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    """Write the rows with a header, replacing the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_summary(path: Path, row: Row) -> None:
    """Add the row, or replace the row of the same config. Other rows stay as they are."""
    rows: list[Row] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        if reader.fieldnames != list(row):
            raise ValueError(f"{path.name} has other columns than this version writes. Nothing was changed.")
    names = [saved["config"] for saved in rows]
    if row["config"] in names:
        rows[names.index(row["config"])] = row
    else:
        rows.append(row)
    write_csv(path, rows)


def evaluate(
    name: str,
    config: Config,
    questions: Sequence[Question],
    retriever: Retriever,
    counter: TokenCounter,
    chunk_count: int,
    folder: Path = RESULTS_DIR,
) -> Row:
    """Score one setup on the answerable questions, save both files and return the row.

    Unanswerable questions have no evidence to find. S16 uses them to test refusals.
    """
    answerable = [question for question in questions if question.answerable]
    scores = score_questions(answerable, retriever, counter, chunk_count)
    row = summary_row(name, config, answerable, scores)
    save_summary(folder / "retrieval.csv", row)  # first, because it can refuse
    write_csv(folder / "per_question" / f"{name}.csv", question_rows(answerable, scores))
    return row


def format_row(row: Row) -> str:
    """Return the scores as a small table for the screen."""
    lines = [f"{'':8}{'questions':>10}{'hit@1500 tokens':>24}{'hit@5':>24}{'MRR':>24}"]
    for group in ("all", *PAIRS.values()):
        cells = [
            f"{row[f'{group}_{name}']:.3f} ({row[f'{group}_{name}_low']:.3f}-{row[f'{group}_{name}_high']:.3f})"
            for name in ("hit_rate_1500", "hit_rate_at_5", "mrr")
        ]
        lines.append(f"{group:8}{row[f'{group}_questions']:>10}" + "".join(f"{cell:>24}" for cell in cells))
    lines.append(f"Latency: median {row['median_seconds']:.3f} s, 95% within {row['p95_seconds']:.3f} s")
    return "\n".join(lines)


def main() -> int:
    """Evaluate the setup in one YAML file. The file name is the name of its results row."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Score one setup on the test questions")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--questions", choices=QUESTION_SETS, default="test")
    arguments = parser.parse_args()
    path = arguments.config
    questions_file, folder = QUESTION_SETS[arguments.questions]
    config = load_config(path)
    print(describe(config), flush=True)

    questions = load_questions(questions_file)
    check_evidence(questions, load_clean_texts())
    collection = open_collection(open_database(), config)
    chunks = make_chunks(config)
    check_index(collection, chunks)
    embedder = SentenceTransformerEmbedder(config.embedding)
    retriever = build_search(config, collection, embedder)
    row = evaluate(path.stem, config, questions, retriever, BgeM3TokenCounter(), len(chunks), folder)

    print(f"\nDevice: {embedder.device}, chunks ranked: {len(chunks)}")
    print(format_row(row))
    print(f"\nSaved the row {path.stem} in retrieval.csv and per_question/ of {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
