"""Ask questions, and count how often the article could not be found from the quote.

It uses the tuning questions, so the prompt is never changed because of a test question.
It calls the LLM, except for replies that are already in the cache.

Usage: python -m src.measure_quotes --config configs/best.yaml
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from src.build_test_set import EVAL_DIR, Question
from src.citations import CHECKS, FOUND, only_articles
from src.config import load_config
from src.evaluate import RESULTS_DIR, load_questions, write_csv
from src.pipeline import Answer, load_pipeline

TUNING_FILE = EVAL_DIR / "tuning.jsonl"
RESULT_FILE = "citation_quotes.csv"

Row = dict[str, str | int]


def rows_for(question: Question, result: Answer) -> list[Row]:
    """Return one line per citation, or one line without a citation for a "not found" reply."""
    base: Row = {"id": question.id, "language": question.language, "found": int(result.found)}
    if not result.citations:
        return [base | {"check": "", "articles_in_chunk": "", "cited": "", "quote": ""}]
    return [
        base
        | {
            "check": citation.quote_check,
            "articles_in_chunk": len(only_articles(citation.chunk.articles)),
            "cited": citation.label(),
            "quote": citation.quote,
        }
        for citation in result.citations
    ]


def summarize_checks(rows: Sequence[Row]) -> str:
    """Return how many citations had each result, and how often the fallback was used."""
    counts = Counter(row["check"] for row in rows if row["check"])
    total = sum(counts.values())
    fallback = total - counts[FOUND]
    several = sum(bool(row["check"]) and row["check"] != FOUND and row["articles_in_chunk"] > 1 for row in rows)
    return (
        f"Citations: {total}. " + ", ".join(f"{check}: {counts[check]}" for check in CHECKS) + "\n"
        f"Fallback used: {fallback} of {total}. In {several} of them the chunk has more than one article."
    )


def main() -> int:
    """Answer the tuning questions, save one line per citation and print the counts."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Count how often a quote does not give the article")
    parser.add_argument("--config", type=Path, required=True)
    pipeline = load_pipeline(load_config(parser.parse_args().config))
    rows: list[Row] = []
    for question in load_questions(TUNING_FILE):
        new = rows_for(question, pipeline.answer(question.question))
        rows += new
        for row in new:
            print(f"{row['id']} {row['language']} {row['check'] or 'no answer'}: {row['cited']}", flush=True)
    write_csv(RESULTS_DIR / RESULT_FILE, rows)
    print(summarize_checks(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
