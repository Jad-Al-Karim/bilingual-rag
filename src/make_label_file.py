"""Choose 30 answers for the owner to label, and write eval/human_labels.csv.

The choice uses only the setup, the language and a fixed random seed. This module never reads the
judge's results, so the file cannot give a hint about them. The names of the setups are in a
separate key file, because knowing the setup could change a label.

Usage: python -m src.make_label_file
"""

import csv
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.build_test_set import EVAL_DIR, Question
from src.chunk import load_clean_texts
from src.evaluate import QUESTIONS_FILE, load_questions
from src.experiment_c import ANSWERS_DIR, NO_RETRIEVAL, SETUPS, load_answers
from src.generate import load_titles
from src.judge import article_around

LABELS_FILE = EVAL_DIR / "human_labels.csv"
KEY_FILE = EVAL_DIR / "human_labels_key.csv"
LABEL_COLUMNS = ("human_faithfulness", "human_correctness")
SEED = 17
# setup -> how many (Arabic, English) answers. The worst setup and the one without retrieval have
# more than a quarter each, because a check with only good answers would say little about the judge.
QUOTAS = {"worst": (5, 4), NO_RETRIEVAL: (4, 4), "best": (5, 2), "best_rerank": (4, 2)}

Row = dict[str, Any]


def choose(answers: Mapping[str, Sequence[Row]], seed: int = SEED) -> list[Row]:
    """Pick answers to 30 different questions, in random order.

    Refusals are left out, because the judge did not score them. So are answers to questions that
    the documents do not answer, because there is no right answer to compare with.
    """
    generator = random.Random(seed)
    chosen: list[Row] = []
    for setup, quota in QUOTAS.items():
        for language, number in zip(("ar", "en"), quota):
            used = {row["id"] for row in chosen}
            possible = [
                row
                for row in answers[setup]
                if row["found"] and row["answerable"] and row["language"] == language and row["id"] not in used
            ]
            chosen += generator.sample(possible, number)
    generator.shuffle(chosen)
    return chosen


def label_row(label_id: str, row: Row, question: Question, texts: Mapping[str, str], titles: Mapping[str, str]) -> Row:
    """Return what the owner sees: the same texts that the judge had, and two empty columns."""
    passages = "\n\n".join(
        f"[{number}] {titles[c['doc_id']]}\n{texts[c['doc_id']][c['start'] : c['end']].strip()}"
        for number, c in enumerate(row["chunks"], start=1)
    )
    return {
        "label_id": label_id,
        "human_faithfulness": "",
        "human_correctness": "",
        "question": question.question,
        "answer": row["answer"],
        "reference_answer": question.reference_answer,
        "article": "\n\n".join(article_around(passage, texts[passage.doc_id]) for passage in question.evidence),
        "passages": passages or "NO PASSAGES",
    }


def make_files() -> tuple[list[Row], list[Row]]:
    """Return the lines to label, and the key that says which answer each one is."""
    questions = {question.id: question for question in load_questions(QUESTIONS_FILE)}
    texts, titles = load_clean_texts(), load_titles()
    chosen = choose({setup: load_answers(ANSWERS_DIR / f"{setup}.jsonl") for setup in SETUPS})
    names = [f"a{number:02}" for number in range(1, len(chosen) + 1)]
    labels = [label_row(name, row, questions[row["id"]], texts, titles) for name, row in zip(names, chosen)]
    key = [{"label_id": name, "setup": row["setup"], "id": row["id"]} for name, row in zip(names, chosen)]
    return labels, key


def has_labels(path: Path) -> bool:
    """Return whether somebody has already written a label in the file."""
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        return any((row.get(column) or "").strip() for row in csv.DictReader(file) for column in LABEL_COLUMNS)


def write_for_excel(path: Path, rows: Sequence[Row]) -> None:
    """Write a CSV that Excel opens with the right Arabic letters, which needs a mark at the start."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Write both files, but never over labels that are already there."""
    sys.stdout.reconfigure(encoding="utf-8")
    if has_labels(LABELS_FILE):
        print(f"{LABELS_FILE.name} already has labels. Nothing was changed.")
        return 1
    labels, key = make_files()
    write_for_excel(LABELS_FILE, labels)
    write_for_excel(KEY_FILE, key)
    print(f"Wrote {len(labels)} answers to label in {LABELS_FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
