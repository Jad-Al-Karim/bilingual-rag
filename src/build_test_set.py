"""Turn the question drafts into the test set, and report every mistake in them.

The questions are written by hand in CSV files. This script finds where each evidence
text is in the clean documents, because all scores compare positions. See eval/README.md.

Usage: python -m src.build_test_set          convert the questions written so far
       python -m src.build_test_set --check  also require the full number of questions
"""

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.chunk import load_clean_texts

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
# Draft -> the file made from it.
FILES = {"questions_draft.csv": "questions.jsonl", "tuning_draft.csv": "tuning.jsonl"}
# Written after the retrieval configs were frozen (S12), to test them fairly. It can be missing.
NEW_DRAFT, NEW_FILE = "new_questions_draft.csv", "new_questions.jsonl"

COLUMNS = ["id", "question", "language", "answerable", "reference_answer", "doc_id", "evidence"]
SHARED_COLUMNS = COLUMNS[1:5]  # the same for every evidence passage of one question
LETTERS = {"ar": re.compile(r"[\u0621-\u064A]"), "en": re.compile(r"[A-Za-z]")}

TEST_COUNTS = {"Arabic": 24, "English": 16, "unanswerable": 10}
TUNING_COUNT = 10

Row = dict[str, str]


@dataclass(frozen=True)
class Evidence:
    """One passage that answers the question: text == document[start:end]."""

    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Question:
    """One question. Finding any one of its evidence passages counts as a hit."""

    id: str
    question: str
    language: str
    answerable: bool
    reference_answer: str
    evidence: list[Evidence]


def read_rows(path: Path) -> list[Row]:
    """Read a draft as saved by Excel or a text editor, without its empty rows."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: not UTF-8. In Excel, save it as 'CSV UTF-8 (Comma delimited)'") from error
    text = text.replace("\r\n", "\n")  # the clean documents use \n, also inside a cell
    # In some countries Excel separates the columns with semicolons.
    delimiter = "," if "," in text.split("\n", 1)[0] else ";"
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    if reader.fieldnames != COLUMNS:
        raise ValueError(f"{path.name}: the first row must be {','.join(COLUMNS)}")
    rows = [{name: (row[name] or "").strip() for name in COLUMNS} for row in reader]
    return [row for row in rows if any(row.values())]


def find_all(text: str, part: str) -> list[int]:
    """Return every position of part in text, also when two of them overlap."""
    positions = []
    start = text.find(part)
    while start != -1:
        positions.append(start)
        start = text.find(part, start + 1)
    return positions


def find_evidence(row: Row, texts: dict[str, str]) -> Evidence | str:
    """Return the evidence with its position, or a message that says what is wrong."""
    doc_id, evidence = row["doc_id"], row["evidence"]
    if not doc_id or not evidence:
        return "an answerable question needs doc_id and evidence in each of its rows"
    if doc_id not in texts:
        return f"unknown doc_id {doc_id!r}. Use a file name from data/clean without .txt"
    positions = find_all(texts[doc_id], evidence)
    if len(positions) == 1:
        return Evidence(doc_id, positions[0], positions[0] + len(evidence), evidence)
    shown = " ".join(evidence.split())[:60]
    if positions:
        return f"evidence is repeated {len(positions)} times in {doc_id}, copy a longer passage: {shown!r}"
    if " ".join(evidence.split()) in " ".join(texts[doc_id].split()):
        return f"evidence differs from {doc_id} only in spaces or line breaks, copy it again: {shown!r}"
    return f"evidence is missing from {doc_id}: {shown!r}"


def check_fields(row: Row) -> list[str]:
    """Return what is wrong with the first row of a question, apart from its evidence."""
    errors = []
    if not row["question"]:
        errors.append("question is empty")
    if row["language"] not in LETTERS:
        errors.append(f"language must be ar or en, not {row['language']!r}")
    elif row["question"] and not LETTERS[row["language"]].search(row["question"]):
        errors.append(f"language is {row['language']}, but the question has no letters of it")
    if row["answerable"].lower() not in ("yes", "no"):
        errors.append(f"answerable must be yes or no, not {row['answerable']!r}")
    elif row["answerable"].lower() == "yes" and not row["reference_answer"]:
        errors.append("an answerable question needs a reference_answer")
    return errors


def build_question(rows: list[Row], texts: dict[str, str]) -> tuple[Question, list[str]]:
    """Join the rows of one question, and return it with its mistakes."""
    first = rows[0]
    errors = check_fields(first)
    for row in rows[1:]:
        # A different text here means that one id was used for two questions.
        if any(row[name] not in ("", first[name]) for name in SHARED_COLUMNS):
            errors.append("this id has two different questions. In an extra evidence row, fill in only id, doc_id and evidence")
    answerable = first["answerable"].lower() == "yes"
    evidence: list[Evidence] = []
    if answerable:
        for found in (find_evidence(row, texts) for row in rows):
            if isinstance(found, str):
                errors.append(found)
            elif found in evidence:
                errors.append("the same evidence is listed twice")
            else:
                evidence.append(found)
    elif first["answerable"].lower() == "no" and any(row["doc_id"] or row["evidence"] for row in rows):
        errors.append("an unanswerable question must have an empty doc_id and evidence")
    question = Question(
        first["id"], first["question"], first["language"], answerable, first["reference_answer"], evidence
    )
    return question, errors


def build_questions(rows: list[Row], texts: dict[str, str]) -> tuple[list[Question], list[str]]:
    """Build every question of one draft, and collect all mistakes instead of stopping at one."""
    by_id: dict[str, list[Row]] = {}
    errors: list[str] = []
    for row in rows:
        if row["id"]:
            by_id.setdefault(row["id"], []).append(row)
        else:
            errors.append(f"a row has no id: {(row['question'] or row['evidence'])[:60]!r}")
    questions = []
    for question_id, group in by_id.items():
        question, mistakes = build_question(group, texts)
        questions.append(question)
        errors += [f"{question_id}: {mistake}" for mistake in mistakes]
    return questions, errors


def find_duplicates(questions: list[Question]) -> list[str]:
    """Report an id or question used twice, in one draft or in several.

    A tuning question that is also a test question would make the test result look too good.
    This finds the same words only. The same question in other words must be noticed by a person.
    """
    ids = Counter(question.id for question in questions)
    errors = [f"{name}: this id is in both files" for name, count in ids.items() if count > 1]
    first_id: dict[str, str] = {}
    for question in questions:
        words = " ".join(re.findall(r"\w+", question.question.casefold()))
        if words and words in first_id:
            errors.append(f"{question.id}: the same question as {first_id[words]}")
        first_id.setdefault(words, question.id)
    return errors


def count_kinds(questions: list[Question]) -> dict[str, int]:
    """Count the questions in the three groups of the plan."""
    kinds = Counter(
        "unanswerable" if not question.answerable else "Arabic" if question.language == "ar" else "English"
        for question in questions
    )
    return {kind: kinds[kind] for kind in TEST_COUNTS}


def check_counts(test: list[Question], tuning: list[Question]) -> list[str]:
    """Compare the number of questions with docs/project-plan.md."""
    errors = [
        f"test questions: {count} {kind}, but the plan needs {TEST_COUNTS[kind]}"
        for kind, count in count_kinds(test).items()
        if count != TEST_COUNTS[kind]
    ]
    if len(tuning) != TUNING_COUNT:
        errors.append(f"tuning questions: {len(tuning)}, but the plan needs {TUNING_COUNT}")
    return errors


def save(questions: list[Question], path: Path) -> None:
    """Write one question per line."""
    lines = [json.dumps(asdict(question), ensure_ascii=False) + "\n" for question in questions]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def build(folder: Path, texts: dict[str, str], full: bool) -> list[str]:
    """Convert the drafts in the folder and return the mistakes. With a mistake, nothing is saved."""
    drafts: list[list[Question]] = []
    errors: list[str] = []
    files = FILES | ({NEW_DRAFT: NEW_FILE} if (folder / NEW_DRAFT).exists() else {})
    for draft in files:
        try:
            questions, mistakes = build_questions(read_rows(folder / draft), texts)
        except (ValueError, OSError) as error:
            questions, mistakes = [], [str(error)]
        drafts.append(questions)
        errors += mistakes
        kinds = ", ".join(f"{count} {kind}" for kind, count in count_kinds(questions).items())
        print(f"{draft}: {len(questions)} questions ({kinds})")
    test, tuning = drafts[:2]
    everything = [question for draft in drafts for question in draft]
    if not errors and not everything:
        errors.append("there are no questions yet. eval/README.md explains how to write them")
    errors += find_duplicates(everything)
    if full:
        errors += check_counts(test, tuning)
    if not errors:
        for questions, name in zip(drafts, files.values()):
            save(questions, folder / name)
    return errors


def main(arguments: list[str] | None = None, folder: Path = EVAL_DIR) -> int:
    """Convert the drafts and print the result. Return 1 if there is a mistake."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build the test set from the drafts")
    parser.add_argument("--check", action="store_true", help="require the full number of questions")
    errors = build(folder, load_clean_texts(), parser.parse_args(arguments).check)
    for error in errors:
        print(f"ERROR {error}")
    print(f"{len(errors)} errors, nothing saved" if errors else "Saved the .jsonl file of each draft")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
