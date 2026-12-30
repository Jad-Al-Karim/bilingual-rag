"""The converter must find every mistake a person can make in a draft. All examples are made up."""

import csv
import json
from pathlib import Path

import pytest

from src import build_test_set
from src.build_test_set import COLUMNS, EVAL_DIR, build, main

TEXTS = {
    "library": "المادة 1: يستعير الطالب خمسة كتب.\nالمادة 2: يعيد الطالب الكتب\nخلال أسبوع.\nالمادة 3: يعيد الطالب البطاقة.",
    "guide": "الحد الأعلى للاستعارة خمسة كتب.",
}
ARABIC = ["q1", "كم كتاباً أستعير؟", "ar", "yes", "خمسة", "library", "يستعير الطالب خمسة كتب"]
ENGLISH = ["q2", "When do I return books?", "en", "yes", "In a week", "library", "يعيد الطالب الكتب\nخلال أسبوع"]
UNANSWERABLE = ["q3", "Who won the cup?", "en", "no", "", "", ""]
TUNING = ["t1", "ماذا أعيد؟", "ar", "yes", "البطاقة", "library", "يعيد الطالب البطاقة"]


def write(path: Path, rows: list[list[str]], encoding: str = "utf-8-sig", delimiter: str = ",") -> None:
    with path.open("w", encoding=encoding, newline="") as file:
        csv.writer(file, delimiter=delimiter).writerows([COLUMNS, *rows])


def run(folder: Path, test: list[list[str]], tuning: list[list[str]] | None = None, full: bool = False) -> list[str]:
    write(folder / "questions_draft.csv", test)
    write(folder / "tuning_draft.csv", tuning or [])
    return build(folder, TEXTS, full)


def saved(folder: Path, name: str = "questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]


def changed(row: list[str], **values: str) -> list[str]:
    return [values.get(name, old) for name, old in zip(COLUMNS, row)]


def many(row: list[str], count: int, prefix: str) -> list[list[str]]:
    return [changed(row, id=f"{prefix}{n}", question=f"{row[1]} {prefix} {n}") for n in range(count)]


def test_the_saved_positions_return_the_exact_evidence(tmp_path: Path) -> None:
    assert run(tmp_path, [ARABIC, ENGLISH, UNANSWERABLE], [TUNING]) == []
    arabic, english, unanswerable = saved(tmp_path)
    for question, row in ((arabic, ARABIC), (english, ENGLISH)):
        evidence = question["evidence"][0]
        assert TEXTS[evidence["doc_id"]][evidence["start"] : evidence["end"]] == evidence["text"] == row[6]
    assert arabic["evidence"][0]["start"] == len("المادة 1: ")
    assert (arabic["question"], arabic["language"], arabic["answerable"]) == (ARABIC[1], "ar", True)
    assert (unanswerable["answerable"], unanswerable["evidence"]) == (False, [])
    assert [question["id"] for question in saved(tmp_path, "tuning.jsonl")] == ["t1"]


def test_a_question_can_have_more_than_one_evidence_passage(tmp_path: Path) -> None:
    second = ["q1", "", "", "", "", "guide", "الحد الأعلى للاستعارة خمسة كتب"]
    assert run(tmp_path, [ARABIC, ENGLISH, second]) == []
    questions = saved(tmp_path)
    assert [question["id"] for question in questions] == ["q1", "q2"]
    assert [evidence["doc_id"] for evidence in questions[0]["evidence"]] == ["library", "guide"]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (changed(ARABIC, evidence="يستعير الطالب ستة كتب"), "q1: evidence is missing from library"),
        (changed(ARABIC, doc_id="guide"), "q1: evidence is missing from guide"),
        (changed(ARABIC, evidence="يعيد الطالب"), "q1: evidence is repeated 2 times in library"),
        (changed(ENGLISH, evidence="يعيد الطالب الكتب خلال أسبوع"), "q2: evidence differs from library only in spaces"),
        (changed(ARABIC, doc_id="library.txt"), "q1: unknown doc_id 'library.txt'"),
        (changed(ARABIC, evidence=""), "q1: an answerable question needs doc_id and evidence"),
        (changed(ARABIC, reference_answer=""), "q1: an answerable question needs a reference_answer"),
        (changed(ARABIC, question=""), "q1: question is empty"),
        (changed(ARABIC, language="arabic"), "q1: language must be ar or en"),
        (changed(ARABIC, language="en"), "q1: language is en, but the question has no letters"),
        (changed(ARABIC, question="?? ????? ??????"), "q1: language is ar, but the question has no letters"),
        (changed(ARABIC, answerable="maybe"), "q1: answerable must be yes or no"),
        (changed(UNANSWERABLE, doc_id="library"), "q3: an unanswerable question must have an empty"),
        (changed(ARABIC, id=""), "a row has no id"),
    ],
)
def test_each_mistake_is_reported_and_nothing_is_saved(tmp_path: Path, row: list[str], message: str) -> None:
    errors = run(tmp_path, [row])
    assert len(errors) == 1 and errors[0].startswith(message)
    assert not (tmp_path / "questions.jsonl").exists()


def test_all_mistakes_are_reported_together(tmp_path: Path) -> None:
    errors = run(tmp_path, [changed(ARABIC, evidence="خطأ"), changed(ENGLISH, language="")], [changed(TUNING, doc_id="x")])
    assert [error.split(":")[0] for error in errors] == ["q1", "q2", "t1"]


def test_an_error_keeps_the_last_good_files(tmp_path: Path) -> None:
    run(tmp_path, [ARABIC])
    assert run(tmp_path, [changed(ARABIC, evidence="خطأ")])
    assert saved(tmp_path)[0]["evidence"][0]["text"] == ARABIC[6]


def test_empty_drafts_are_explained(tmp_path: Path) -> None:
    assert run(tmp_path, [])[0].startswith("there are no questions yet")
    assert not (tmp_path / "questions.jsonl").exists()


def test_one_id_for_two_questions_is_an_error(tmp_path: Path) -> None:
    errors = run(tmp_path, [ARABIC, changed(ENGLISH, id="q1")])
    assert len(errors) == 1 and "two different questions" in errors[0]


def test_the_same_evidence_twice_is_an_error(tmp_path: Path) -> None:
    assert run(tmp_path, [ARABIC, ARABIC]) == ["q1: the same evidence is listed twice"]


def test_a_test_question_cannot_be_a_tuning_question(tmp_path: Path) -> None:
    same = changed(ENGLISH, id="t2", question="when do I return  books")
    assert run(tmp_path, [ENGLISH], [same]) == ["t2: the same question as q2"]
    assert run(tmp_path, [ENGLISH], [changed(TUNING, id="q2")]) == ["q2: this id is in both files"]


def test_new_questions_get_their_own_file_and_the_same_checks(tmp_path: Path) -> None:
    new = changed(ENGLISH, id="n1")
    write(tmp_path / "new_questions_draft.csv", [new])
    assert run(tmp_path, [ARABIC], [TUNING]) == []
    assert [question["id"] for question in saved(tmp_path, "new_questions.jsonl")] == ["n1"]
    assert [question["id"] for question in saved(tmp_path)] == ["q1"]
    assert run(tmp_path, [ENGLISH]) == ["n1: the same question as q2"]
    write(tmp_path / "new_questions_draft.csv", [changed(new, evidence="خطأ")])
    assert run(tmp_path, [ARABIC])[0].startswith("n1: evidence is missing from library")


def test_the_check_needs_the_numbers_in_the_plan(tmp_path: Path) -> None:
    test = many(ARABIC, 24, "a") + many(ENGLISH, 16, "e") + many(UNANSWERABLE, 10, "u")
    tuning = many(TUNING, 10, "t")
    assert run(tmp_path, test, tuning, full=True) == []
    assert run(tmp_path, test[1:], tuning, full=True) == ["test questions: 23 Arabic, but the plan needs 24"]
    assert run(tmp_path, test, tuning[1:], full=True) == ["tuning questions: 9, but the plan needs 10"]
    assert run(tmp_path, test[1:], tuning[1:]) == []


@pytest.mark.parametrize(("encoding", "delimiter"), [("utf-8", ","), ("utf-8-sig", ";")])
def test_other_ways_of_saving_the_file_work(tmp_path: Path, encoding: str, delimiter: str) -> None:
    write(tmp_path / "tuning_draft.csv", [])
    write(tmp_path / "questions_draft.csv", [ARABIC, [""] * 7, ENGLISH], encoding, delimiter)
    assert build(tmp_path, TEXTS, False) == []
    assert len(saved(tmp_path)) == 2


def test_windows_line_breaks_inside_a_cell_work(tmp_path: Path) -> None:
    assert run(tmp_path, [changed(ENGLISH, evidence=ENGLISH[6].replace("\n", "\r\n"))]) == []


def test_a_file_that_cannot_be_read_is_explained(tmp_path: Path) -> None:
    write(tmp_path / "tuning_draft.csv", [])
    write(tmp_path / "questions_draft.csv", [ARABIC], encoding="cp1256")
    assert "CSV UTF-8" in build(tmp_path, TEXTS, False)[0]
    (tmp_path / "questions_draft.csv").write_text("id,question\n", encoding="utf-8")
    assert "the first row must be id,question,language" in build(tmp_path, TEXTS, False)[0]


def test_the_exit_code_says_if_there_was_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(build_test_set, "load_clean_texts", lambda: TEXTS)
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **_: None, raising=False)
    run(tmp_path, [ARABIC], [TUNING])
    assert main([], tmp_path) == 0
    assert main(["--check"], tmp_path) == 1
    assert "ERROR test questions: 1 Arabic, but the plan needs 24" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["questions_draft.csv", "tuning_draft.csv"])
def test_the_real_drafts_exist_with_the_right_columns(name: str) -> None:
    first_line = (EVAL_DIR / name).read_bytes().decode("utf-8-sig").splitlines()[0]
    assert first_line.replace(";", ",").split(",") == COLUMNS
