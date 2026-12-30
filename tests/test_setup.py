"""Tests for the project setup: the feature list and the scripts that guard it."""

import json
import re
from pathlib import Path

import pytest

from scripts import check_human_task, check_sources, verify_feature

ROOT = Path(__file__).resolve().parent.parent
FIELDS = {
    "id", "phase", "description", "acceptance_criteria", "verify_command",
    "dependencies", "owner", "status", "notes",
}


@pytest.fixture
def features() -> list[dict]:
    return json.loads((ROOT / "feature_list.json").read_text(encoding="utf-8"))


def make_feature(**changes: object) -> dict:
    """A small feature whose command always passes, so each test changes one thing."""
    feature = {
        "id": "X1", "dependencies": [], "owner": "agent", "status": "not_started",
        "acceptance_criteria": ["it works"], "verify_command": 'python -c "pass"',
    }
    return {**feature, **changes}


def test_every_session_and_human_task_is_listed_once(features):
    expected = {f"S{n:02}" for n in range(1, 23)} | {f"H{n}" for n in range(1, 6)}
    ids = [feature["id"] for feature in features]
    assert len(ids) == 27 and set(ids) == expected


def test_features_have_all_fields(features):
    for feature in features:
        assert set(feature) == FIELDS
        assert feature["acceptance_criteria"] and feature["verify_command"]
        assert feature["owner"] == ("human" if feature["id"].startswith("H") else "agent")


def test_dependencies_come_earlier_in_the_list(features):
    """This also proves that there are no circular dependencies."""
    seen = set()
    for feature in features:
        assert set(feature["dependencies"]) <= seen
        seen.add(feature["id"])


def test_sessions_doc_names_every_feature(features):
    """The sessions document is private, so a copy from GitHub does not have it."""
    path = ROOT / "docs" / "sessions.md"
    if not path.exists():
        pytest.skip("docs/sessions.md is private and not in this copy")
    text = path.read_text(encoding="utf-8")
    mentioned = set(re.findall(r"Feature (S\d\d):|Your task (H\d):", text))
    assert {a or b for a, b in mentioned} == {feature["id"] for feature in features}


def test_passing_command_completes_a_feature():
    feature = make_feature()
    assert verify_feature.verify([feature], "X1")
    assert feature["status"] == "complete"


def test_failing_command_removes_complete_status():
    feature = make_feature(status="complete", verify_command='python -c "raise SystemExit(1)"')
    assert not verify_feature.verify([feature], "X1")
    assert feature["status"] == "in_progress"


def test_failure_in_an_earlier_step_is_not_hidden():
    command = 'python -c "raise SystemExit(1)" && python -c "pass"'
    assert not verify_feature.run_command(command)


def test_incomplete_dependency_blocks_a_feature():
    first, second = make_feature(), make_feature(id="X2", dependencies=["X1"])
    assert not verify_feature.verify([first, second], "X2")
    assert second["status"] == "not_started"


def test_skipped_tests_do_not_count_as_passing(tmp_path):
    test_file = tmp_path / "test_skip.py"
    test_file.write_text("import pytest\n\ndef test_a():\n    pytest.skip()\n", encoding="utf-8")
    assert not verify_feature.run_command(f'python -m pytest "{test_file.as_posix()}"')


def test_missing_test_file_does_not_count_as_passing():
    assert not verify_feature.run_command("python -m pytest tests/does_not_exist.py")


@pytest.mark.parametrize("is_terminal, answer, expected", [
    (True, "yes", True), (True, "no", False), (False, "yes", False),
])
def test_human_task_needs_a_yes_from_a_real_terminal(monkeypatch, is_terminal, answer, expected):
    monkeypatch.setattr("sys.stdin.isatty", lambda: is_terminal, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert verify_feature.verify([make_feature(owner="human")], "X1") is expected


def test_real_sources_match_raw_files():
    rows = check_sources.read_sources(ROOT / "data" / "sources.csv")
    assert check_sources.find_errors(rows, ROOT / "data" / "raw") == []


def test_source_mismatches_are_reported(tmp_path):
    (tmp_path / "extra.txt").write_text("نص", encoding="utf-8")
    errors = check_sources.find_errors([{"file": "gone.txt", "language": "ar"}], tmp_path)
    assert errors == ["listed but missing: gone.txt", "not listed: extra.txt"]


def test_extraction_review_needs_all_ten(tmp_path):
    (tmp_path / "docs").mkdir()
    review = tmp_path / "docs" / "extraction-review.md"
    review.write_text("Reviewed: yes\n" * 9 + "Reviewed: no\n", encoding="utf-8")
    assert check_human_task.check_extraction_review(tmp_path)
    review.write_text("Reviewed: yes\n" * 10, encoding="utf-8")
    assert check_human_task.check_extraction_review(tmp_path) == []


def test_judge_must_use_a_different_provider(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GENERATOR_PROVIDER=a\nJUDGE_PROVIDER=A\nJUDGE_API_KEY=k\n", encoding="utf-8")
    assert check_human_task.check_judge_key(tmp_path)
    env.write_text("GENERATOR_PROVIDER=a\nJUDGE_PROVIDER=b\nJUDGE_API_KEY=k\n", encoding="utf-8")
    assert check_human_task.check_judge_key(tmp_path) == []


def test_every_answer_needs_both_human_labels(tmp_path):
    (tmp_path / "eval").mkdir()
    labels = tmp_path / "eval" / "human_labels.csv"
    header = "id,human_faithfulness,human_correctness\n"
    labels.write_text(header + "1,1,1\n" * 29 + "30,1,\n", encoding="utf-8")
    assert check_human_task.check_human_labels(tmp_path) == ["row 30: human_correctness is empty"]
    labels.write_text(header + "1,1,1\n" * 30, encoding="utf-8")
    assert check_human_task.check_human_labels(tmp_path) == []
