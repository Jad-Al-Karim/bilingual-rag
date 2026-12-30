"""The clean text must never change, because evidence is stored as positions in it."""

import shutil
from pathlib import Path

import pytest

from src.clean import CHECKSUM_FILE, CLEAN_DIR, find_changes, read_checksums
from src.extract import RAW_DIR


@pytest.fixture
def copy_of_clean(tmp_path: Path) -> Path:
    """Return a copy that a test may damage, so the real files are never touched."""
    return Path(shutil.copytree(CLEAN_DIR, tmp_path / "clean"))


def test_clean_text_is_unchanged() -> None:
    assert find_changes(CLEAN_DIR) == []


def test_every_raw_document_has_one_clean_file() -> None:
    documents = {f"{path.stem}.txt" for path in RAW_DIR.iterdir()}
    assert len(documents) == 15
    assert set(read_checksums(CLEAN_DIR)) == documents


def test_clean_files_are_utf8_with_simple_line_endings() -> None:
    for name in read_checksums(CLEAN_DIR):
        data = (CLEAN_DIR / name).read_bytes()
        assert data.decode("utf-8").strip()
        assert b"\r" not in data


def test_one_added_space_is_noticed(copy_of_clean: Path) -> None:
    path = copy_of_clean / "fees_refund_2019_ar.txt"
    path.write_bytes(path.read_bytes() + b" ")
    assert find_changes(copy_of_clean) == ["changed: fees_refund_2019_ar.txt"]


def test_a_missing_file_is_noticed(copy_of_clean: Path) -> None:
    (copy_of_clean / "fees_refund_2019_ar.txt").unlink()
    assert find_changes(copy_of_clean) == ["missing: fees_refund_2019_ar.txt"]


def test_an_added_file_is_noticed(copy_of_clean: Path) -> None:
    (copy_of_clean / "new.txt").write_text("نص", encoding="utf-8")
    assert find_changes(copy_of_clean) == ["added: new.txt"]


def test_the_checksum_list_is_present() -> None:
    assert (CLEAN_DIR / CHECKSUM_FILE).is_file()
