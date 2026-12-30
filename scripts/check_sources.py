"""Check data/sources.csv against data/raw without changing either.

A document missing from the CSV has no recorded origin, so its answers could not
be traced to a source. That is an error. Empty details are only a warning,
because the owner still has to look them up.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DETAILS = ("url", "year", "download_date")


def read_sources(csv_path: Path) -> list[dict[str, str]]:
    """Read the CSV. utf-8-sig drops the hidden mark Excel adds before the header."""
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def find_errors(rows: list[dict[str, str]], raw_dir: Path) -> list[str]:
    """Return mismatches between the listed files and the real ones."""
    listed = [row["file"] for row in rows]
    real = {path.name for path in raw_dir.iterdir() if path.is_file()}
    errors = [f"listed but missing: {name}" for name in sorted(set(listed) - real)]
    errors += [f"not listed: {name}" for name in sorted(real - set(listed))]
    errors += [f"listed twice: {name}" for name in sorted(set(listed)) if listed.count(name) > 1]
    errors += [f"empty file: {name}" for name in sorted(real) if (raw_dir / name).stat().st_size == 0]
    errors += [f"not Arabic: {row['file']}" for row in rows if row["language"] != "ar"]
    return errors


def count_missing_details(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count the empty cells the owner still has to fill."""
    return {column: sum(not row[column].strip() for row in rows) for column in DETAILS}


def main() -> int:
    """Print the findings. Return 1 only for errors."""
    rows = read_sources(ROOT / "data" / "sources.csv")
    errors = find_errors(rows, ROOT / "data" / "raw")
    for error in errors:
        print(f"      ERROR {error}")
    for column, missing in count_missing_details(rows).items():
        if missing:
            print(f"      note: {column} is empty for {missing} of {len(rows)} files")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
