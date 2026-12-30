"""Check the parts of the human tasks that a script can see.

verify_feature.py runs this first and then asks the owner about the rest.
H2 is not here because the S08 test set script already checks it.

Usage: python scripts/check_human_task.py H1
"""

import csv
import re
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
LABEL_COLUMNS = ("human_faithfulness", "human_correctness")


def check_extraction_review(root: Path) -> list[str]:
    """H1: S02 writes 10 'Reviewed: no' lines and the owner changes each to yes."""
    path = root / "docs" / "extraction-review.md"
    if not path.exists():
        return [f"{path.name} does not exist"]
    text = path.read_text(encoding="utf-8")
    reviewed = len(re.findall(r"^Reviewed: yes\s*$", text, re.MULTILINE))
    return [] if reviewed == 10 else [f"{reviewed} of 10 pages say 'Reviewed: yes'"]


def check_judge_key(root: Path) -> list[str]:
    """H3: a judge from the generator's provider could favour its own answers."""
    env = dotenv_values(root / ".env")
    names = ("GENERATOR_PROVIDER", "JUDGE_PROVIDER", "JUDGE_API_KEY")
    problems = [f"{name} is empty in .env" for name in names if not env.get(name)]
    if not problems and env["GENERATOR_PROVIDER"].lower() == env["JUDGE_PROVIDER"].lower():
        problems.append("the judge must come from a different provider")
    return problems


def check_human_labels(root: Path) -> list[str]:
    """H4: every one of the 30 answers needs both labels."""
    path = root / "eval" / "human_labels.csv"
    if not path.exists():
        return [f"{path.name} does not exist"]
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    problems = [] if len(rows) == 30 else [f"{len(rows)} rows instead of 30"]
    for number, row in enumerate(rows, start=1):
        problems += [f"row {number}: {name} is empty" for name in LABEL_COLUMNS if not (row.get(name) or "").strip()]
    return problems


def check_public_link(root: Path) -> list[str]:
    """H5: the 'Public link:' line in docs/deployment.md must open."""
    path = root / "docs" / "deployment.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    link = re.search(r"^Public link: (https://\S+)", text, re.MULTILINE)
    if not link:
        return ["docs/deployment.md has no 'Public link: https://...' line"]
    try:
        with urllib.request.urlopen(link.group(1), timeout=30):
            return []
    except OSError as error:
        return [f"the link did not open: {error}"]


CHECKS: dict[str, Callable[[Path], list[str]]] = {
    "H1": check_extraction_review,
    "H3": check_judge_key,
    "H4": check_human_labels,
    "H5": check_public_link,
}


def main() -> int:
    """Print the problems for one task. Return 0 only if there are none."""
    if len(sys.argv) != 2 or sys.argv[1] not in CHECKS:
        raise SystemExit(__doc__)
    problems = CHECKS[sys.argv[1]](ROOT)
    for problem in problems:
        print(f"PROBLEM {problem}")
    if not problems:
        print("Automatic checks passed.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
