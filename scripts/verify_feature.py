"""Run a feature's verify_command and record the result in feature_list.json.

This script is the only thing that should write "complete", so the status always
means "the command really passed" and never "someone believed it was done".

Usage: python scripts/verify_feature.py S01
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEATURE_FILE = ROOT / "feature_list.json"

Feature = dict[str, object]


def find_feature(features: list[Feature], feature_id: str) -> Feature:
    """Return the feature with this id, or stop with a clear message."""
    for feature in features:
        if feature["id"] == feature_id:
            return feature
    raise SystemExit(f"Unknown feature: {feature_id}")


def incomplete_dependencies(features: list[Feature], feature: Feature) -> list[str]:
    """Return the dependencies that are not complete yet."""
    return [dep for dep in feature["dependencies"] if find_feature(features, dep)["status"] != "complete"]


def run_step(step: str) -> bool:
    """Run one command with this Python, showing its output.

    Skipped tests count as a failure: pytest exits with 0 when every test is
    skipped, which would mark a feature complete without checking anything.
    """
    args = shlex.split(step)
    if args[0] == "python":
        args[0] = sys.executable  # always the project's .venv, not a global Python
    print(f"$ {step}", flush=True)
    result = subprocess.run(
        args,
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    print(result.stdout)
    if "pytest" in args and re.search(r"\b\d+ skipped\b", result.stdout):
        print("Skipped tests do not count as passing.")
        return False
    return result.returncode == 0


def run_command(command: str) -> bool:
    """Run steps joined by && in order, stopping at the first failure."""
    return all(run_step(step) for step in command.split(" && "))


def owner_confirms(feature: Feature) -> bool:
    """Ask the owner about the parts a script cannot check.

    A real terminal is required so that an agent cannot answer for the owner.
    """
    print("Please confirm that you did all of this yourself:")
    for criterion in feature["acceptance_criteria"]:
        print(f"  - {criterion}")
    if not sys.stdin.isatty():
        print("Run this command yourself in a terminal to confirm.")
        return False
    return input("Type yes to confirm: ").strip().lower() == "yes"


def verify(features: list[Feature], feature_id: str) -> bool:
    """Check one feature and update its status in the given list."""
    feature = find_feature(features, feature_id)
    blocked_by = incomplete_dependencies(features, feature)
    if blocked_by:
        print(f"{feature_id} is blocked by: {', '.join(blocked_by)}")
        return False
    passed = run_command(feature["verify_command"])
    if passed and feature["owner"] == "human":
        passed = owner_confirms(feature)
    feature["status"] = "complete" if passed else "in_progress"
    return passed


def main() -> int:
    """Verify the feature named on the command line. Return 0 only if it passed."""
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    features = json.loads(FEATURE_FILE.read_text(encoding="utf-8"))
    passed = verify(features, sys.argv[1])
    text = json.dumps(features, ensure_ascii=False, indent=2) + "\n"
    FEATURE_FILE.write_text(text, encoding="utf-8", newline="\n")
    print(f"{sys.argv[1]}: {'complete' if passed else 'NOT complete'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
