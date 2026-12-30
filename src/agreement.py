"""Compare the owner's 30 labels with the LLM judge.

The rule and the cutoff were approved in docs/progress.md before the comparison. This module only
reads the labels and never writes them.

Usage: python -m src.agreement
"""

import csv
import random
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.experiment_c import load_answers
from src.judge import CORRECTNESS, FAITHFULNESS, JUDGEMENTS_FILE, VERDICTS, faithfulness_score
from src.make_label_file import KEY_FILE, LABELS_FILE
from src.metrics import CONFIDENCE, RESAMPLES, SEED, percentile

WEAK_BELOW = 0.60  # approved by the owner on 2026-12-30, before the comparison
NO_PASSAGES = "none"
LABELS = {FAITHFULNESS: ("supported", "partly", "not_supported"), CORRECTNESS: VERDICTS}

Pair = tuple[str, str]  # (the owner's label, the judge's label)
Row = dict[str, Any]


@dataclass(frozen=True)
class Comparison:
    """One answer with the owner's label and the judge's label for one of the two scores."""

    label_id: str
    setup: str
    question_id: str
    kind: str  # FAITHFULNESS or CORRECTNESS
    human: str
    judge: str
    result: Row  # the full reply of the judge, with its reasons

    @property
    def pair(self) -> Pair:
        return self.human, self.judge


def read_labels(path: Path) -> list[dict[str, str]]:
    """Read a CSV saved for Excel, which has a mark at the start."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def judge_label(kind: str, result: Row) -> str:
    """Return the judge's result in the words that the owner used."""
    if kind == CORRECTNESS:
        return result["verdict"]
    share = faithfulness_score(result)
    return "supported" if share == 1 else "not_supported" if share == 0 else "partly"


def compare(labels: Sequence[dict[str, str]], key: Sequence[dict[str, str]], judgements: Sequence[Row]) -> list[Comparison]:
    """Join the two by answer. Answers without passages have no faithfulness to compare."""
    answers = {row["label_id"]: (row["setup"], row["id"]) for row in key}
    results = {(row["setup"], row["id"], row["kind"]): row["result"] for row in judgements}
    compared = []
    for row in labels:
        setup, question_id = answers[row["label_id"]]
        for kind in (FAITHFULNESS, CORRECTNESS):
            human = row[f"human_{kind}"].strip()
            if kind == FAITHFULNESS and human == NO_PASSAGES:
                continue
            if human not in LABELS[kind]:
                raise ValueError(f"{row['label_id']} has an unknown {kind} label: {human!r}")
            result = results[setup, question_id, kind]
            compared.append(Comparison(row["label_id"], setup, question_id, kind, human, judge_label(kind, result), result))
    return compared


def load_comparisons() -> list[Comparison]:
    """Compare the saved labels with the saved judgements."""
    return compare(read_labels(LABELS_FILE), read_labels(KEY_FILE), load_answers(JUDGEMENTS_FILE))


def raw_agreement(pairs: Sequence[Pair]) -> float:
    """Return the share of answers that got the same label from both."""
    return sum(human == judge for human, judge in pairs) / len(pairs)


def chance_agreement(pairs: Sequence[Pair]) -> float:
    """Return how often two people would agree if each only drew from their own mix of labels."""
    humans, judges = Counter(human for human, _ in pairs), Counter(judge for _, judge in pairs)
    return sum(humans[label] * judges[label] for label in humans) / len(pairs) ** 2


def cohens_kappa(pairs: Sequence[Pair]) -> float | None:
    """Return the agreement beyond chance: 1 is perfect, 0 is no better than chance.

    It is None if both used one and the same label for everything, because then chance alone
    explains full agreement and the formula divides by 0.
    """
    chance = chance_agreement(pairs)
    return None if chance == 1 else (raw_agreement(pairs) - chance) / (1 - chance)


def kappa_interval(pairs: Sequence[Pair], resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """Return a 95% interval by drawing the answers again. Draws without a kappa are left out."""
    generator = random.Random(seed)
    drawn = (cohens_kappa(generator.choices(pairs, k=len(pairs))) for _ in range(resamples))
    kappas = [kappa for kappa in drawn if kappa is not None]
    if not kappas:
        raise ValueError("No draw has a kappa")
    tail = (1 - CONFIDENCE) / 2
    return percentile(kappas, tail), percentile(kappas, 1 - tail)


def is_weak(kappa: float | None) -> bool:
    """Apply the approved cutoff. Without a kappa, agreement is not shown."""
    return kappa is None or kappa < WEAK_BELOW


def of_kind(compared: Sequence[Comparison], kind: str) -> list[Comparison]:
    """Return the comparisons of one of the two scores."""
    return [item for item in compared if item.kind == kind]


def main() -> int:
    """Print the agreement and every disagreement."""
    sys.stdout.reconfigure(encoding="utf-8")
    compared = load_comparisons()
    for kind in (FAITHFULNESS, CORRECTNESS):
        items = of_kind(compared, kind)
        pairs = [item.pair for item in items]
        kappa = cohens_kappa(pairs)
        shown = "not defined" if kappa is None else "{:.3f} ({:.3f} to {:.3f})".format(kappa, *kappa_interval(pairs))
        print(f"{kind}: {len(pairs)} answers, raw agreement {raw_agreement(pairs):.3f}, kappa {shown}, weak: {is_weak(kappa)}")
        for item in items:
            if item.human != item.judge:
                print(f"  {item.label_id} {item.setup} {item.question_id}: owner {item.human}, judge {item.judge}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
