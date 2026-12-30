"""Turn the raw documents into clean text and freeze it in data/clean.

Later features store evidence as character positions in this text, so it must
not change. Building again only checks the text, unless --refreeze is given.

Usage: python -m src.clean [--refreeze]
"""

import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.extract import RAW_DIR, Extractor, TxtExtractor, extract_pages
from src.normalize import normalize
from src.position_reader import PositionExtractor

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "cleaning.yaml"
CLEAN_DIR = ROOT / "data" / "clean"
CHECKSUM_FILE = "checksums.sha256"

EXTRACTORS: dict[str, Extractor] = {".txt": TxtExtractor(), ".pdf": PositionExtractor()}

LETTER = "[\u0621-\u064a]"
DIACRITIC = "[\u064b-\u0652]"
HIDDEN = "[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]"


@dataclass(frozen=True)
class Rule:
    """One type of error that can be fixed the same way in every document."""

    name: str
    pattern: re.Pattern[str]
    replacement: str


# The order matters: hidden characters go first, because they hide the other errors.
RULES = [
    Rule("hidden character", re.compile(HIDDEN), ""),
    Rule("joined diacritics", re.compile("\ufc62"), "\u0650\u0651"),
    Rule("private bullet", re.compile("\uf0b7"), "-"),
    Rule("diacritic on the next line", re.compile(f"\n({DIACRITIC}+) *"), r"\1\n"),
    Rule("space before a diacritic", re.compile(f"(?<={LETTER}) +({DIACRITIC}+)(?={LETTER})"), r"\1 "),
    Rule("space before a diacritic", re.compile(f"(?<={LETTER}) +({DIACRITIC}+)"), r"\1"),
    # The stretch in المجلـــس is decoration, but the one in the item letter هـ is not.
    Rule("stretched word", re.compile(f"ـ+(?={LETTER})|(?<!ه)ـ+|(?<=هـ)ـ+"), ""),
]

# Changes to spacing only. They are not errors, so they are not counted.
SPACING = [
    (re.compile("[\t\u00a0 ]+"), " "),
    (re.compile(" *\n *"), "\n"),
    (re.compile("\n{3,}"), "\n\n"),
]


@dataclass(frozen=True)
class CleaningConfig:
    """The settings in configs/cleaning.yaml."""

    normalization: str
    cut_lines: dict[str, dict[str, list[int]]]
    website_footer: str
    corrections: dict[str, list[dict[str, str | int]]]


def load_config(path: Path = CONFIG_PATH) -> CleaningConfig:
    """Read the YAML file. A missing or unknown setting is an error."""
    return CleaningConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def apply_rules(text: str, counts: Counter[str]) -> str:
    """Fix the repeated error types and count each one."""
    for rule in RULES:
        text, found = rule.pattern.subn(rule.replacement, text)
        counts[rule.name] += found
    for pattern, replacement in SPACING:
        text = pattern.sub(replacement, text)
    return text.strip()


def letters_only(text: str) -> str:
    """Drop spaces, punctuation and diacritics, which a cut line often loses."""
    return re.sub(f"[^\\w]|_|ـ|{DIACRITIC}", "", text)


def is_part_of(damaged: str, whole: str) -> bool:
    """Return whether every letter of the damaged line is in the whole line, in order."""
    remaining = iter(letters_only(whole))
    return all(letter in remaining for letter in letters_only(damaged))


def remove_cut_lines(pages: list[str], cut: dict[str, list[int]], counts: Counter[str]) -> list[str]:
    """Remove each listed line, after checking that the next or previous page has it whole."""
    lines = [page.split("\n") for page in pages]
    for number in cut.get("last", []):
        if not is_part_of(lines[number - 1][-1], lines[number][0]):
            raise ValueError(f"The last line of page {number} is not repeated on the next page")
        lines[number - 1].pop()
    for number in cut.get("first", []):
        if not is_part_of(lines[number - 1][0], lines[number - 2][-1]):
            raise ValueError(f"The first line of page {number} is not repeated on the previous page")
        lines[number - 1].pop(0)
    counts["line cut by a page break"] += sum(len(numbers) for numbers in cut.values())
    return ["\n".join(page).strip() for page in lines]


def correct(pages: list[str], corrections: list[dict[str, str | int]], counts: Counter[str]) -> list[str]:
    """Apply the corrections for one document.

    A correction must match exactly once. If the extraction changes later, an old
    correction then stops the build instead of being skipped without notice.
    """
    pages = list(pages)
    for item in corrections:
        index = int(item["page"]) - 1
        found = pages[index].count(str(item["wrong"]))
        if found != 1:
            raise ValueError(f"Page {item['page']}: found {found} times instead of once: {item['wrong']!r}")
        pages[index] = pages[index].replace(str(item["wrong"]), str(item["right"]))
        counts["correction from the list"] += 1
    return pages


def clean_document(path: Path, config: CleaningConfig) -> tuple[str, Counter[str]]:
    """Return the clean text of one raw file, and how many errors of each type were fixed."""
    counts: Counter[str] = Counter()
    pages = [normalize(page, config.normalization) for page in extract_pages(path, EXTRACTORS)]
    pages = [apply_rules(page, counts) for page in pages]
    pages = remove_cut_lines(pages, config.cut_lines.get(path.stem, {}), counts)
    pages = correct(pages, config.corrections.get(path.stem, []), counts)
    for index, page in enumerate(pages):
        before, footer, _ = page.partition(config.website_footer)
        pages[index] = before.strip()
        counts["website footer"] += bool(footer)
    text = "\n".join(page for page in pages if page) + "\n"
    return normalize(text, config.normalization), +counts


def checksum(data: bytes) -> str:
    """Return the SHA-256 of the exact bytes, so even one changed space is noticed."""
    return hashlib.sha256(data).hexdigest()


def read_checksums(clean_dir: Path) -> dict[str, str]:
    """Return file name -> checksum from the frozen list."""
    lines = (clean_dir / CHECKSUM_FILE).read_text(encoding="utf-8").splitlines()
    return {name: digest for digest, name in (line.split("  ", 1) for line in lines)}


def find_changes(clean_dir: Path) -> list[str]:
    """Compare data/clean with its checksums. An empty list means it is still frozen."""
    expected = read_checksums(clean_dir)
    actual = {path.name: checksum(path.read_bytes()) for path in clean_dir.iterdir() if path.name != CHECKSUM_FILE}
    problems = [f"missing: {name}" for name in sorted(expected.keys() - actual.keys())]
    problems += [f"added: {name}" for name in sorted(actual.keys() - expected.keys())]
    problems += [f"changed: {name}" for name in sorted(expected.keys() & actual.keys()) if expected[name] != actual[name]]
    return problems


def freeze(texts: dict[str, str], clean_dir: Path) -> None:
    """Write every text and its checksum."""
    clean_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, text in sorted(texts.items()):
        data = text.encode("utf-8")
        (clean_dir / name).write_bytes(data)
        lines.append(f"{checksum(data)}  {name}\n")
    (clean_dir / CHECKSUM_FILE).write_bytes("".join(lines).encode("utf-8"))


def main(arguments: list[str]) -> int:
    """Build the text. Freeze it the first time; after that only compare."""
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic crashes on the default Windows code page
    config = load_config()
    texts: dict[str, str] = {}
    for path in sorted(RAW_DIR.iterdir()):
        text, counts = clean_document(path, config)
        texts[f"{path.stem}.txt"] = text
        details = ", ".join(f"{name}: {number}" for name, number in counts.items()) or "nothing to fix"
        print(f"{path.stem}: {len(text)} characters; {details}")
    if not (CLEAN_DIR / CHECKSUM_FILE).exists() or "--refreeze" in arguments:
        freeze(texts, CLEAN_DIR)
        print(f"Frozen: {len(texts)} files in data/clean")
        return 0
    expected = read_checksums(CLEAN_DIR)
    problems = find_changes(CLEAN_DIR)
    built = {name: checksum(text.encode("utf-8")) for name, text in texts.items()}
    problems += [f"built differently: {name}" for name in sorted(built.keys() | expected.keys()) if built.get(name) != expected.get(name)]
    for problem in problems:
        print(f"PROBLEM {problem}")
    print("Nothing was written." if problems else "The frozen text is unchanged.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
