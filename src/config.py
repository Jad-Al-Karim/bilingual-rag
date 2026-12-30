"""Load the settings of one experiment from one YAML file.

Usage: python -m src.config configs/bge_m3_256.yaml
"""

import sys
from dataclasses import MISSING, asdict, dataclass, fields, is_dataclass
from pathlib import Path
from types import NoneType
from typing import Any, TypeVar, get_args

import yaml

from src.chunk import CHUNK_SIZES

Settings = TypeVar("Settings")
THINKING_LEVELS = ("low", "medium", "high")
CHUNKINGS = ("sentence", "article")


@dataclass(frozen=True)
class EmbeddingConfig:
    """Which model turns text into vectors, and the text its model card asks for."""

    model: str
    revision: str
    query_prefix: str
    passage_prefix: str
    batch_size: int

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be 1 or more")


@dataclass(frozen=True)
class GenerationConfig:
    """Which LLM writes the answers, and how much it is given. The key is in .env, never here."""

    provider: str
    model: str
    thinking_level: str
    top_k: int  # how many chunks are put in the prompt
    max_output_tokens: int  # includes the tokens the model uses to think
    requests_per_minute: int  # changes the speed, not the answers

    def __post_init__(self) -> None:
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level must be one of {THINKING_LEVELS}, not {self.thinking_level}")
        if min(self.top_k, self.max_output_tokens, self.requests_per_minute) < 1:
            raise ValueError("top_k, max_output_tokens and requests_per_minute must be 1 or more")


@dataclass(frozen=True)
class HybridConfig:
    """How BM25 scores words, and how its ranking is combined with the dense one."""

    bm25_k1: float
    bm25_b: float
    rrf_k: int
    bm25_words: str = "simple"  # a name in src/bm25.py; the default keeps the first S12 config as it was

    def __post_init__(self) -> None:
        if self.bm25_k1 <= 0 or not 0 <= self.bm25_b <= 1:
            raise ValueError("bm25_k1 must be above 0, and bm25_b from 0 to 1")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be 1 or more")


@dataclass(frozen=True)
class RerankConfig:
    """Which model reorders the best chunks, and how many it gets."""

    model: str
    revision: str
    candidates: int  # how many of the best chunks are reranked
    max_length: int  # tokens of question and chunk together; longer text is cut off
    half_precision: bool  # 16-bit numbers: less memory and faster, with slightly different scores
    batch_size: int

    def __post_init__(self) -> None:
        if min(self.candidates, self.max_length, self.batch_size) < 1:
            raise ValueError("candidates, max_length and batch_size must be 1 or more")


@dataclass(frozen=True)
class Config:
    """All settings of one experiment."""

    chunk_size: int
    embedding: EmbeddingConfig
    generation: GenerationConfig
    hybrid: HybridConfig | None = None  # without this section, the search is dense only
    rerank: RerankConfig | None = None  # without this section, nothing is reranked
    chunking: str = "sentence"  # or "article"; the default keeps the configs made before S14 as they were

    def __post_init__(self) -> None:
        # A typo such as 265 would otherwise run and give a result nobody asked for.
        if self.chunk_size not in CHUNK_SIZES:
            raise ValueError(f"chunk_size must be one of {CHUNK_SIZES}, not {self.chunk_size}")
        if self.chunking not in CHUNKINGS:
            raise ValueError(f"chunking must be one of {CHUNKINGS}, not {self.chunking}")


def section_type(field_type: Any) -> Any:
    """Return HybridConfig for "HybridConfig | None", and any other type as it is."""
    return next((option for option in get_args(field_type) if option is not NoneType), field_type)


def build(settings_type: type[Settings], values: Any, place: str) -> Settings:
    """Turn YAML values into a settings object. Every field must be there, and no others.

    There are no default values, because the file must show everything that was used. Only a
    setting added later can be left out, and then the config works as it did before.
    """
    if not isinstance(values, dict):
        raise ValueError(f"{place}: expected a list of settings")
    expected = {field.name: field.type for field in fields(settings_type)}
    optional = {field.name for field in fields(settings_type) if field.default is not MISSING}
    missing = sorted(expected.keys() - values.keys() - optional)
    unknown = sorted(str(name) for name in values.keys() - expected.keys())
    if missing or unknown:
        raise ValueError(f"{place}: missing fields {missing}, unknown fields {unknown}")
    ready: dict[str, Any] = {}
    for name in [name for name in expected if name in values]:
        field_type = section_type(expected[name])
        if is_dataclass(field_type):
            ready[name] = build(field_type, values[name], f"{place}, {name}")
        elif type(values[name]) is not field_type:
            raise ValueError(f"{place}: {name} must be {field_type.__name__}, not {values[name]!r}")
        else:
            ready[name] = values[name]
    return settings_type(**ready)


def load_config(path: Path) -> Config:
    """Read one YAML file. A missing, unknown or wrong setting is an error."""
    return build(Config, yaml.safe_load(path.read_text(encoding="utf-8")), path.name)


def describe(config: Config) -> str:
    """Return the settings as YAML, so a printed run can be repeated."""
    used = {name: value for name, value in asdict(config).items() if value is not None}
    return yaml.safe_dump(used, allow_unicode=True, sort_keys=False).strip()


def main(arguments: list[str]) -> int:
    """Print the settings in one file."""
    sys.stdout.reconfigure(encoding="utf-8")
    if len(arguments) != 1:
        raise SystemExit(__doc__)
    print(describe(load_config(Path(arguments[0]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
