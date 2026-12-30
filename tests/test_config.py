"""A config must load completely or fail with a clear message."""

from pathlib import Path

import pytest
import yaml

from src.config import describe, load_config
from src.extract import RAW_DIR

BGE_M3_256 = RAW_DIR.parent.parent / "configs" / "bge_m3_256.yaml"


def write_changed(tmp_path: Path, change: dict, embedding: dict | None = None, remove: str = "") -> Path:
    """Save a copy of the real config with some settings changed."""
    values = yaml.safe_load(BGE_M3_256.read_text(encoding="utf-8")) | change
    if embedding is not None:
        values["embedding"] = values["embedding"] | embedding
    values.pop(remove, None)
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def test_the_real_config_loads() -> None:
    config = load_config(BGE_M3_256)
    assert config.chunk_size == 256
    assert config.embedding.model == "BAAI/bge-m3"
    assert (config.embedding.query_prefix, config.embedding.passage_prefix) == ("", "")


def test_the_printed_config_can_be_loaded_again(tmp_path: Path) -> None:
    config = load_config(BGE_M3_256)
    path = tmp_path / "printed.yaml"
    path.write_text(describe(config), encoding="utf-8")
    assert load_config(path) == config


def test_the_space_at_the_end_of_a_prefix_is_kept(tmp_path: Path) -> None:
    path = write_changed(tmp_path, {}, embedding={"query_prefix": "query: "})
    assert load_config(path).embedding.query_prefix == "query: "


def test_a_missing_field_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing fields \\['chunk_size'\\]"):
        load_config(write_changed(tmp_path, {}, remove="chunk_size"))


def test_an_unknown_field_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown fields \\['chunk_sise'\\]"):
        load_config(write_changed(tmp_path, {"chunk_sise": 256}))


def test_an_unknown_field_inside_embedding_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="embedding: .*unknown fields \\['prefix'\\]"):
        load_config(write_changed(tmp_path, {}, embedding={"prefix": "x"}))


@pytest.mark.parametrize("size", ["256", 265, None, True])
def test_a_wrong_chunk_size_is_an_error(tmp_path: Path, size: object) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        load_config(write_changed(tmp_path, {"chunk_size": size}))


def test_an_empty_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a list of settings"):
        load_config(path)


def test_the_real_config_names_a_fixed_generator_model() -> None:
    generation = load_config(BGE_M3_256).generation
    assert (generation.provider, generation.model) == ("gemini", "gemini-3.5-flash-lite")
    assert generation.top_k == 5
    assert generation.requests_per_minute < 15  # the limit of the owner's account


@pytest.mark.parametrize("change", [{"thinking_level": "minimal"}, {"top_k": 0}, {"max_output_tokens": 0}, {"requests_per_minute": 0}])
def test_a_wrong_generation_setting_is_an_error(tmp_path: Path, change: dict) -> None:
    generation = yaml.safe_load(BGE_M3_256.read_text(encoding="utf-8"))["generation"]
    with pytest.raises(ValueError, match=next(iter(change))):
        load_config(write_changed(tmp_path, {"generation": generation | change}))


def test_a_wrong_way_of_splitting_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunking must be one of"):
        load_config(write_changed(tmp_path, {"chunking": "articles"}))
