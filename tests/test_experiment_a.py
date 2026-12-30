"""The 9 setups must differ only in model and size, and a small gap must not give a winner."""

from dataclasses import replace
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from src.build_test_set import Question
from src.chunk import CHUNK_SIZES
from src.config import Config, load_config
from src.evaluate import QUESTIONS_FILE, RESULTS_DIR, load_questions, write_csv
from src.experiment_a import (
    METRICS,
    REPORT,
    SETUPS,
    conclude,
    find_leader,
    load_rows,
    make_report,
    paired_gap,
    read_csv,
)
from src.experiment_a import load_questions as load_lines
from src.index import make_chunks
from src.metrics import bootstrap

CONFIGS: dict[str, Config] = {name: load_config(RESULTS_DIR.parent / "configs" / f"{name}.yaml") for name in SETUPS}
MODELS = {"BAAI/bge-m3", "intfloat/multilingual-e5-large", "Qwen/Qwen3-Embedding-0.6B"}


def test_the_9_configs_are_every_model_with_every_size() -> None:
    pairs = [(config.embedding.model, config.chunk_size) for config in CONFIGS.values()]
    assert len(pairs) == 9
    assert set(pairs) == {(model, size) for model in MODELS for size in CHUNK_SIZES}


def test_configs_of_one_model_differ_only_in_size() -> None:
    for model in MODELS:
        same_model = [config for config in CONFIGS.values() if config.embedding.model == model]
        assert len({replace(config, chunk_size=256) for config in same_model}) == 1


def test_the_models_get_the_prefixes_of_their_cards() -> None:
    prefixes = {c.embedding.model: (c.embedding.query_prefix, c.embedding.passage_prefix) for c in CONFIGS.values()}
    instruction = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
    assert prefixes == {
        "BAAI/bge-m3": ("", ""),
        "intfloat/multilingual-e5-large": ("query: ", "passage: "),
        "Qwen/Qwen3-Embedding-0.6B": (instruction, ""),
    }


def test_e5_does_not_cut_off_the_largest_chunks() -> None:
    config = CONFIGS["e5_large_480"]
    tokenizer = Tokenizer.from_pretrained(config.embedding.model, revision=config.embedding.revision)
    tokenizer.no_truncation()
    texts = [config.embedding.passage_prefix + chunk.text for chunk in make_chunks(config)]
    assert max(len(tokenizer.encode(text).ids) for text in texts) <= 512


def answerable() -> list[Question]:
    return [question for question in load_questions(QUESTIONS_FILE) if question.answerable]


def test_each_saved_row_has_the_settings_of_its_config() -> None:
    rows = load_rows(RESULTS_DIR)
    assert list(rows) == SETUPS
    for name, row in rows.items():
        embedding = CONFIGS[name].embedding
        assert (row["model"], row["revision"]) == (embedding.model, embedding.revision)
        assert row["chunk_size"] == str(CONFIGS[name].chunk_size)


def test_all_9_were_scored_on_the_same_40_questions() -> None:
    expected = [(question.id, {"ar": "ar_ar", "en": "en_ar"}[question.language]) for question in answerable()]
    assert len(expected) == 40
    for lines in load_lines(RESULTS_DIR).values():
        assert [(line["id"], line["pair"]) for line in lines] == expected


@pytest.mark.parametrize("name", SETUPS)
def test_each_row_and_its_intervals_agree_with_its_questions(name: str) -> None:
    row, lines = load_rows(RESULTS_DIR)[name], load_lines(RESULTS_DIR)[name]
    for group in ("all", "ar_ar", "en_ar"):
        for metric in METRICS:
            values = [float(line[metric.question_column]) for line in lines if group in ("all", line["pair"])]
            estimate = bootstrap(values)
            saved = [float(row[f"{group}_{metric.summary_column}{end}"]) for end in ("", "_low", "_high")]
            assert saved == pytest.approx([estimate.mean, estimate.low, estimate.high], abs=0.00005001)


def test_the_saved_report_is_up_to_date() -> None:
    assert (RESULTS_DIR / REPORT).read_text(encoding="utf-8") == make_report(RESULTS_DIR)


def test_the_gap_is_taken_question_by_question() -> None:
    # Always 0.1 better, although the questions themselves are very different: no uncertainty.
    gap = paired_gap([0.1, 0.6, 1.0], [0.0, 0.5, 0.9])
    assert (gap.mean, gap.low, gap.high) == pytest.approx((0.1, 0.1, 0.1))


def test_a_gap_of_one_question_gives_no_winner() -> None:
    scores = {"a": [1.0] * 39 + [0.0], "b": [1.0] * 38 + [0.0] * 2}
    assert find_leader(scores) == "a"
    assert conclude(scores).startswith("No winner.")


def test_a_tie_gives_no_winner() -> None:
    assert conclude({"a": [1.0, 0.0], "b": [1.0, 0.0]}).startswith("No winner.")


def test_the_winner_must_beat_every_other_setup() -> None:
    good, bad = [1.0] * 40, [0.0] * 20 + [1.0] * 20
    assert conclude({"bad": bad, "good": good}) == "Clear winner: good."
    text = conclude({"bad": bad, "good": good, "close": [0.0] + [1.0] * 39})
    assert text.startswith("No winner.") and text.endswith("than: close.")


def test_a_missing_setup_is_an_error(tmp_path: Path) -> None:
    rows = read_csv(RESULTS_DIR / "retrieval.csv")
    write_csv(tmp_path / "retrieval.csv", [row for row in rows if row["config"] != "e5_large_480"])
    with pytest.raises(ValueError, match="No results for \\['e5_large_480'\\]"):
        load_rows(tmp_path)


def test_setups_scored_on_other_questions_are_refused(tmp_path: Path) -> None:
    for name in SETUPS:
        lines = read_csv(RESULTS_DIR / "per_question" / f"{name}.csv")
        write_csv(tmp_path / "per_question" / f"{name}.csv", lines[1:] if name == SETUPS[-1] else lines)
    with pytest.raises(ValueError, match="same questions"):
        load_lines(tmp_path)
