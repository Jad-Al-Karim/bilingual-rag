"""Chunks must start at the article headings, have exact positions and stay within the limit."""

import pytest

from src.article_chunk import chunk_by_article
from src.chunk import BgeM3TokenCounter, Chunk, chunk_document, load_clean_texts
from src.compare_articles import ARTICLE, REPORT, apply_rule, load_report
from src.compare_hybrid import DENSE, Pair
from src.config import load_config
from src.evaluate import QUESTION_SETS, RESULTS_DIR, load_questions
from src.experiment_a import read_csv
from src.headings import find_headings
from src.index import collection_name, make_chunks
from tests.test_chunk import ARTICLE_COUNTS, WordCounter

LIMIT = 256
CONFIGS_DIR = RESULTS_DIR.parent / "configs"
CONFIG = load_config(CONFIGS_DIR / f"{ARTICLE}.yaml")
SECTION_TITLES_ABOVE_ARTICLES = 42


@pytest.fixture(scope="module")
def bge_m3() -> BgeM3TokenCounter:
    return BgeM3TokenCounter()


@pytest.fixture(scope="module")
def real_chunks(bge_m3: BgeM3TokenCounter) -> dict[str, list[Chunk]]:
    return {doc_id: chunk_by_article(doc_id, text, LIMIT, bge_m3) for doc_id, text in load_clean_texts().items()}


def split(text: str, limit: int = 100) -> list[str]:
    return [chunk.text for chunk in chunk_by_article("doc", text, limit, WordCounter())]


# --- Every chunk of every real document ---


def test_positions_give_exactly_the_chunk_text(real_chunks: dict[str, list[Chunk]]) -> None:
    assert set(real_chunks) == set(ARTICLE_COUNTS)
    for doc_id, chunks in real_chunks.items():
        assert chunks
        for chunk in chunks:
            assert chunk.doc_id == doc_id
            assert load_clean_texts()[doc_id][chunk.start : chunk.end] == chunk.text


def test_no_chunk_is_over_the_limit(real_chunks: dict[str, list[Chunk]], bge_m3: BgeM3TokenCounter) -> None:
    assert max(bge_m3.count(chunk.text) for chunks in real_chunks.values() for chunk in chunks) <= LIMIT


def test_chunks_do_not_overlap_and_lose_only_spaces(real_chunks: dict[str, list[Chunk]]) -> None:
    for doc_id, chunks in real_chunks.items():
        text, position = load_clean_texts()[doc_id], 0
        for chunk in chunks:
            assert chunk.start >= position
            assert not text[position : chunk.start].strip()
            position = chunk.end
        assert not text[position:].strip()


def test_every_article_starts_a_chunk_after_at_most_its_section_title(real_chunks: dict[str, list[Chunk]]) -> None:
    after_a_title = 0
    for doc_id, chunks in real_chunks.items():
        headings = find_headings(load_clean_texts()[doc_id])
        starts = {chunk.start for chunk in chunks}
        for previous, heading in zip([None, *headings], headings):
            if (heading.label or "").startswith("المادة ") and heading.start not in starts:
                assert previous is not None and not previous.label.startswith("المادة ")
                assert previous.start in starts
                after_a_title += 1
    assert after_a_title == SECTION_TITLES_ABOVE_ARTICLES


def test_no_chunk_has_two_articles_and_none_is_missing(real_chunks: dict[str, list[Chunk]]) -> None:
    for doc_id, chunks in real_chunks.items():
        articles = [[label for label in chunk.articles if label.startswith("المادة ")] for chunk in chunks]
        assert max(map(len, articles)) == 1
        assert {label for found in articles for label in found} == {f"المادة {n}" for n in range(1, ARTICLE_COUNTS[doc_id] + 1)}


def test_no_chunk_ends_with_a_heading_and_no_text(real_chunks: dict[str, list[Chunk]]) -> None:
    for doc_id, chunks in real_chunks.items():
        text = load_clean_texts()[doc_id]
        for heading in find_headings(text):
            chunk = next(chunk for chunk in chunks if chunk.start <= heading.start < chunk.end)
            assert heading.label is None or text[heading.title_end : chunk.end].strip()


def test_a_real_reference_at_the_start_of_a_line_does_not_start_a_chunk(real_chunks: dict[str, list[Chunk]]) -> None:
    text = load_clean_texts()["phd_degree_2012_ar"]
    for reference, article in (("المادة (26)، وتحديثها", "المادة 27"), ("المادة (26)، ويخصص", "المادة 28")):
        position = text.index(reference)
        chunk = next(chunk for chunk in real_chunks["phd_degree_2012_ar"] if chunk.start <= position < chunk.end)
        assert chunk.start < position
        assert chunk.articles == [article]


# --- Small examples ---


@pytest.mark.parametrize("style", ["المادة ({}):", "المادة ( {} ):-", "المادة {}:", "المادَّة ( {} ):-"])
def test_short_articles_are_not_joined_in_any_heading_style(style: str) -> None:
    articles = [f"{style.format(number)} نص قصير." for number in (1, 2, 3)]
    assert split("\n".join(["عنوان التعليمات\n", *articles])) == ["عنوان التعليمات", *articles]


def test_a_reference_inside_a_sentence_does_not_start_a_chunk() -> None:
    text = "المادة (1): مع مراعاة المادة (2) يعمل بها وفق\nالمادة (3) من النظام."
    assert split(text) == [text]


def test_a_long_article_is_split_by_sentence_and_keeps_its_number() -> None:
    text = "المادة (1): واحد اثنان. ثلاثة أربعة. خمسة ستة سبعة.\nالمادة (2): نص."
    chunks = chunk_by_article("doc", text, 6, WordCounter())
    assert [chunk.text for chunk in chunks] == ["المادة (1): واحد اثنان. ثلاثة أربعة.", "خمسة ستة سبعة.", "المادة (2): نص."]
    assert [chunk.articles for chunk in chunks] == [["المادة 1"], ["المادة 1"], ["المادة 2"]]


def test_a_section_title_stays_with_the_article_below() -> None:
    text = "المادة (1): نص.\nالمواظبة\nالمادة (2): نص ثان."
    assert split(text) == ["المادة (1): نص.", "المواظبة\nالمادة (2): نص ثان."]


def test_a_document_without_articles_is_split_by_sentence() -> None:
    text = "واحد اثنان ثلاثة. أربعة خمسة. ستة سبعة ثمانية."
    assert chunk_by_article("doc", text, 5, WordCounter()) == chunk_document("doc", text, 5, WordCounter())
    assert split("\n") == []


# --- Config and results ---


def test_the_config_changes_only_the_splitting(real_chunks: dict[str, list[Chunk]]) -> None:
    dense = load_config(CONFIGS_DIR / f"{DENSE}.yaml")
    assert (dense.chunking, CONFIG.chunking, CONFIG.chunk_size) == ("sentence", "article", LIMIT)
    assert (CONFIG.embedding, CONFIG.generation, CONFIG.hybrid, CONFIG.rerank) == (dense.embedding, dense.generation, None, None)
    assert (collection_name(dense), collection_name(CONFIG)) == ("bge-m3-256", "bge-m3-256-article")
    assert make_chunks(CONFIG) == [chunk for chunks in real_chunks.values() for chunk in chunks]


def pair(before: float, after: float, lost_hit: bool = False) -> Pair:
    """Make the saved lines of one question, with the reciprocal ranks before and after."""
    return (
        {"reciprocal_rank": str(before), "hit_1500": "1", "hit_at_5": "1"},
        {"reciprocal_rank": str(after), "hit_1500": "1", "hit_at_5": "0" if lost_hit else "1"},
    )


BETTER, WORSE = [pair(0.5, 1.0)] * 20, [pair(1.0, 0.5)] * 20


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (BETTER, BETTER, [True, True, True]),
        (BETTER + WORSE, BETTER, [False, True, True]),
        (BETTER, WORSE, [True, False, True]),
        (BETTER, [*BETTER, pair(1.0, 1.0, lost_hit=True)], [True, True, False]),
    ],
)
def test_the_rule_is_the_one_in_the_plan(old: list[Pair], new: list[Pair], expected: list[bool]) -> None:
    assert [passed for _, _, passed in apply_rule(old, new)] == expected


def test_the_saved_results_cover_every_question_and_the_report_is_up_to_date() -> None:
    # The runs need the GPU, so this checks the files that the real runs saved.
    for path, folder in QUESTION_SETS.values():
        assert ARTICLE in [row["config"] for row in read_csv(folder / "retrieval.csv")]
        expected = [question.id for question in load_questions(path) if question.answerable]
        assert [line["id"] for line in read_csv(folder / "per_question" / f"{ARTICLE}.csv")] == expected
    assert (RESULTS_DIR / REPORT).read_text(encoding="utf-8") == load_report()
