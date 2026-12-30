"""BM25 must match scores worked out by hand, and must not change the stored text."""

import math
from pathlib import Path

import pytest

from src.bm25 import Bm25Retriever, content_words, load_stopwords, search_words
from src.chunk import Chunk, load_clean_texts
from src.config import load_config
from src.extract import RAW_DIR
from src.index import make_chunks

CONFIG = load_config(RAW_DIR.parent.parent / "configs" / "bge_m3_256.yaml")


def chunks_of(*texts: str) -> list[Chunk]:
    return [Chunk("doc", place * 100, place * 100 + len(text), text, []) for place, text in enumerate(texts)]


@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("أحمد إنذار آخر", ["احمد", "انذار", "اخر"]),
        ("المادَّة تُسمى فوراً", ["المادة", "تسمى", "فورا"]),  # diacritics must not split a word
        ("الطـــالب", ["الطالب"]),
        ("(65%)، TOEFL.", ["65", "toefl"]),
        ("؟!", []),
    ],
)
def test_words_are_normalized(written: str, words: list[str]) -> None:
    assert search_words(written) == words


@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("the bachelor's degree", ["bachelor's", "degree"]),
        ("bachelor’s", ["bachelor's"]),  # both kinds of apostrophe
        ("'University of Jordan'", ["university", "jordan"]),
        ("إلى المادَّة أو الإنذار", ["المادة", "الانذار"]),
        ("of the في", []),
    ],
)
def test_the_standard_rule_keeps_whole_words_and_drops_stopwords(written: str, words: list[str]) -> None:
    assert content_words(written) == words


def test_the_stopword_lists_have_no_comments_and_the_spelling_of_bm25() -> None:
    stopwords = load_stopwords()
    assert {"the", "with", "من", "او", "الى"} <= stopwords
    assert not any("#" in word or "أ" in word or " " in word for word in stopwords)


def test_a_retriever_uses_the_rule_it_is_given() -> None:
    chunks = chunks_of("ISI Web of Knowledge's", "رسوم")
    question = "The rules of a bachelor's degree"
    assert len(Bm25Retriever(chunks, k1=1.5, b=0.75).retrieve(question, top_k=5)) == 1
    assert Bm25Retriever(chunks, k1=1.5, b=0.75, words="standard").retrieve(question, top_k=5) == []


def test_an_unknown_rule_is_an_error() -> None:
    with pytest.raises(ValueError, match="bm25_words must be one of"):
        Bm25Retriever(chunks_of("غش"), k1=1.5, b=0.75, words="standart")


def test_other_letters_are_not_merged() -> None:
    assert search_words("ة ه ى ي ؤ ئ ء") == ["ة", "ه", "ى", "ي", "ؤ", "ئ", "ء"]


@pytest.mark.parametrize(("b", "word_part"), [(0.0, 4 / 3), (1.0, 6 / 5)])
def test_the_score_matches_the_example_worked_out_by_hand(b: float, word_part: float) -> None:
    # "قط" is in 1 of 2 chunks: IDF = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2. It is there twice, and k1 = 1.
    # b = 0: 2 x 2 / (2 + 1) = 4/3. b = 1: the length is 2 and the average 1.5, so 2 x 2 / (2 + 4/3) = 6/5.
    [found] = Bm25Retriever(chunks_of("قط قط", "كلب"), k1=1.0, b=b).retrieve("قط", top_k=5)
    assert found.text == "قط قط"
    assert math.isclose(found.score, math.log(2) * word_part)


def test_a_rare_word_counts_more_than_a_common_one() -> None:
    retriever = Bm25Retriever(chunks_of("الطالب", "الطالب", "الغش"), k1=1.5, b=0.75)
    assert [chunk.text for chunk in retriever.retrieve("الطالب الغش", top_k=3)] == ["الغش", "الطالب", "الطالب"]


def test_equal_scores_keep_the_order_and_top_k_limits_the_results() -> None:
    retriever = Bm25Retriever(chunks_of("غش", "غش", "غش"), k1=1.5, b=0.75)
    assert [chunk.start for chunk in retriever.retrieve("غش", top_k=2)] == [0, 100]


def test_a_question_without_shared_words_finds_nothing() -> None:
    retriever = Bm25Retriever(chunks_of("عقوبة الغش"), k1=1.5, b=0.75)
    assert retriever.retrieve("What is the penalty for cheating?", top_k=5) == []


@pytest.mark.parametrize(("question", "top_k"), [("", 5), (" \n", 5), ("غش", 0)])
def test_an_empty_question_or_a_wrong_top_k_is_an_error(question: str, top_k: int) -> None:
    with pytest.raises(ValueError):
        Bm25Retriever(chunks_of("غش"), k1=1.5, b=0.75).retrieve(question, top_k)


def test_no_chunks_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one chunk"):
        Bm25Retriever([], k1=1.5, b=0.75)


def test_real_chunks_keep_their_spelling_and_positions() -> None:
    texts = load_clean_texts()
    results = Bm25Retriever(make_chunks(CONFIG), k1=1.5, b=0.75).retrieve("عقوبة الانذار", top_k=300)
    assert any("الإنذار" in chunk.text for chunk in results)  # found without the hamza, shown with it
    for chunk in results:
        assert texts[chunk.doc_id][chunk.start : chunk.end] == chunk.text


def test_only_bm25_uses_the_normalization() -> None:
    source_files = Path(RAW_DIR.parent.parent / "src").glob("*.py")
    users = [path.name for path in source_files if "search_words" in path.read_text(encoding="utf-8")]
    assert users == ["bm25.py"]
