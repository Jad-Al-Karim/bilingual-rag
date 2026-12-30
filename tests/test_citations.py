"""The cited article must come from where the quote is, or every article of the chunk is cited."""

from pathlib import Path

import pytest

from src.build_test_set import EVAL_DIR, FILES
from src.chunk import Chunk, load_clean_texts
from src.citations import FOUND, MIN_QUOTE_LENGTH, MISSING, REPEATED, TOO_SHORT, place_quote
from src.config import load_config
from src.evaluate import QUESTION_SETS, load_questions
from src.generate import LLMReply, LLMRequest, generate, load_titles
from src.headings import find_headings, labels_between
from src.index import make_chunks
from src.measure_quotes import summarize_checks
from src.retrieve import RetrievedChunk

CONFIG = load_config(Path(__file__).resolve().parent.parent / "configs" / "best.yaml")
TEXT = (
    "المادة (1): يقدم الطلب إلى عميد الكلية المعنية.\n"
    "المواظبة\n"
    "المادة (2): لا يسمح بالتغيب أكثر من\nخمس عشرة ساعة. يقدم الطلب إلى عميد الكلية المعنية.\n"
    "المادة (3): يحرم الطالب من التقدم للامتحان النهائي. ثم يحرم الطالب من التقدم للامتحان النهائي."
)
ALL = ("المادة 1", "المادة 2", "المادة 3")
CHUNK = Chunk("doc", 0, len(TEXT), TEXT, labels_between(find_headings(TEXT), 0, len(TEXT)))


def place(quote: str) -> tuple[tuple[str, ...], str]:
    found = place_quote(quote, CHUNK, TEXT)
    return found.articles, found.check


def test_a_quote_gives_its_article_also_with_other_line_breaks() -> None:
    assert place("لا يسمح بالتغيب أكثر من خمس عشرة ساعة.") == (("المادة 2",), FOUND)


def test_a_quote_that_is_not_in_the_chunk_cites_every_article_but_no_section_title() -> None:
    assert "المواظبة" in CHUNK.articles
    assert place("لا يسمح بالتغيب أكثر من عشرين ساعة.") == (ALL, MISSING)


def test_a_quote_found_in_two_articles_cites_every_article() -> None:
    assert place("يقدم الطلب إلى عميد الكلية المعنية.") == (ALL, REPEATED)


def test_a_quote_found_twice_in_one_article_still_gives_that_article() -> None:
    assert place("يحرم الطالب من التقدم للامتحان النهائي.") == (("المادة 3",), FOUND)


def test_a_quote_over_two_articles_cites_both() -> None:
    quote = "خمس عشرة ساعة. يقدم الطلب إلى عميد الكلية المعنية. المادة (3): يحرم الطالب من التقدم"
    assert place(quote) == (("المادة 2", "المادة 3"), FOUND)


def test_a_quote_under_the_minimum_length_is_not_used() -> None:
    letters = "لا يسمح بالتغيب أكثر من خمس عشرة".replace(" ", "")
    assert place(letters[:MIN_QUOTE_LENGTH]) == (("المادة 2",), FOUND)
    assert place(letters[: MIN_QUOTE_LENGTH - 1]) == (ALL, TOO_SHORT)
    assert place(" ".join(letters[: MIN_QUOTE_LENGTH - 1])) == (ALL, TOO_SHORT)  # spaces do not count
    assert place("") == (ALL, TOO_SHORT)


def test_the_position_in_the_document_decides_not_only_the_chunk_text() -> None:
    start = TEXT.index("ثم يحرم")  # a later piece of Article 3, without its heading
    chunk = Chunk("doc", start, len(TEXT), TEXT[start:], ["المادة 3"])
    assert place_quote("يحرم الطالب من التقدم للامتحان", chunk, TEXT).articles == ("المادة 3",)


def test_text_outside_every_article_has_no_article() -> None:
    text = "تعليمات تقسيط الرسوم الجامعية لسنة 2021\nالمادة (1): تسمى هذه التعليمات."
    chunk = Chunk("doc", 0, len(text), text, ["المادة 1"])
    assert place_quote("تعليمات تقسيط الرسوم الجامعية", chunk, text) == place_quote(text.split("\n")[0], chunk, text)
    assert place_quote("تعليمات تقسيط الرسوم الجامعية", chunk, text).articles == ()


def test_a_chunk_at_the_wrong_position_is_an_error() -> None:
    with pytest.raises(ValueError, match="Run python -m src.index"):
        place_quote("يحرم الطالب من التقدم للامتحان", Chunk("doc", 1, len(TEXT), TEXT, []), TEXT)


# --- Real documents ---


def test_q05_cites_article_20_although_its_chunk_also_has_article_19() -> None:
    """The search is not part of this test: with best.yaml, this chunk is at rank 7, and only 5 are used."""
    question = next(q for q in load_questions(EVAL_DIR / FILES["questions_draft.csv"]) if q.id == "q05")
    evidence = question.evidence[0]
    chunk = next(c for c in make_chunks(CONFIG) if c.doc_id == evidence.doc_id and c.start <= evidence.start < c.end)
    assert chunk.articles == ["المادة 19", "إنذار الطالب وفصله من التخصص", "المادة 20"]

    class FixedLLM:
        def complete(self, request: LLMRequest) -> LLMReply:
            citation = {"passage": 1, "quote": evidence.text.replace("\n", " ")}
            return LLMReply({"found": True, "answer": question.reference_answer, "citations": [citation]}, "test", 0.0)

    retrieved = RetrievedChunk(chunk.doc_id, chunk.start, chunk.end, chunk.text, chunk.articles, 1.0)
    result = generate(question.question, [retrieved], load_titles(), load_clean_texts(), FixedLLM(), CONFIG.generation)
    assert result.citations[0].articles == ("المادة 20",)
    assert result.citations[0].label().endswith("، المادة 20")


def test_the_evidence_of_every_question_gives_its_own_article() -> None:
    texts, chunks, checked = load_clean_texts(), make_chunks(CONFIG), 0
    for path, _ in QUESTION_SETS.values():
        for question in load_questions(path):
            for passage in question.evidence:
                text = texts[passage.doc_id]
                expected = tuple(labels_between(find_headings(text), passage.start, passage.end))
                chunk = next(c for c in chunks if c.doc_id == passage.doc_id and c.start <= passage.start and passage.end <= c.end)
                assert (place_quote(passage.text, chunk, text).articles, len(expected)) == (expected, 1)
                checked += 1
    assert checked == 60


# --- Counting the fallback ---


def test_the_fallback_is_counted_by_reason() -> None:
    rows = [{"check": check, "articles_in_chunk": n} for check, n in ((FOUND, 2), (MISSING, 1), (REPEATED, 3), (TOO_SHORT, 2), ("", ""))]
    assert summarize_checks(rows) == (
        "Citations: 4. found: 1, missing: 1, repeated: 1, too_short: 1\n"
        "Fallback used: 3 of 4. In 2 of them the chunk has more than one article."
    )
