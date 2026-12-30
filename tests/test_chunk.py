"""Chunks must have exact positions, stay within the limit, and name the right articles."""

import pytest

from src.chunk import CHUNK_SIZES, BgeM3TokenCounter, Chunk, chunk_document, load_clean_texts
from src.headings import find_headings, labels_between
from src.sentences import split_sentences

ARTICLE_COUNTS = {
    "admission_bachelor_2015_ar": 19,
    "ai_tools_2025_ar": 11,
    "bachelor_degree_2017_ar": 39,
    "discipline_instructions_ar": 34,
    "discipline_system_1999_ar": 23,
    "fees_installments_2021_ar": 8,
    "fees_refund_2019_ar": 10,
    "higher_education_law_17_2018_ar": 15,
    "master_degree_2012_ar": 58,
    "medical_insurance_2005_ar": 12,
    "phd_degree_2012_ar": 57,
    "scholarships_outstanding_ar": 9,
    "student_conduct_code_2017_ar": 11,
    "training_bachelor_2013_ar": 15,
    "universities_law_18_2018_ar": 41,
}


class WordCounter:
    """Count words, so the expected chunks in small examples can be worked out by hand."""

    def count(self, text: str) -> int:
        return len(text.split())


@pytest.fixture(scope="module")
def bge_m3() -> BgeM3TokenCounter:
    return BgeM3TokenCounter()


@pytest.fixture(scope="module")
def real_chunks(bge_m3: BgeM3TokenCounter) -> dict[tuple[str, int], list[Chunk]]:
    """Chunk all documents at all sizes once, because it takes a few seconds."""
    return {
        (doc_id, limit): chunk_document(doc_id, text, limit, bge_m3)
        for doc_id, text in load_clean_texts().items()
        for limit in CHUNK_SIZES
    }


def sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in split_sentences(text, find_headings(text))]


def labels(text: str) -> list[str | None]:
    return [heading.label for heading in find_headings(text)]


def labels_at(doc_id: str, passage: str) -> list[str]:
    """Return the labels of a passage that appears exactly once in a real document."""
    text = load_clean_texts()[doc_id]
    assert text.count(passage) == 1
    start = text.index(passage)
    return labels_between(find_headings(text), start, start + len(passage))


# --- Every chunk of every real document ---


def test_all_documents_and_sizes_are_tested(real_chunks: dict[tuple[str, int], list[Chunk]]) -> None:
    assert CHUNK_SIZES == (128, 256, 480)
    assert set(real_chunks) == {(doc_id, limit) for doc_id in ARTICLE_COUNTS for limit in CHUNK_SIZES}
    assert all(real_chunks.values())


def test_positions_give_exactly_the_chunk_text(real_chunks: dict[tuple[str, int], list[Chunk]]) -> None:
    for (doc_id, _), chunks in real_chunks.items():
        text = load_clean_texts()[doc_id]
        for chunk in chunks:
            assert chunk.doc_id == doc_id
            assert text[chunk.start : chunk.end] == chunk.text


def test_no_chunk_is_over_its_limit(
    real_chunks: dict[tuple[str, int], list[Chunk]], bge_m3: BgeM3TokenCounter
) -> None:
    for (_, limit), chunks in real_chunks.items():
        assert max(bge_m3.count(chunk.text) for chunk in chunks) <= limit


def test_chunks_do_not_overlap_and_lose_only_spaces(real_chunks: dict[tuple[str, int], list[Chunk]]) -> None:
    for (doc_id, _), chunks in real_chunks.items():
        text = load_clean_texts()[doc_id]
        position = 0
        for chunk in chunks:
            assert chunk.start >= position
            assert not text[position : chunk.start].strip()
            position = chunk.end
        assert not text[position:].strip()


def test_every_article_of_every_document_is_in_a_chunk(real_chunks: dict[tuple[str, int], list[Chunk]]) -> None:
    for (doc_id, _), chunks in real_chunks.items():
        found = {label for chunk in chunks for label in chunk.articles if label.startswith("المادة")}
        assert found == {f"المادة {number}" for number in range(1, ARTICLE_COUNTS[doc_id] + 1)}


def test_no_chunk_ends_with_a_heading_and_no_text(real_chunks: dict[tuple[str, int], list[Chunk]]) -> None:
    for (doc_id, _), chunks in real_chunks.items():
        text = load_clean_texts()[doc_id]
        for heading in find_headings(text):
            chunk = next(chunk for chunk in chunks if chunk.start <= heading.start < chunk.end)
            assert heading.label is None or text[heading.title_end : chunk.end].strip()


# --- Packing, long sentences and labels, on small examples ---


def test_whole_sentences_are_packed_up_to_the_limit() -> None:
    text = "واحد اثنان ثلاثة. أربعة خمسة. ستة سبعة ثمانية."
    chunks = chunk_document("doc", text, 5, WordCounter())
    assert [chunk.text for chunk in chunks] == ["واحد اثنان ثلاثة. أربعة خمسة.", "ستة سبعة ثمانية."]


def test_a_long_sentence_is_cut_at_commas_first() -> None:
    text = "واحد اثنان ثلاثة، أربعة خمسة ستة، سبعة ثمانية."
    chunks = chunk_document("doc", text, 4, WordCounter())
    assert [chunk.text for chunk in chunks] == ["واحد اثنان ثلاثة،", "أربعة خمسة ستة،", "سبعة ثمانية."]


def test_a_long_sentence_without_commas_is_cut_between_words() -> None:
    text = "واحد اثنان ثلاثة أربعة خمسة"
    chunks = chunk_document("doc", text, 2, WordCounter())
    assert [chunk.text for chunk in chunks] == ["واحد اثنان", "ثلاثة أربعة", "خمسة"]


def test_a_word_longer_than_the_limit_is_cut_without_losing_letters(bge_m3: BgeM3TokenCounter) -> None:
    text = "ظغضذ" * 100
    chunks = chunk_document("doc", text, 20, bge_m3)
    assert len(chunks) > 1
    assert "".join(chunk.text for chunk in chunks) == text
    assert max(bge_m3.count(chunk.text) for chunk in chunks) <= 20


def test_a_chunk_lists_all_its_articles_and_text_before_them_has_none() -> None:
    text = "عنوان التعليمات\n\nالمادة (1): نص أول.\nالمادة (2): نص ثان.\nالمادة (3): نص ثالث."
    chunks = chunk_document("doc", text, 8, WordCounter())
    assert [chunk.articles for chunk in chunks] == [["المادة 1"], ["المادة 2", "المادة 3"]]
    assert chunk_document("doc", text, 4, WordCounter())[0].articles == []


def test_a_later_part_of_a_long_article_keeps_its_number() -> None:
    text = "المادة (1): واحد اثنان. ثلاثة أربعة خمسة. ستة سبعة ثمانية."
    chunks = chunk_document("doc", text, 4, WordCounter())
    assert [chunk.articles for chunk in chunks] == [["المادة 1"]] * 3


def test_an_empty_document_has_no_chunks() -> None:
    assert chunk_document("doc", "\n", 128, WordCounter()) == []


# --- Headings ---


def test_article_counts_of_the_real_documents() -> None:
    texts = load_clean_texts()
    found = {doc_id: sum((label or "").startswith("المادة") for label in labels(text)) for doc_id, text in texts.items()}
    assert found == ARTICLE_COUNTS


@pytest.mark.parametrize(
    "heading",
    ["المادة (1):", "المادة ( 1 ):-", "المادة 1:", "المادَّة ( 1 ):-", "المادة(1) :-", "المادة 1 : 21", "المادة 1-أ- (2)", "المادة (1)(3):"],
)
def test_real_heading_styles(heading: str) -> None:
    assert labels(f"{heading} نص المادة.") == ["المادة 1"]


def test_a_reference_at_the_start_of_a_line_is_not_a_heading() -> None:
    assert labels_at("phd_degree_2012_ar", "المادة (26)، وتحديثها في ضوء المستجدات") == ["المادة 27"]
    assert labels_at("phd_degree_2012_ar", "المادة (26)، ويخصص لكل ورقة") == ["المادة 28"]


def test_the_notes_added_in_s03_are_not_headings() -> None:
    assert labels_at("discipline_system_1999_ar", "[عنوان أضفناه، وهو غير موجود في الوثيقة الأصلية]") == ["المادة 10"]
    assert labels_at("discipline_system_1999_ar", "[في الوثيقة الأصلية: 9):-]") == ["المادة 19"]
    assert labels_at("scholarships_outstanding_ar", "[في الوثيقة الأصلية: 24/7/20025]") == []


def test_section_headings_are_found_but_table_rows_are_not() -> None:
    texts = load_clean_texts()
    sections = {
        doc_id: [label for label in labels(texts[doc_id]) if label and not label.startswith("المادة")] for doc_id in texts
    }
    assert sections["fees_refund_2019_ar"] == ["أولا: ترصيد الرُّسوم وتحويلها", "ثانياً: رَد الرُّسوم", "ثالثاً: تأجيل الرُّسوم"]
    assert len(sections["bachelor_degree_2017_ar"]) == 12
    assert len(sections["master_degree_2012_ar"]) == 14
    assert len(sections["phd_degree_2012_ar"]) == 15
    assert sum(len(found) for found in sections.values()) == 3 + 12 + 14 + 15


def test_the_amendment_list_is_not_part_of_the_last_article() -> None:
    assert labels_at("universities_law_18_2018_ar", "14 - عدلت المادة 2 بموجب") == []
    assert labels_at("scholarships_outstanding_ar", "معدلة بقرار الرئيس رقم 7/1/43/8364") == []
    assert labels_at("bachelor_degree_2017_ar", "(16) عدلت المادة (14/د-3)") == ["ملاحظات"]


# --- Sentences ---


def test_a_line_break_alone_does_not_end_a_sentence() -> None:
    assert sentences("يقرر المجلس الخطط\nالدراسية. نص آخر؟ نعم") == ["يقرر المجلس الخطط\nالدراسية.", "نص آخر؟", "نعم"]


def test_new_items_and_blank_lines_start_a_new_sentence() -> None:
    assert sentences("ما يلي:\nأ- نص\n2) نص\n- نص\n\nنص") == ["ما يلي:", "أ- نص", "2) نص", "- نص", "نص"]


def test_dots_in_labels_and_numbers_do_not_end_a_sentence() -> None:
    assert sentences("أ. 1. معدل (3.65) نقطة.\nثانيا. نص.") == ["أ. 1. معدل (3.65) نقطة.", "ثانيا. نص."]


def test_a_heading_stays_with_the_text_after_it() -> None:
    text = "المادة (1): نص.\nالقبول\n\nالمادة (2):-\n\nأ. نص ثان."
    assert sentences(text) == ["المادة (1): نص.", "القبول\n\nالمادة (2):-\n\nأ. نص ثان."]


# --- Token counting ---


def test_tokens_are_counted_without_special_tokens_or_a_maximum(bge_m3: BgeM3TokenCounter) -> None:
    assert bge_m3.count("") == 0
    assert bge_m3.count("نص " * 10_000) >= 10_000
