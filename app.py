"""The screen: ask a question, and see the answer, the cited articles and the source passages.

It calls the same answer() as the evaluation, with the recommended setup.

Usage: .venv\\Scripts\\python.exe -m streamlit run app.py
"""

import logging
import threading
from pathlib import Path

import streamlit as st

from src.config import load_config
from src.display import STYLE, cited_block, group_by_passage, is_uncertain, retrieved_block, text_block
from src.generate import LLMError, RateLimitError, is_arabic, load_titles
from src.pipeline import Answer, answer, load_pipeline

CONFIG_FILE = Path(__file__).resolve().parent / "configs" / "best.yaml"
MAX_QUESTION_LENGTH = 500

NOTES = (
    "هذه ليست خدمة رسمية، وقد تكون الإجابة خاطئة. راجع المصدر.",
    "This is not an official service. Answers can be wrong, so check the source.",
)
WORDS = {
    "ar": {
        "answer": "الإجابة",
        "sources": "المصادر",
        "uncertain": "لم نتمكن من تحديد مادة أحد الاقتباسات بدقة، لذلك ذُكرت جميع مواد هذا النص.",
        "retrieved": "كل النصوص التي أُعطيت للنموذج",
        "limit": "وصلنا إلى الحد المسموح من الأسئلة. يرجى المحاولة لاحقاً.",
        "no_reply": "خدمة الإجابة لا تستجيب الآن. يرجى المحاولة بعد قليل.",
        "setup": "التطبيق غير جاهز للعمل. التفاصيل في نافذة الأوامر.",
        "failed": "حدث خطأ غير متوقع. التفاصيل في نافذة الأوامر.",
    },
    "en": {
        "answer": "Answer",
        "sources": "Sources",
        "uncertain": "The exact article of one quote could not be identified, so every article in this passage is listed.",
        "retrieved": "All passages the model was given",
        "limit": "The question limit has been reached. Please try again later.",
        "no_reply": "The answer service is not responding. Please try again in a moment.",
        "setup": "The app is not ready to run. The details are in the terminal.",
        "failed": "Something unexpected went wrong. The details are in the terminal.",
    },
}
log = logging.getLogger("app")


@st.cache_resource(show_spinner=False)
def one_at_a_time() -> threading.Lock:
    """Return the one lock of this program. Streamlit can run two questions at once, the models cannot."""
    return threading.Lock()


def ask(question: str) -> tuple[Answer | None, str]:
    """Return the answer, or None and which message to show. The details go only to the terminal."""
    with one_at_a_time():
        try:
            config = load_config(CONFIG_FILE)
            load_pipeline(config)  # apart from the question, so a missing key or index has its own message
        except Exception:
            log.exception("The pipeline could not be loaded")
            return None, "setup"
        try:
            return answer(question, config), ""
        except RateLimitError as error:
            log.error("Rate limit: %s", error)
            return None, "limit"
        except LLMError as error:
            log.error("LLM error: %s", error)
            return None, "no_reply"
        except Exception:
            log.exception("The question could not be answered")
            return None, "failed"


def show_result(result: Answer, words: dict[str, str]) -> None:
    """Show the answer, each cited passage once, and everything that was retrieved."""
    st.subheader(words["answer"], anchor=False)
    st.html(text_block(result.text, "rag-answer"))
    if result.citations:
        st.subheader(words["sources"], anchor=False)
    for citations in group_by_passage(result.citations):
        if is_uncertain(citations):
            st.info(words["uncertain"])
        st.html(cited_block(citations))
    with st.expander(words["retrieved"]):
        titles = load_titles()
        for chunk in result.chunks:
            st.html(retrieved_block(chunk, titles))


def main() -> None:
    """Draw the page. Streamlit runs this again after every question."""
    st.set_page_config(page_title="University of Jordan regulations", page_icon="📘")
    st.html(STYLE)
    st.title("أنظمة وتعليمات الجامعة الأردنية", anchor=False, text_alignment="right")
    st.markdown("Ask about University of Jordan regulations, in Arabic or English.")
    with st.form("question_form"):
        question = st.text_area("السؤال · Question", max_chars=MAX_QUESTION_LENGTH)
        sent = st.form_submit_button("اسأل · Ask")
    for note in NOTES:  # one block for each language, so the full stops are on the right side
        st.html(text_block(note, "rag-note"))
    place = st.empty()  # everything below goes here, so an old answer is never under a new question
    if not sent:
        return
    if not question.strip():
        place.warning("اكتب سؤالاً أولاً · Please type a question first")
        return
    language = "ar" if is_arabic(question) else "en"
    with place, st.spinner("جارٍ البحث... · Searching... The first question can take a minute."):
        result, problem = ask(question)
    with place.container(key=f"result_{language}"):  # the CSS makes result_ar right to left
        if result is None:
            st.error(WORDS[language][problem])
        else:
            show_result(result, WORDS[language])


main()
