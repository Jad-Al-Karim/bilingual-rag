"""Answer a question: find the chunks, then let the LLM answer from them.

The app and the evaluation both call answer(), so the reported numbers describe the real app.

Usage: python -m src.pipeline --config configs/bge_m3_256.yaml "ما هي عقوبة الغش في الامتحان؟"
"""

import argparse
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from src.chunk import load_clean_texts
from src.config import Config, load_config
from src.embed import SentenceTransformerEmbedder
from src.generate import Citation, LLMClient, LLMError, build_llm, generate, load_titles
from src.index import open_database
from src.rerank import build_search
from src.retrieve import RetrievedChunk, Retriever, open_collection


@dataclass(frozen=True)
class Answer:
    """What the app shows and the evaluation scores."""

    text: str
    found: bool  # False for the fixed "not found" reply
    citations: list[Citation]
    chunks: list[RetrievedChunk]  # everything the LLM was given, best first
    retrieval_seconds: float
    generation_seconds: float  # the time of the real LLM call, also when from_cache is True
    from_cache: bool
    model_version: str

    @property
    def latency_seconds(self) -> float:
        """Return the time without the cache, so repeated runs do not look faster than the app."""
        return self.retrieval_seconds + self.generation_seconds


class Pipeline:
    """The parts of one setup, loaded once and used for every question."""

    def __init__(
        self, retriever: Retriever, llm: LLMClient, titles: dict[str, str], texts: Mapping[str, str], config: Config
    ) -> None:
        """Take the parts from outside, so the retriever can be swapped. texts are the clean documents."""
        self._retriever = retriever
        self._llm = llm
        self._titles = titles
        self._texts = texts
        self._config = config

    def answer(self, question: str) -> Answer:
        """Return the answer with its sources, or the fixed "not found" reply."""
        if not question.strip():
            raise ValueError("The question is empty")
        started = time.perf_counter()
        chunks = self._retriever.retrieve(question, self._config.generation.top_k)
        retrieval_seconds = time.perf_counter() - started
        generated = generate(question, chunks, self._titles, self._texts, self._llm, self._config.generation)
        return Answer(
            text=generated.text,
            found=generated.found,
            citations=generated.citations,
            chunks=chunks,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generated.reply.seconds,
            from_cache=generated.reply.from_cache,
            model_version=generated.reply.model_version,
        )


@cache
def load_pipeline(config: Config) -> Pipeline:
    """Load the parts of this config. Kept in memory, because the embedding model takes seconds."""
    llm = build_llm(config.generation)  # first, so a missing key is reported at once
    collection = open_collection(open_database(), config)
    retriever = build_search(config, collection, SentenceTransformerEmbedder(config.embedding))
    return Pipeline(retriever, llm, load_titles(), load_clean_texts(), config)


def answer(question: str, config: Config) -> Answer:
    """Answer one question with one setup."""
    return load_pipeline(config).answer(question)


def format_answer(question: str, result: Answer) -> str:
    """Return the question, answer, sources and time for the screen."""
    labels = dict.fromkeys(citation.label() for citation in result.citations)  # each source once
    sources = [f"  - {label}" for label in labels] or ["  (none)"]
    origin = "cache" if result.from_cache else "API"
    return "\n".join(
        [
            f"\n=== {question}\n",
            result.text,
            "\nSources:",
            *sources,
            f"\nRetrieval {result.retrieval_seconds:.2f} s, LLM {result.generation_seconds:.2f} s "
            f"({origin}, {result.model_version})",
        ]
    )


def main() -> int:
    """Answer each question on the command line."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Answer questions from the regulations")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("questions", nargs="+")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    failed = False
    for question in arguments.questions:
        try:
            print(format_answer(question, answer(question, config)), flush=True)
        except LLMError as error:  # the other questions may still work
            print(f"\n=== {question}\n\nERROR: {error}", flush=True)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
