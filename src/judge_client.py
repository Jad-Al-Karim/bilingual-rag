"""Call the judge LLM at Groq, and stop cleanly when the daily limit is used up.

The judge has its own client, because its API and limits differ from the generator's.
"""

import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import yaml
from dotenv import dotenv_values

from src.config import build
from src.generate import ENV_FILE, TEMPORARY_ERRORS, TIMEOUT_SECONDS, WAITS_SECONDS, LLMError, RateLimiter, RateLimitError

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# A limit per minute passes within this time. A longer wait means the limit per day.
LONGEST_WAIT_SECONDS = 90
DURATION_PART = re.compile(r"([\d.]+)(ms|s|m|h|d)")
SECONDS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}


@dataclass(frozen=True)
class JudgeConfig:
    """Everything that can change a verdict, and the speed."""

    provider: str
    model: str
    reasoning_effort: str
    temperature: float
    seed: int
    max_completion_tokens: int
    requests_per_minute: int


@dataclass(frozen=True)
class JudgeReply:
    """The filled-in form, what it cost, and the limits that Groq reported with it."""

    form: dict[str, Any]
    model: str
    fingerprint: str  # differs between requests to the same model, so it does not show a change of judge
    prompt_tokens: int
    cached_tokens: int  # part of prompt_tokens; Groq does not count them towards the limits
    completion_tokens: int
    limits: dict[str, str]


class JudgeClient(Protocol):
    """Anything that fills in a form, so tests need no network."""

    def complete(self, prompt: str, form_name: str, form: dict[str, Any]) -> JudgeReply:
        """Return the reply, or raise LLMError."""
        ...


def load_judge_config(path: Path) -> JudgeConfig:
    """Read the judge's YAML file. A missing or unknown setting is an error."""
    return build(JudgeConfig, yaml.safe_load(path.read_text(encoding="utf-8")), path.name)


def seconds_in(duration: str) -> float:
    """Turn a time such as "2m59.56s" or "7.66s" or "12" into seconds."""
    parts = DURATION_PART.findall(duration)
    return sum(float(number) * SECONDS[unit] for number, unit in parts) if parts else float(duration or 0)


class GroqClient:
    """Ask for a reply in a fixed JSON form, from one model only."""

    def __init__(
        self,
        api_key: str,
        config: JudgeConfig,
        limiter: RateLimiter,
        http: httpx.Client | None = None,
        wait: Callable[[float], None] = time.sleep,
    ) -> None:
        """Keep the key. Tests pass their own http and wait."""
        self._api_key = api_key
        self._config = config
        self._limiter = limiter
        self._http = http or httpx.Client(timeout=TIMEOUT_SECONDS)
        self._wait = wait

    def complete(self, prompt: str, form_name: str, form: dict[str, Any]) -> JudgeReply:
        """Send the request. Wait for a limit per minute, but stop at a limit per day."""
        problem, limited = "", False
        for wait in (0, *WAITS_SECONDS):
            self._wait(wait)
            self._limiter.wait_for_turn()
            try:
                response = self._http.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=self._body(prompt, form_name, form),
                )
            except httpx.TransportError as error:
                problem, limited = type(error).__name__, False
                continue
            if response.status_code == 200:
                return self._read(response)
            problem = f"HTTP {response.status_code} {response.text[:500]}".replace(self._api_key, "<key>")
            limited = response.status_code == 429
            if limited:
                pause = seconds_in(response.headers.get("retry-after", "0"))
                if pause > LONGEST_WAIT_SECONDS or "per day" in response.text:
                    raise RateLimitError(f"The daily limit of {self._config.model} is used up. Try again in {pause / 60:.0f} minutes.")
                self._wait(pause)
            elif response.status_code not in TEMPORARY_ERRORS:
                break
        raise (RateLimitError if limited else LLMError)(f"{self._config.model} did not answer: {problem}")

    def _body(self, prompt: str, form_name: str, form: dict[str, Any]) -> dict[str, Any]:
        """Return the request. Everything is in the user message, as Groq advises for reasoning models."""
        return {
            "model": self._config.model,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": self._config.reasoning_effort,
            "include_reasoning": False,
            "temperature": self._config.temperature,
            "seed": self._config.seed,
            "max_completion_tokens": self._config.max_completion_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": form_name, "strict": True, "schema": form}},
        }

    def _read(self, response: httpx.Response) -> JudgeReply:
        """Take the form out of the reply, and refuse one that is cut off or from another model."""
        data = response.json()
        if data.get("model") != self._config.model:
            raise LLMError(f"Asked for {self._config.model}, but {data.get('model')} answered")
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise LLMError(f"The reply is incomplete: {choice['finish_reason']}")
        try:
            form = json.loads(choice["message"]["content"])
        except json.JSONDecodeError as error:
            raise LLMError("The reply is not valid JSON") from error
        usage: Mapping[str, Any] = data["usage"]
        return JudgeReply(
            form=form,
            model=data["model"],
            fingerprint=data.get("system_fingerprint") or "",
            prompt_tokens=usage["prompt_tokens"],
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            completion_tokens=usage["completion_tokens"],
            limits={name: value for name, value in response.headers.items() if name.startswith("x-ratelimit")},
        )


def build_judge(config: JudgeConfig, env_file: Path = ENV_FILE) -> GroqClient:
    """Return the client, with the key from .env and nowhere else."""
    secrets = dotenv_values(env_file)
    if (secrets.get("JUDGE_PROVIDER") or "").lower() != config.provider:
        raise ValueError(f"JUDGE_PROVIDER in .env must be {config.provider}, like the config")
    if (secrets.get("GENERATOR_PROVIDER") or "").lower() == config.provider:
        raise ValueError("The judge must not be from the generator's provider")
    if not secrets.get("JUDGE_API_KEY"):
        raise ValueError("JUDGE_API_KEY is missing in .env")
    return GroqClient(secrets["JUDGE_API_KEY"], config, RateLimiter(config.requests_per_minute))
