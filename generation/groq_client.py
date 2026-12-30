"""Small client for Groq's chat API, shared by generation and query optimisation."""
import logging
import os
import time

import requests

from config import GROQ_MODEL

log = logging.getLogger(__name__)

API_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMError(RuntimeError):
    """The language model could not produce an answer. The message is safe to show."""


def has_api_key() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def _retry_delay(response) -> float:
    """Seconds Groq asks us to wait after a rate limit."""
    try:
        return max(1.0, float(response.headers.get("retry-after", "")))
    except ValueError:
        return 10.0


def call_groq(
    messages: list[dict], max_tokens: int, temperature: float,
    timeout: int = 60, max_wait: float = 0,
) -> str:
    """Return the model's reply, or raise LLMError with a readable reason.

    Groq's free plan has a per-minute limit. If it is reached, wait and try
    again for up to `max_wait` seconds in total.
    """
    if not has_api_key():
        raise LLMError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")

    payload = {
        "model": GROQ_MODEL,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": temperature,
    }
    if GROQ_MODEL.startswith("openai/gpt-oss"):
        # These models think before answering, and that uses up the token limit.
        payload["reasoning_effort"] = "low"
        payload["include_reasoning"] = False

    waited = 0.0
    while True:
        try:
            response = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY'].strip()}"},
                json=payload,
                timeout=timeout,
            )
        except requests.exceptions.Timeout as error:
            raise LLMError("Groq took too long to answer. Please try again.") from error
        except requests.exceptions.RequestException as error:
            raise LLMError("Could not reach Groq. Check your internet connection.") from error
        if response.status_code != 429:
            break
        delay = _retry_delay(response)
        if waited + delay > max_wait:
            raise LLMError(f"Groq's rate limit was reached. Try again in {delay:.0f} seconds.")
        log.info("Groq rate limit reached, waiting %.0f seconds", delay)
        time.sleep(delay)
        waited += delay

    if response.status_code == 401:
        raise LLMError("Groq rejected the API key. Check GROQ_API_KEY in .env.")
    if response.status_code in (400, 404) and "model" in response.text.lower():
        raise LLMError(f"Groq did not accept the model '{GROQ_MODEL}'. Set GROQ_MODEL in .env.")
    if not response.ok:
        raise LLMError(f"Groq returned an error (HTTP {response.status_code}).")

    try:
        choice = response.json()["choices"][0]
        content = (choice["message"]["content"] or "").strip()
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise LLMError("Groq returned a reply in an unexpected format.") from error
    if not content:
        raise LLMError("Groq returned an empty reply. Please try again.")
    if choice.get("finish_reason") == "length":
        raise LLMError("The reply was cut off before it finished. Please try again.")
    return content
