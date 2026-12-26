"""A small client for the Gemini API, using its OpenAI-compatible request format.

Only Google's endpoint is called (settings.base_url). "OpenAI-compatible" just means the
JSON looks like OpenAI's; no OpenAI account or key is involved.
"""

import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt

from docproof.config import Settings

# A 2-D float32 array: one row per text.
Vectors = npt.NDArray[np.float32]

BACKOFF_SECONDS = 2.0  # first wait before a retry; doubles on each attempt
MAX_RETRY_AFTER = 60.0  # never wait longer than this, whatever the server asks


class LLMError(Exception):
    """An API call failed. The message is safe to show: no key, headers or request."""


class RateLimitError(LLMError):
    """The free-tier rate limit was reached and retrying did not help."""


class GeminiClient:
    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not settings.has_api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env (see .env.example).")
        self._settings = settings
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None
        self._http = httpx.Client(
            base_url=settings.base_url,
            headers={"Authorization": f"Bearer {settings.api_key}"},
            timeout=settings.request_timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> GeminiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed(self, texts: list[str]) -> Vectors:
        """Return one embedding per text, in the same order, as a float32 matrix."""
        if not texts:
            raise ValueError("embed() needs at least one text")
        data = self._post("embeddings", {"model": self._settings.embedding_model, "input": texts})
        try:
            # Gemini leaves out "index" when it is 0 (its default value), so a missing
            # index means 0. The check below still catches a reply with gaps or repeats.
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            positions = [item.get("index", 0) for item in items]
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError, AttributeError) as error:
            raise LLMError(f"embeddings reply had an unexpected shape ({error!r})") from None
        if len(vectors) != len(texts):
            raise LLMError(f"asked for {len(texts)} embeddings but received {len(vectors)}")
        if positions != list(range(len(texts))):
            raise LLMError("embeddings reply had missing or repeated positions")
        return np.array(vectors, dtype=np.float32)

    def chat(self, system: str, user: str) -> str:
        """Send one system and one user message; return the model's reply text."""
        body = {
            "model": self._settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = self._post("chat/completions", body)
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise LLMError(f"chat reply had an unexpected shape ({error!r})") from None
        if not isinstance(content, str) or content.strip() == "":
            reason = choice.get("finish_reason", "unknown") if isinstance(choice, dict) else "?"
            raise LLMError(f"the model returned no text (finish_reason: {reason})")
        return content

    # --- internals ------------------------------------------------------------

    def _wait_for_turn(self) -> None:
        """Keep at least min_request_interval seconds between requests."""
        if self._last_request is not None:
            elapsed = self._clock() - self._last_request
            remaining = self._settings.min_request_interval - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request = self._clock()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        attempts = self._settings.max_retries + 1
        problem = ""
        for attempt in range(attempts):
            self._wait_for_turn()
            retry_after: float | None = None
            try:
                response = self._http.post(path, json=body)
            except httpx.TransportError as error:
                # Timeouts and connection failures. Only the error type is shown,
                # because the full text could include request details.
                problem = f"connection problem ({type(error).__name__})"
            else:
                if response.status_code == 200:
                    return self._read_json(response)
                problem = self._describe(response)
                if response.status_code == 429 and _is_daily_limit(problem):
                    raise RateLimitError(
                        "The free daily limit for this model is used up. "
                        "Try again after midnight Pacific time. " + problem
                    )
                if response.status_code != 429 and response.status_code < 500:
                    raise LLMError(problem)  # other 4xx errors will not fix themselves
                retry_after = _retry_after_seconds(response)

            if attempt + 1 < attempts:
                delay = BACKOFF_SECONDS * 2**attempt
                if retry_after is not None:
                    delay = max(delay, retry_after)
                self._sleep(min(delay, MAX_RETRY_AFTER))

        if problem.startswith("HTTP 429"):
            raise RateLimitError(
                f"Still rate limited after {attempts} attempts. Wait a minute, or increase "
                f"DOCPROOF_MIN_REQUEST_INTERVAL. {problem}"
            )
        raise LLMError(f"Gave up after {attempts} attempts: {problem}")

    def _read_json(self, response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError:
            raise LLMError("the API reply was not valid JSON") from None
        if not isinstance(data, dict):
            raise LLMError("the API reply was not a JSON object")
        return data

    def _describe(self, response: httpx.Response) -> str:
        """A short, readable error: status code plus the API's own message, if any."""
        message = ""
        try:
            data = response.json()
            if isinstance(data, list) and data:  # Gemini sometimes wraps errors in a list
                data = data[0]
            if isinstance(data, dict) and isinstance(data.get("error"), dict):
                message = str(data["error"].get("message", ""))
        except ValueError:
            pass
        message = message.replace(self._settings.api_key, "***")[:300]
        text = f"HTTP {response.status_code}"
        return f"{text}: {message}" if message else text


def _is_daily_limit(problem: str) -> bool:
    lowered = problem.lower()
    return "per day" in lowered or "perday" in lowered


def _retry_after_seconds(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after", "")
    try:
        return float(raw)
    except ValueError:
        return None
