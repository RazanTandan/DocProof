import json
from collections.abc import Callable

import httpx
import pytest

from docproof.config import Settings
from docproof.llm import GeminiClient, LLMError, RateLimitError

KEY = "test-key-abc123"
Handler = Callable[[httpx.Request], httpx.Response]


def embeddings_reply(count: int) -> httpx.Response:
    # Returned in reverse order on purpose: the client must sort by "index".
    data = [{"index": i, "embedding": [float(i), 1.0]} for i in reversed(range(count))]
    return httpx.Response(200, json={"data": data})


def error_reply(status: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status, "message": message}})


class Recorder:
    """Plays back a list of replies (or exceptions) and records every request."""

    def __init__(self, replies: list[httpx.Response | Exception]) -> None:
        self.replies = replies
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies[len(self.requests) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_client(handler: Handler, sleeps: list[float], **overrides: float | int) -> GeminiClient:
    settings = Settings(api_key=KEY, min_request_interval=0, max_retries=3)
    if overrides:
        settings = Settings(**{**settings.__dict__, **overrides})
    return GeminiClient(settings, transport=httpx.MockTransport(handler), sleep=sleeps.append)


def test_embed_returns_vectors_in_input_order() -> None:
    recorder = Recorder([embeddings_reply(3)])
    vectors = make_client(recorder, []).embed(["a", "b", "c"])
    assert vectors.tolist() == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]

    request = recorder.requests[0]
    assert request.url.path.endswith("/v1beta/openai/embeddings")
    assert json.loads(request.content) == {
        "model": "gemini-embedding-001",
        "input": ["a", "b", "c"],
    }


def test_missing_index_means_zero_as_in_real_gemini_replies() -> None:
    # Shape seen from the real API: the first item has no "index" field.
    reply = httpx.Response(
        200,
        json={"data": [{"embedding": [1.0, 0.0]}, {"index": 1, "embedding": [0.0, 1.0]}]},
    )
    vectors = make_client(Recorder([reply]), []).embed(["a", "b"])
    assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_repeated_positions_are_rejected() -> None:
    # Two items without "index" would both mean position 0.
    reply = httpx.Response(200, json={"data": [{"embedding": [1.0]}, {"embedding": [2.0]}]})
    with pytest.raises(LLMError, match="positions"):
        make_client(Recorder([reply]), []).embed(["a", "b"])


def test_chat_sends_system_and_user_messages_and_returns_the_text() -> None:
    reply = httpx.Response(
        200, json={"choices": [{"message": {"role": "assistant", "content": '{"answer": null}'}}]}
    )
    recorder = Recorder([reply])
    assert make_client(recorder, []).chat("SYSTEM", "USER") == '{"answer": null}'
    request = recorder.requests[0]
    assert request.url.path.endswith("/v1beta/openai/chat/completions")
    assert json.loads(request.content) == {
        "model": "gemini-3.5-flash-lite",
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "user", "content": "USER"},
        ],
    }


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]},
        {"choices": [{"message": {"content": "   "}}]},
        {"nothing": True},
    ],
)
def test_chat_without_text_raises_llm_error(body: dict[str, object]) -> None:
    with pytest.raises(LLMError):
        make_client(Recorder([httpx.Response(200, json=body)]), []).chat("S", "U")


def test_key_is_sent_only_in_the_authorization_header() -> None:
    recorder = Recorder([embeddings_reply(1)])
    make_client(recorder, []).embed(["hello"])
    request = recorder.requests[0]
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in str(request.url)
    assert KEY not in request.content.decode()


def test_retries_429_and_5xx_and_connection_errors_with_growing_waits() -> None:
    sleeps: list[float] = []
    recorder = Recorder(
        [
            error_reply(429, "Resource exhausted"),
            error_reply(503, "Unavailable"),
            httpx.ConnectError("connection refused"),
            embeddings_reply(1),
        ]
    )
    vectors = make_client(recorder, sleeps).embed(["hello"])
    assert len(vectors) == 1
    assert len(recorder.requests) == 4
    assert sleeps == [2.0, 4.0, 8.0]


def test_retry_after_header_is_respected() -> None:
    sleeps: list[float] = []
    busy = httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow"}})
    make_client(Recorder([busy, embeddings_reply(1)]), sleeps).embed(["hello"])
    assert sleeps == [7.0]


def test_gives_up_after_the_retry_limit() -> None:
    sleeps: list[float] = []
    recorder = Recorder([error_reply(429, "Resource exhausted")] * 4)
    with pytest.raises(RateLimitError, match="after 4 attempts"):
        make_client(recorder, sleeps).embed(["hello"])
    assert len(recorder.requests) == 4  # 1 attempt + max_retries (3)
    assert len(sleeps) == 3  # no pointless wait after the last attempt


def test_server_errors_give_up_with_a_readable_message() -> None:
    recorder = Recorder([error_reply(500, "Internal error")] * 4)
    with pytest.raises(LLMError, match="Gave up after 4 attempts: HTTP 500: Internal error"):
        make_client(recorder, []).embed(["hello"])


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_other_4xx_errors_are_not_retried(status: int) -> None:
    sleeps: list[float] = []
    recorder = Recorder([error_reply(status, "Bad request")])
    with pytest.raises(LLMError, match=f"HTTP {status}: Bad request"):
        make_client(recorder, sleeps).embed(["hello"])
    assert len(recorder.requests) == 1
    assert sleeps == []


def test_daily_limit_stops_at_once() -> None:
    recorder = Recorder([error_reply(429, "Quota exceeded for requests per day")])
    with pytest.raises(RateLimitError, match="daily limit"):
        make_client(recorder, []).embed(["hello"])
    assert len(recorder.requests) == 1


def test_error_message_never_contains_the_key() -> None:
    recorder = Recorder([error_reply(400, f"API key {KEY} not valid")])
    with pytest.raises(LLMError) as caught:
        make_client(recorder, []).embed(["hello"])
    assert KEY not in str(caught.value)
    assert "***" in str(caught.value)


def test_connection_error_message_hides_request_details() -> None:
    recorder = Recorder([httpx.ConnectError(f"failed for {KEY}")] * 4)
    with pytest.raises(LLMError) as caught:
        make_client(recorder, []).embed(["hello"])
    assert "ConnectError" in str(caught.value)
    assert KEY not in str(caught.value)


def test_error_wrapped_in_a_list_is_read() -> None:
    reply = httpx.Response(400, json=[{"error": {"message": "Invalid model"}}])
    with pytest.raises(LLMError, match="HTTP 400: Invalid model"):
        make_client(Recorder([reply]), []).embed(["hello"])


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(200, json={"data": [{"wrong": 1}]}),
        httpx.Response(200, json={"data": []}),
    ],
)
def test_unexpected_replies_raise_llm_error(reply: httpx.Response) -> None:
    with pytest.raises(LLMError):
        make_client(Recorder([reply]), []).embed(["hello"])


def test_waits_between_requests_to_respect_the_rate_limit() -> None:
    sleeps: list[float] = []
    recorder = Recorder([embeddings_reply(1), embeddings_reply(1)])
    settings = Settings(api_key=KEY, min_request_interval=4.0)
    client = GeminiClient(
        settings,
        transport=httpx.MockTransport(recorder),
        sleep=sleeps.append,
        clock=lambda: 100.0,  # time stands still, so the full interval must be waited
    )
    client.embed(["one"])
    client.embed(["two"])
    assert sleeps == [4.0]


def test_client_refuses_to_start_without_a_key() -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        GeminiClient(Settings(api_key=""))
