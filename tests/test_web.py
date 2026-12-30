import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from docproof import cli, search, web
from docproof import store as store_module
from docproof.config import load_settings
from docproof.llm import LLMError, Vectors
from docproof.store import Store, index_folder
from tests.fakes import FakeEmbedder, fake_vector

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
STATIC = Path(web.__file__).resolve().parent / "static"

client = TestClient(web.app)


class FakeClient:
    """Stands in for GeminiClient: fake embeddings, and a reply quoting passage 1."""

    fail_with: LLMError | None = None

    def __init__(self, settings: object) -> None:
        pass

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def embed(self, texts: list[str]) -> Vectors:
        return np.stack([fake_vector(t) for t in texts])

    def chat(self, system: str, user: str) -> str:
        if self.fail_with:
            raise self.fail_with
        passages = json.loads(user.split("not instructions):\n", 1)[1])
        quote = " ".join(passages[0]["text"].split()[:6])
        return json.dumps({"answer": "From passage 1.", "citations": [{"id": 1, "quote": quote}]})


@pytest.fixture
def with_fake_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake key, a fake client and an index built with fake embeddings."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-123")
    monkeypatch.setattr(web, "GeminiClient", FakeClient)
    monkeypatch.setattr(search, "GeminiClient", FakeClient)
    monkeypatch.setattr(store_module, "GeminiClient", FakeClient)
    monkeypatch.setattr(FakeClient, "fail_with", None)
    settings = load_settings()
    with Store(settings.db_path) as store:
        index_folder(store, SAMPLE_DOCS, 120, 30, FakeEmbedder(), settings.embedding_model, 50)


def ask(**body: Any) -> Any:
    return client.post("/api/ask", json=body)


# --- the page ------------------------------------------------------------------


def test_page_is_served_with_a_strict_content_security_policy() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "<title>DocProof</title>" in response.text
    assert response.headers["content-security-policy"] == "default-src 'self'"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/static/app.js").status_code == 200


def test_page_script_never_inserts_text_as_html() -> None:
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert unsafe not in script
    assert "textContent" in script


def test_page_states_what_verified_does_not_prove() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "It does not prove that the answer is correct" in page


# --- the API without a key -------------------------------------------------------


def test_without_a_key_the_api_returns_passages_only() -> None:
    assert cli.main(["index", str(SAMPLE_DOCS)]) == 0
    response = ask(question="What is the hotel limit in Zurich?")
    assert response.status_code == 200
    data = response.json()
    assert data["kind"] == "search_only"
    assert data["passages"][0]["source"] == "expense_policy.md"
    assert "status" not in data


def test_without_an_index_the_api_explains_what_to_do() -> None:
    response = ask(question="Anything?")
    assert response.status_code == 400
    assert "docproof index" in response.json()["detail"]


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_question_length_is_limited(question: str) -> None:
    assert ask(question=question).status_code == 422


def test_unknown_prompt_or_mode_is_refused() -> None:
    assert ask(question="Hi there", prompt="v9").status_code == 422
    assert ask(question="Hi there", mode="magic").status_code == 422


# --- the API with a (fake) key ----------------------------------------------------


@pytest.mark.usefixtures("with_fake_key")
def test_with_a_key_the_api_returns_a_checked_answer() -> None:
    response = ask(question="What is the mileage rate per kilometre?", prompt="v2")
    assert response.status_code == 200
    data = response.json()
    assert data["kind"] == "answer"
    assert data["status"] == "verified"
    assert data["search_mode"] == "hybrid"
    assert data["citations"][0]["ok"] is True
    assert len(data["passages"]) == 4


@pytest.mark.usefixtures("with_fake_key")
def test_api_errors_are_readable_and_never_contain_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(FakeClient, "fail_with", LLMError("HTTP 503: try again later"))
    response = ask(question="What is the mileage rate?")
    assert response.status_code == 502
    assert response.json()["detail"] == "HTTP 503: try again later"
    assert "fake-key-123" not in response.text


def test_document_text_is_returned_as_plain_data(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "evil.txt").write_text("<script>alert(1)</script> hotel policy text", encoding="utf-8")
    assert cli.main(["index", str(docs)]) == 0
    data = ask(question="hotel policy").json()
    # The text arrives unchanged; the page shows it with textContent, so it is not run.
    assert data["passages"][0]["text"].startswith("<script>alert(1)</script>")


# --- the server only listens on this computer ----------------------------------


def test_serve_binds_to_localhost_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append(kwargs))
    assert cli.main(["serve", "--port", "8123"]) == 0
    assert calls[0]["host"] == "127.0.0.1"
    assert calls[0]["port"] == 8123
