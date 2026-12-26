"""A small local web page: FastAPI serves one HTML page and one JSON endpoint.

Start it with `docproof serve`. It listens on 127.0.0.1 only, so other computers on
the network cannot reach it.
"""

from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from docproof.answer import MAX_QUESTION_CHARS, answer_question
from docproof.config import SettingsError, load_settings
from docproof.llm import GeminiClient, LLMError, RateLimitError
from docproof.search import SearchError, SearchResult, find_passages
from docproof.store import StoreError

STATIC_DIR = Path(__file__).resolve().parent / "static"
TOP_K = 4

app = FastAPI(title="DocProof", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def security_headers(request: Request, call_next: Any) -> Response:
    response: Response = await call_next(request)
    # Only scripts and styles from this app may run: no inline or outside code.
    response.headers["Content-Security-Policy"] = "default-src 'self'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    question: Question
    prompt: Literal["v1", "v2"] = "v2"
    mode: Literal["vector", "keyword", "hybrid"] | None = None


def _passages_json(results: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {"id": n, "source": r.chunk.location(), "text": r.chunk.text, "score": r.score}
        for n, r in enumerate(results, start=1)
    ]


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    """Answer a question and check its quotes. Without a key, return passages only."""
    try:
        settings = load_settings()
        if not settings.has_api_key:
            results, used_mode = find_passages(settings, request.question, "keyword", TOP_K)
            return {
                "kind": "search_only",
                "search_mode": used_mode,
                "passages": _passages_json(results),
            }

        results, used_mode = find_passages(settings, request.question, request.mode, TOP_K)
        with GeminiClient(settings) as client:
            result = answer_question(
                request.question, [r.chunk for r in results], client.chat, request.prompt
            )
    except (StoreError, SearchError, SettingsError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except RateLimitError as error:
        raise HTTPException(status_code=429, detail=str(error)) from None
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from None

    return {
        "kind": "answer",
        "search_mode": used_mode,
        "prompt": request.prompt,
        "chat_model": settings.chat_model,
        "status": result.status,
        "answer": result.answer,
        "problem": result.problem,
        "citations": [
            {"id": c.id, "source": c.source, "quote": c.quote, "ok": c.ok, "reason": c.reason}
            for c in result.citations
        ],
        "passages": _passages_json(results),
    }
