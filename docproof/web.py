"""A small local web page: FastAPI serves one HTML page and a small JSON API.

Start it with `docproof serve`. It listens on 127.0.0.1 only, so other computers on
the network cannot reach it.
"""

import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from docproof.answer import MAX_QUESTION_CHARS, answer_question
from docproof.config import SettingsError, load_settings
from docproof.llm import GeminiClient, LLMError, RateLimitError
from docproof.search import SearchError, SearchResult, find_passages
from docproof.store import IndexReport, Store, StoreError, build_index

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"
TOP_K = 4
UPLOAD_SUFFIXES = {".pdf", ".txt", ".md"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # all files of one upload together
MAX_UPLOAD_FILES = 10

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


# --- the documents being searched -------------------------------------------------


def _index_json(report: IndexReport) -> dict[str, Any]:
    return {
        "chunks": report.chunks,
        "files": report.files,
        "warnings": report.warnings,
        "embeddings": report.embedding_model is not None,
    }


def _rebuild(folder: Path, empty_message: str) -> dict[str, Any]:
    """Replace the index with a folder. On any failure the old index is kept."""
    try:
        settings = load_settings()
        report = build_index(settings, folder)
    except StoreError:
        raise HTTPException(status_code=400, detail=empty_message) from None
    except SettingsError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except RateLimitError as error:
        raise HTTPException(status_code=429, detail=str(error)) from None
    except LLMError as error:
        raise HTTPException(status_code=502, detail=str(error)) from None
    return _index_json(report)


def safe_filename(name: str | None) -> str:
    """Keep only the last part of an uploaded file name, so it cannot point elsewhere."""
    base = (name or "").replace("\\", "/").split("/")[-1].strip()
    if not base or base.startswith("."):
        raise HTTPException(status_code=400, detail=f"Not a usable file name: {name!r}")
    if Path(base).suffix.lower() not in UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"{base}: only .pdf, .txt and .md files")
    return base


@app.get("/api/documents")
def documents() -> dict[str, Any]:
    """Which files the index holds, and whether AI answers are available."""
    settings = load_settings()
    sources: list[tuple[str, int]] = []
    if settings.db_path.exists():
        with Store(settings.db_path) as store:
            sources = store.sources()
    return {
        "answers": settings.has_api_key,  # False means search-only mode
        "sources": [{"source": name, "chunks": count} for name, count in sources],
    }


@app.post("/api/upload")
def upload(files: list[UploadFile]) -> dict[str, Any]:
    """Index uploaded files instead of the current documents.

    The files are written to a temporary folder only while they are indexed; the index
    keeps their text chunks, and the folder is deleted afterwards.
    """
    if not 1 <= len(files) <= MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Upload 1 to {MAX_UPLOAD_FILES} files.")
    with tempfile.TemporaryDirectory(prefix="docproof-upload-") as temp:
        folder = Path(temp)
        remaining = MAX_UPLOAD_BYTES
        for file in files:
            name = safe_filename(file.filename)
            if (folder / name).exists():
                raise HTTPException(status_code=400, detail=f"Two files are named {name}.")
            data = file.file.read(remaining + 1)
            if len(data) > remaining:
                raise HTTPException(status_code=413, detail="The upload is larger than 10 MB.")
            remaining -= len(data)
            if name.lower().endswith(".pdf") and not data.startswith(b"%PDF-"):
                raise HTTPException(status_code=400, detail=f"{name} is not a PDF file.")
            (folder / name).write_bytes(data)
        return _rebuild(
            folder,
            "None of the uploaded files had readable text (a scanned PDF has none). "
            "The previous documents are still being searched.",
        )


@app.post("/api/use-samples")
def use_samples() -> dict[str, Any]:
    """Go back to the made-up sample documents."""
    return _rebuild(SAMPLE_DOCS, "The sample documents could not be read.")
