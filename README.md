# DocProof

[![CI](https://github.com/RazanTandan/DocProof/actions/workflows/ci.yml/badge.svg)](https://github.com/RazanTandan/DocProof/actions/workflows/ci.yml)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Ask questions about your documents and get answers whose quotes are checked in code.**

DocProof finds the relevant passages, asks a language model for an answer with exact quotes, then uses plain Python (not the model) to check that every quote really appears in the passage it cites.

![DocProof answering a question with a checked quote](docs/screenshot.png)

## Why

AI assistants answer questions about documents confidently, even when the answer is wrong or the quoted source does not exist. DocProof makes every source checkable.

## How it works

```mermaid
flowchart LR
    D[Documents] --> C[Chunks] --> E[Embeddings] --> S[(SQLite)]
    Q[Question] --> R[Hybrid search]
    S --> R --> L[LLM: answer + quotes] --> V[Quote check in code] --> A[Answer + status]
```

1. **Search.** Documents are split into overlapping 120-word chunks. Each question is matched with vector search (Gemini embeddings, cosine similarity) and keyword search (BM25), merged with reciprocal rank fusion.
2. **Answer.** The top 4 passages are sent to the model as numbered JSON data. It must reply in JSON with an answer and a word-for-word quote for each claim.
3. **Verify.** Each quote must cite a passage that was actually sent, have at least 3 words, and match that passage exactly, ignoring only case, spacing and curly quotation marks. No fuzzy matching.

| Status | Meaning |
|---|---|
| `verified` | At least one citation, and every quote was found in its passage |
| `unverified` | A quote is missing, invented, too short or from the wrong passage, or the reply was unreadable |
| `not_found` | The model reported that the passages do not contain the answer |

> **`verified` means the quotes are real. It does not prove the answer is correct.**

## Tech stack

| Layer | Technology | Role |
|---|---|---|
| Language | **Python 3.14**, managed with **uv** | Runtime and dependencies |
| LLM and embeddings | **Google Gemini API** (free tier): `gemini-3.5-flash-lite`, `gemini-embedding-001` | Answers and semantic search |
| API client | **httpx** | Direct HTTP calls, with retries and rate limiting; no LLM framework |
| Retrieval | **NumPy** (cosine similarity) and a hand-written **BM25** | Vector, keyword and hybrid search |
| Storage | **SQLite** | Chunks, embeddings and embedding cache |
| PDF parsing | **pypdf** | Text extraction, page by page |
| Web | **FastAPI** and **uvicorn**, plain HTML and JavaScript | Local web page and JSON API |
| Quality | **pytest**, **mypy** (strict), **ruff** | Tests, type checking, linting and formatting |
| CI | **GitHub Actions** | Runs every check on each push |

## Results

On 15 held-back questions (from a set of 30), with `gemini-3.5-flash-lite`:

| | Prompt v1 (baseline) | Prompt v2 (improved) |
|---|---|---|
| Correct answers | 14/15 | 15/15 |
| Verified but wrong | 0/11 | 0/12 |
| Quotes that were real | 12/12 | 14/14 |

Hybrid and vector search found the right passage for 24/24 questions; keyword search alone found 21/24. The sample is small and the documents are simple, so treat these as a sanity check, not a benchmark. Full results, including every failure: [`eval/results.md`](eval/results.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.14 if needed.

```bash
git clone https://github.com/RazanTandan/DocProof.git
cd DocProof
uv sync
uv run docproof index sample_docs
uv run docproof ask "How many days of annual leave do full-time employees get?"
uv run docproof serve        # web page at http://127.0.0.1:8000
```

Without an API key, DocProof runs in **search-only mode** and shows matching passages. For AI answers:

1. Create a free key in [Google AI Studio](https://aistudio.google.com/). Billing is not needed.
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY`.
3. Run `uv run docproof index sample_docs` again.

| Command | What it does |
|---|---|
| `docproof index <folder>` | Read `.txt`, `.md` and text-based `.pdf` files and build the index |
| `docproof search "<question>" --mode hybrid\|vector\|keyword` | Show matching passages only |
| `docproof ask "<question>" --prompt v1\|v2` | Answer and check the quotes |
| `docproof serve` | Start the local web page |
| `python -m eval.run` | Run the evaluation |

Prefix each with `uv run`. Run `uv run pytest` for the tests, which need no key.

> **Privacy:** Google may use content sent on the free tier to improve its products. The included documents are fictional; do not index private files.

## Limitations

- A real quote can still be misread or taken out of context, so a `verified` answer can be wrong.
- Treating documents as data reduces prompt injection but does not eliminate it.
- Scanned PDFs (images without text) are not supported.
- Built for small, local document sets, not thousands of files.

## Roadmap

- A harder evaluation on real, longer documents with multi-passage questions
- A separate check that each quote actually supports the answer
- Stemming for keyword search

## Project structure

```
docproof/      core package: documents, llm, store, search, answer, cli, web
eval/          questions, evaluation script, results
sample_docs/   fictional company policies
tests/         unit tests (no network)
docs/          design decisions, screenshot
```

## About

Developed with AI assistance (Claude Code), with each milestone reviewed and approved by me; design decisions are recorded in [`docs/decisions.md`](docs/decisions.md). Licensed under [MIT](LICENSE).
