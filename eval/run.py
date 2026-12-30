"""Run the evaluation against the real API and write eval/results.md.

    uv run python -m eval.run                  # all 30 questions, both prompts
    uv run python -m eval.run --split tune     # only the tuning half (for improving v2)

Every model reply is saved in eval/cache/ (ignored by Git), keyed by model, prompt and
question with its passages. An interrupted run continues where it stopped, and a
finished run can be repeated without any API calls.
"""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

from docproof.answer import PROMPT_VERSIONS, ChatFunction, answer_question
from docproof.config import load_settings
from docproof.llm import GeminiClient, LLMError, RateLimitError
from docproof.search import MODES, check_vectors_usable, search
from docproof.store import Index, Store, embed_with_cache
from eval.scoring import (
    EVAL_DIR,
    Row,
    load_manual_reviews,
    load_questions,
    render_results,
    score,
    search_hit,
    summary,
)

CACHE_DIR = EVAL_DIR / "cache"
SAMPLE_DOCS = EVAL_DIR.parent / "sample_docs"
RESULTS_PATH = EVAL_DIR / "results.md"
TOP_K = 4


def index_is_sample_docs(index: Index, folder: Path = SAMPLE_DOCS) -> bool:
    """The questions are about the sample documents, so the index must hold exactly them."""
    expected = {p.name for p in folder.iterdir() if p.is_file()}
    return {chunk.source for chunk in index.chunks} == expected


def cached_chat(chat: ChatFunction, model: str, cache_dir: Path) -> ChatFunction:
    """Wrap a chat function so each distinct request is sent to the API only once."""

    def wrapper(system: str, user: str) -> str:
        key = hashlib.sha256(json.dumps([model, system, user]).encode("utf-8")).hexdigest()
        path = cache_dir / f"{key}.json"
        if path.exists():
            reply: str = json.loads(path.read_text(encoding="utf-8"))["reply"]
            return reply
        reply = chat(system, user)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"model": model, "reply": reply}), encoding="utf-8")
        return reply

    return wrapper


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["tune", "holdout", "all"], default="all")
    parser.add_argument("--prompts", default=",".join(PROMPT_VERSIONS))
    args = parser.parse_args(argv)
    prompts = args.prompts.split(",")

    settings = load_settings()
    if not settings.has_api_key:
        print("error: the evaluation needs GEMINI_API_KEY in .env", file=sys.stderr)
        return 1
    questions = [q for q in load_questions() if args.split in ("all", q.split)]
    reviews = load_manual_reviews()
    rows: list[Row] = []

    with Store(settings.db_path) as store, GeminiClient(settings) as client:
        index = store.load_index()
        if not index_is_sample_docs(index):
            print(
                "error: the index does not hold exactly the sample documents (were other "
                "files uploaded?). Run `uv run docproof index sample_docs` first.",
                file=sys.stderr,
            )
            return 1
        check_vectors_usable(index, settings.embedding_model)
        chat = cached_chat(client.chat, settings.chat_model, CACHE_DIR)
        try:
            # One batched request embeds every question (cached after the first run).
            vectors, new = embed_with_cache(
                store,
                client,
                settings.embedding_model,
                [q.question for q in questions],
                settings.embed_batch_size,
            )
            print(f"{len(questions)} questions; {new} question embeddings requested.")
            for number, (question, vector) in enumerate(zip(questions, vectors, strict=True), 1):
                # Search hit rate is measured for every mode; answers use hybrid.
                hits: dict[str, bool | None] = {
                    mode: search_hit(
                        question,
                        [r.chunk for r in search(index, question.question, mode, TOP_K, vector)],
                    )
                    for mode in MODES
                }
                passages = [
                    r.chunk for r in search(index, question.question, "hybrid", TOP_K, vector)
                ]
                for prompt in prompts:
                    result = answer_question(question.question, passages, chat, prompt)
                    row = score(question, prompt, settings.chat_model, hits, result, reviews)
                    rows.append(row)
                    mark = "ok " if row.correct else "BAD"
                    print(
                        f"[{number:2}/{len(questions)}] {mark} {question.id} {prompt} "
                        f"{result.status}"
                    )
        except RateLimitError as error:
            print(f"\nStopped at a free-tier limit: {error}", file=sys.stderr)
            print(
                "Replies so far are cached; run the same command later to continue.",
                file=sys.stderr,
            )
            return 2
        except LLMError as error:
            print(f"\nStopped: {error}", file=sys.stderr)
            print(
                "Replies so far are cached; run the same command again to continue.",
                file=sys.stderr,
            )
            return 2

    for split in ("holdout", "tune"):
        subset = [r for r in rows if r.question.split == split]
        if not subset:
            continue
        print(f"\n{split}:")
        for prompt in prompts:
            counts = summary([r for r in subset if r.prompt == prompt])
            print(f"  {prompt}: " + ", ".join(f"{k.strip('*')} {v}" for k, v in counts.items()))

    if args.split == "all":
        RESULTS_PATH.write_text(
            render_results(
                rows,
                prompts,
                list(MODES),
                date.today().isoformat(),
                settings.chat_model,
                settings.embedding_model,
                len(index.chunks),
                TOP_K,
            ),
            encoding="utf-8",
            newline="\n",
        )
        print(f"\nWrote {RESULTS_PATH}")
    else:
        print("\n(results.md is only written for a run of all questions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
