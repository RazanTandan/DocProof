"""Command line interface: `docproof <command> ...`."""

import argparse
import sys
from pathlib import Path

from docproof.answer import MAX_QUESTION_CHARS, PROMPT_VERSIONS, answer_question
from docproof.config import Settings, SettingsError, load_settings
from docproof.documents import DocumentError, load_folder
from docproof.llm import GeminiClient, LLMError
from docproof.search import MODES, Mode, SearchError, SearchResult, check_vectors_usable, search
from docproof.store import Store, StoreError, embed_with_cache, index_folder


def cmd_chunks(folder: Path) -> int:
    """Print every chunk of a folder, with its file name and page number."""
    settings = load_settings()
    result = load_folder(folder, settings.chunk_words, settings.chunk_overlap)
    for chunk in result.chunks:
        words = len(chunk.text.split())
        print(f"--- [{chunk.location()}] chunk {chunk.index} ({words} words)")
        print(chunk.text)
        print()
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(
        f"{len(result.chunks)} chunks from {result.files_read} files "
        f"({settings.chunk_words} words each, {settings.chunk_overlap} overlapping)"
    )
    return 0


def cmd_index(folder: Path) -> int:
    settings = load_settings()
    with Store(settings.db_path) as store:
        if settings.has_api_key:
            with GeminiClient(settings) as client:
                report = index_folder(
                    store,
                    folder,
                    settings.chunk_words,
                    settings.chunk_overlap,
                    client,
                    settings.embedding_model,
                    settings.embed_batch_size,
                )
        else:
            print(
                "No GEMINI_API_KEY: indexing text only. Keyword search will work; "
                "vector and hybrid search need a key.",
                file=sys.stderr,
            )
            report = index_folder(
                store,
                folder,
                settings.chunk_words,
                settings.chunk_overlap,
                None,
                settings.embedding_model,
                settings.embed_batch_size,
            )
    for warning in report.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    print(f"Indexed {report.chunks} chunks from {report.files} files into {settings.db_path}")
    if report.embedding_model:
        cached = report.chunks - report.newly_embedded
        print(
            f"Embeddings: {report.embedding_model} "
            f"({report.newly_embedded} requested, the rest ({cached}) from the cache)"
        )
    return 0


def find_passages(
    settings: Settings, question: str, mode: Mode | None, top_k: int
) -> tuple[list[SearchResult], Mode]:
    """Search the index. Without a mode, use hybrid with a key and keyword without one."""
    if not settings.db_path.exists():
        raise StoreError("No index found. Run `docproof index <folder>` first.")
    if mode is None:
        mode = "hybrid" if settings.has_api_key else "keyword"
    with Store(settings.db_path) as store:
        index = store.load_index()
        query_vector = None
        if mode != "keyword":
            if not settings.has_api_key:
                raise SearchError(f"{mode} search needs GEMINI_API_KEY. Use --mode keyword.")
            check_vectors_usable(index, settings.embedding_model)
            with GeminiClient(settings) as client:
                vectors, _ = embed_with_cache(
                    store, client, settings.embedding_model, [question], batch_size=1
                )
            query_vector = vectors[0]
    return search(index, question, mode, top_k, query_vector), mode


def cmd_search(question: str, mode: Mode | None, top_k: int) -> int:
    settings = load_settings()
    if mode is None and not settings.has_api_key:
        print("No GEMINI_API_KEY: using keyword search only.", file=sys.stderr)
    results, used_mode = find_passages(settings, question, mode, top_k)
    print(f"Search mode: {used_mode}. No AI answer, only matching passages.\n")
    print_passages(results)
    return 0


def print_passages(results: list[SearchResult]) -> None:
    if not results:
        print("No matching passages.")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. [{result.chunk.location()}] score {result.score:.4f}")
        print(f"   {result.chunk.text}\n")


def cmd_ask(question: str, prompt_version: str, mode: Mode | None, top_k: int) -> int:
    settings = load_settings()
    if len(question) > MAX_QUESTION_CHARS:
        raise SettingsError(f"The question is too long (at most {MAX_QUESTION_CHARS} characters).")
    if not settings.has_api_key:
        print("No GEMINI_API_KEY: showing matching passages only, no AI answer.\n")
        results, _ = find_passages(settings, question, "keyword", top_k)
        print_passages(results)
        return 0

    results, used_mode = find_passages(settings, question, mode, top_k)
    passages = [r.chunk for r in results]
    with GeminiClient(settings) as client:
        result = answer_question(question, passages, client.chat, prompt_version)

    print(f"Status: {result.status.upper()}")
    print(
        f"Answer: {result.answer if result.answer is not None else '(not found in the passages)'}"
    )
    if result.problem:
        print(f"Why: {result.problem}")
    if result.citations:
        print("Citations:")
        for c in result.citations:
            mark = "OK  " if c.ok else "FAIL"
            print(f'  {mark} [{c.id}] {c.source or "?"}: "{c.quote}" ({c.reason})')
    print(
        f"\n({len(passages)} passages, {used_mode} search, prompt {prompt_version}, "
        f"{settings.chat_model}). 'verified' means the quotes are real, "
        "not that the answer is correct."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docproof", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    chunks = commands.add_parser("chunks", help="print the chunks of a folder of documents")
    chunks.add_argument("folder", type=Path)

    index = commands.add_parser("index", help="index a folder (replaces the old index)")
    index.add_argument("folder", type=Path)

    search_cmd = commands.add_parser("search", help="show matching passages, no AI answer")
    search_cmd.add_argument("question")
    search_cmd.add_argument("--mode", choices=MODES, default=None)
    search_cmd.add_argument("--top-k", type=int, default=4)

    ask = commands.add_parser("ask", help="answer a question and check its quotes")
    ask.add_argument("question")
    ask.add_argument("--prompt", choices=PROMPT_VERSIONS, default="v2")
    ask.add_argument("--mode", choices=MODES, default=None)
    ask.add_argument("--top-k", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "chunks":
            return cmd_chunks(args.folder)
        if args.command == "index":
            return cmd_index(args.folder)
        if args.command == "search":
            return cmd_search(args.question, args.mode, args.top_k)
        if args.command == "ask":
            return cmd_ask(args.question, args.prompt, args.mode, args.top_k)
    except (DocumentError, SettingsError, StoreError, SearchError, LLMError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 2  # argparse already rejects unknown commands; this is only a fallback


if __name__ == "__main__":
    sys.exit(main())
