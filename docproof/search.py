"""Three ways to find the chunks that match a question: vector, keyword (BM25) and hybrid."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np

from docproof.config import Settings
from docproof.documents import Chunk
from docproof.llm import GeminiClient
from docproof.store import Index, Store, StoreError, embed_with_cache

Mode = Literal["vector", "keyword", "hybrid"]
MODES: tuple[Mode, ...] = ("vector", "keyword", "hybrid")

BM25_K1 = 1.5  # how quickly repeating a word stops adding to the score
BM25_B = 0.75  # how much long chunks are penalised
RRF_K = 60  # reciprocal rank fusion constant; 60 is the value from the original paper


class SearchError(Exception):
    """The search cannot run, for example because the index has no embeddings."""


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


# A ranking is a list of (chunk position, score), best first.
Ranking = list[tuple[int, float]]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_ranking(chunks: list[Chunk], query: str) -> Ranking:
    """Rank chunks with BM25. Chunks that share no word with the query are left out."""
    docs = [tokenize(c.text) for c in chunks]
    terms = set(tokenize(query))
    count = len(docs)
    average_length = sum(len(d) for d in docs) / count
    # Document frequency: in how many chunks each word appears.
    df = Counter(word for doc in docs for word in set(doc))

    ranking: Ranking = []
    for position, doc in enumerate(docs):
        tf = Counter(doc)
        score = 0.0
        for term in terms:
            if term not in tf:
                continue
            # Rare words count for more than common ones.
            idf = math.log((count - df[term] + 0.5) / (df[term] + 0.5) + 1)
            f = tf[term]
            length_factor = 1 - BM25_B + BM25_B * len(doc) / average_length
            score += idf * f * (BM25_K1 + 1) / (f + BM25_K1 * length_factor)
        if score > 0:
            ranking.append((position, score))
    return sorted(ranking, key=lambda item: (-item[1], item[0]))


def vector_ranking(embeddings: np.ndarray, query_vector: np.ndarray) -> Ranking:
    """Rank every chunk by cosine similarity to the query."""
    norms = np.linalg.norm(embeddings, axis=1)
    norms[norms == 0] = 1.0  # avoid dividing by zero for an all-zero vector
    query_norm = float(np.linalg.norm(query_vector)) or 1.0
    similarities = (embeddings @ query_vector) / (norms * query_norm)
    ranking = [(i, float(s)) for i, s in enumerate(similarities)]
    return sorted(ranking, key=lambda item: (-item[1], item[0]))


def reciprocal_rank_fusion(rankings: list[Ranking], k: int = RRF_K) -> Ranking:
    """Combine rankings by position only: each list adds 1 / (k + rank) to a chunk.

    Raw BM25 scores and cosine similarities are on different scales, so they are
    not added together directly.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (position, _score) in enumerate(ranking, start=1):
            fused[position] = fused.get(position, 0.0) + 1 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def check_vectors_usable(index: Index, embedding_model: str) -> None:
    """Refuse vector search when the index has no embeddings or used another model."""
    if index.embeddings is None or index.embedding_model is None:
        raise SearchError(
            "This index has no embeddings (it was built without an API key). "
            "Set GEMINI_API_KEY and run `docproof index` again, or use --mode keyword."
        )
    if index.embedding_model != embedding_model:
        raise SearchError(
            f"The index was built with {index.embedding_model!r}, but the current embedding "
            f"model is {embedding_model!r}. Run `docproof index` again."
        )


def search(
    index: Index,
    query: str,
    mode: Mode,
    top_k: int,
    query_vector: np.ndarray | None = None,
) -> list[SearchResult]:
    """Return the top_k chunks for the query. Vector and hybrid modes need query_vector."""
    rankings: list[Ranking] = []
    if mode in ("vector", "hybrid"):
        if index.embeddings is None or query_vector is None:
            raise SearchError(f"{mode} search needs embeddings and an API key")
        rankings.append(vector_ranking(index.embeddings, query_vector))
    if mode in ("keyword", "hybrid"):
        rankings.append(keyword_ranking(index.chunks, query))

    ranking = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)
    return [SearchResult(chunk=index.chunks[i], score=s) for i, s in ranking[:top_k]]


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
                raise SearchError(f"{mode} search needs GEMINI_API_KEY. Use keyword mode.")
            check_vectors_usable(index, settings.embedding_model)
            with GeminiClient(settings) as client:
                vectors, _ = embed_with_cache(
                    store, client, settings.embedding_model, [question], batch_size=1
                )
            query_vector = vectors[0]
    return search(index, question, mode, top_k, query_vector), mode
