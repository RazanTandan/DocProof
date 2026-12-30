"""SQLite storage for chunks, their embeddings and an embedding cache."""

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from docproof.config import Settings
from docproof.documents import Chunk, load_folder
from docproof.llm import GeminiClient, Vectors

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    source    TEXT    NOT NULL,
    page      INTEGER,
    idx       INTEGER NOT NULL,
    text      TEXT    NOT NULL,
    embedding BLOB
);
-- Facts about the current index, such as which embedding model built it.
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- Every embedding ever received, so the same text is never requested twice.
-- It is kept when the index is rebuilt.
CREATE TABLE IF NOT EXISTS embedding_cache (
    model     TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    embedding BLOB NOT NULL,
    PRIMARY KEY (model, text_hash)
);
"""


class StoreError(Exception):
    """The index is missing or cannot be used."""


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> Vectors: ...


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: Vectors | None  # one row per chunk, or None if built without an API key
    embedding_model: str | None


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class Store:
    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(path)
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # --- embedding cache ------------------------------------------------------

    def cached_embeddings(self, model: str, texts: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for text in set(texts):
            row = self.conn.execute(
                "SELECT embedding FROM embedding_cache WHERE model = ? AND text_hash = ?",
                (model, _text_hash(text)),
            ).fetchone()
            if row is not None:
                found[text] = _from_blob(row[0])
        return found

    def save_embeddings(self, model: str, texts: Sequence[str], vectors: Vectors) -> None:
        with self.conn:  # commits now, so an interrupted run keeps what it already paid for
            self.conn.executemany(
                "INSERT OR REPLACE INTO embedding_cache (model, text_hash, embedding) "
                "VALUES (?, ?, ?)",
                [(model, _text_hash(t), _to_blob(v)) for t, v in zip(texts, vectors, strict=True)],
            )

    # --- the index ------------------------------------------------------------

    def replace_index(
        self, chunks: list[Chunk], embeddings: Vectors | None, embedding_model: str | None
    ) -> None:
        """Swap the whole index in one transaction: all of it changes, or none of it."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("need exactly one embedding per chunk")
        rows = [
            (
                c.source,
                c.page,
                c.index,
                c.text,
                None if embeddings is None else _to_blob(embeddings[i]),
            )
            for i, c in enumerate(chunks)
        ]
        with self.conn:  # rolls back automatically if anything below fails
            self.conn.execute("DELETE FROM chunks")
            self.conn.execute("DELETE FROM meta")
            self.conn.executemany(
                "INSERT INTO chunks (source, page, idx, text, embedding) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            self.conn.execute(
                "INSERT INTO meta (key, value) VALUES ('embedding_model', ?)",
                (embedding_model or "",),
            )

    def load_index(self) -> Index:
        rows = self.conn.execute(
            "SELECT source, page, idx, text, embedding FROM chunks ORDER BY id"
        ).fetchall()
        if not rows:
            raise StoreError("The index is empty. Run `docproof index <folder>` first.")
        chunks = [Chunk(source=r[0], page=r[1], index=r[2], text=r[3]) for r in rows]
        meta = self.conn.execute("SELECT value FROM meta WHERE key = 'embedding_model'").fetchone()
        model = meta[0] if meta and meta[0] else None
        embeddings = None
        if model is not None:
            embeddings = np.stack([_from_blob(r[4]) for r in rows])
        return Index(chunks=chunks, embeddings=embeddings, embedding_model=model)

    def sources(self) -> list[tuple[str, int]]:
        """Each file in the index with its number of chunks, in indexing order."""
        rows = self.conn.execute(
            "SELECT source, COUNT(*) FROM chunks GROUP BY source ORDER BY MIN(id)"
        ).fetchall()
        return [(row[0], row[1]) for row in rows]


def embed_with_cache(
    store: Store, embedder: Embedder, model: str, texts: list[str], batch_size: int
) -> tuple[Vectors, int]:
    """Embed texts, asking the API only for texts not already in the cache.

    Returns the embeddings (one row per text) and how many texts were sent to the API.
    """
    known = store.cached_embeddings(model, texts)
    missing = [t for t in dict.fromkeys(texts) if t not in known]  # unique, in order
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        vectors = embedder.embed(batch)
        store.save_embeddings(model, batch, vectors)
        known.update(zip(batch, vectors, strict=True))
    return np.stack([known[t] for t in texts]).astype(np.float32), len(missing)


@dataclass
class IndexReport:
    chunks: int
    files: int
    warnings: list[str]
    embedding_model: str | None
    newly_embedded: int


def index_folder(
    store: Store,
    folder: Path,
    chunk_words: int,
    chunk_overlap: int,
    embedder: Embedder | None,
    embedding_model: str,
    batch_size: int,
) -> IndexReport:
    """Read a folder and replace the index with it. Without an embedder, text only.

    Embeddings are fetched before the index is touched, so if the API fails the old
    index is still there.
    """
    loaded = load_folder(folder, chunk_words, chunk_overlap)
    if not loaded.chunks:
        raise StoreError(f"No readable documents in {folder}. The old index was kept.")

    embeddings: Vectors | None = None
    newly_embedded = 0
    model: str | None = None
    if embedder is not None:
        texts = [c.text for c in loaded.chunks]
        embeddings, newly_embedded = embed_with_cache(
            store, embedder, embedding_model, texts, batch_size
        )
        model = embedding_model

    store.replace_index(loaded.chunks, embeddings, model)
    return IndexReport(
        chunks=len(loaded.chunks),
        files=loaded.files_read,
        warnings=loaded.warnings,
        embedding_model=model,
        newly_embedded=newly_embedded,
    )


def build_index(settings: Settings, folder: Path) -> IndexReport:
    """Replace the index with a folder: with embeddings if there is a key, else text only."""
    with Store(settings.db_path) as store:
        if not settings.has_api_key:
            return index_folder(
                store,
                folder,
                settings.chunk_words,
                settings.chunk_overlap,
                None,
                settings.embedding_model,
                settings.embed_batch_size,
            )
        with GeminiClient(settings) as client:
            return index_folder(
                store,
                folder,
                settings.chunk_words,
                settings.chunk_overlap,
                client,
                settings.embedding_model,
                settings.embed_batch_size,
            )
