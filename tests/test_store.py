from pathlib import Path

import pytest

from docproof.llm import LLMError
from docproof.store import Store, StoreError, embed_with_cache, index_folder
from tests.fakes import FailingEmbedder, FakeEmbedder

MODEL = "fake-embedding-model"


def write(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")
    return folder


def build(store: Store, folder: Path, embedder: FakeEmbedder | FailingEmbedder | None) -> None:
    index_folder(store, folder, 120, 30, embedder, MODEL, batch_size=2)


def test_index_stores_chunks_embeddings_and_model(tmp_path: Path) -> None:
    folder = write(tmp_path / "docs", "a.txt", "alpha text")
    write(folder, "b.txt", "beta text")
    with Store(tmp_path / "index.db") as store:
        build(store, folder, FakeEmbedder())
        index = store.load_index()
    assert [c.source for c in index.chunks] == ["a.txt", "b.txt"]
    assert index.embedding_model == MODEL
    assert index.embeddings is not None
    assert index.embeddings.shape == (2, 64)


def test_index_without_an_embedder_is_text_only(tmp_path: Path) -> None:
    folder = write(tmp_path / "docs", "a.txt", "alpha text")
    with Store(tmp_path / "index.db") as store:
        build(store, folder, None)
        index = store.load_index()
    assert index.embeddings is None
    assert index.embedding_model is None
    assert len(index.chunks) == 1


def test_indexing_again_replaces_the_old_index(tmp_path: Path) -> None:
    old = write(tmp_path / "old", "old.txt", "old text")
    new = write(tmp_path / "new", "new.txt", "new text")
    with Store(tmp_path / "index.db") as store:
        build(store, old, FakeEmbedder())
        build(store, new, FakeEmbedder())
        assert [c.source for c in store.load_index().chunks] == ["new.txt"]


def test_old_index_survives_when_the_api_fails(tmp_path: Path) -> None:
    old = write(tmp_path / "old", "old.txt", "old text")
    new = write(tmp_path / "new", "new.txt", "new text")
    with Store(tmp_path / "index.db") as store:
        build(store, old, FakeEmbedder())
        with pytest.raises(LLMError):
            build(store, new, FailingEmbedder())
        index = store.load_index()
    assert [c.source for c in index.chunks] == ["old.txt"]
    assert index.embedding_model == MODEL


def test_old_index_survives_a_folder_with_no_readable_text(tmp_path: Path) -> None:
    old = write(tmp_path / "old", "old.txt", "old text")
    empty = write(tmp_path / "empty", "blank.txt", "   ")
    with Store(tmp_path / "index.db") as store:
        build(store, old, FakeEmbedder())
        with pytest.raises(StoreError, match="old index was kept"):
            build(store, empty, FakeEmbedder())
        assert [c.source for c in store.load_index().chunks] == ["old.txt"]


def test_old_index_survives_a_failure_while_writing(tmp_path: Path) -> None:
    old = write(tmp_path / "old", "old.txt", "old text")
    with Store(tmp_path / "index.db") as store:
        build(store, old, FakeEmbedder())
        index = store.load_index()
        with pytest.raises(ValueError):
            # One embedding for two chunks: replace_index must refuse and change nothing.
            store.replace_index(index.chunks * 2, index.embeddings, MODEL)
        assert len(store.load_index().chunks) == 1


def test_embeddings_are_never_requested_twice(tmp_path: Path) -> None:
    folder = write(tmp_path / "docs", "a.txt", "alpha text")
    write(folder, "b.txt", "beta text")
    embedder = FakeEmbedder()
    with Store(tmp_path / "index.db") as store:
        build(store, folder, embedder)
        assert embedder.texts_embedded == 2
        build(store, folder, embedder)  # same texts: all from the cache
        assert embedder.texts_embedded == 2
        write(folder, "c.txt", "gamma text")
        build(store, folder, embedder)  # only the new text is requested
        assert embedder.texts_embedded == 3


def test_embed_with_cache_batches_and_deduplicates(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    with Store(tmp_path / "index.db") as store:
        vectors, requested = embed_with_cache(
            store, embedder, MODEL, ["a", "b", "a", "c", "d"], batch_size=2
        )
    assert vectors.shape == (5, 64)
    assert requested == 4
    assert embedder.calls == [["a", "b"], ["c", "d"]]
    assert (vectors[0] == vectors[2]).all()


def test_cache_is_kept_per_model(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    with Store(tmp_path / "index.db") as store:
        embed_with_cache(store, embedder, "model-a", ["same text"], batch_size=10)
        embed_with_cache(store, embedder, "model-b", ["same text"], batch_size=10)
    assert embedder.texts_embedded == 2


def test_loading_an_empty_index_gives_a_clear_error(tmp_path: Path) -> None:
    with Store(tmp_path / "index.db") as store, pytest.raises(StoreError, match="index"):
        store.load_index()
