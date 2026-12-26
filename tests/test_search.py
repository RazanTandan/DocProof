import math
from pathlib import Path

import numpy as np
import pytest

from docproof.cli import main
from docproof.documents import Chunk
from docproof.search import (
    SearchError,
    check_vectors_usable,
    keyword_ranking,
    reciprocal_rank_fusion,
    search,
    tokenize,
    vector_ranking,
)
from docproof.store import Index
from tests.fakes import fake_vector

SAMPLE_DOCS = Path(__file__).resolve().parent.parent / "sample_docs"

TEXTS = [
    "The hotel limit is 150 euros per night.",
    "Mileage is reimbursed at 0.30 euros per kilometre.",
    "Passwords must be at least 14 characters long.",
    "The office is open on working days.",
]


def make_chunks(texts: list[str]) -> list[Chunk]:
    return [Chunk(source=f"doc{i}.txt", page=None, index=0, text=t) for i, t in enumerate(texts)]


def make_index(texts: list[str], with_vectors: bool = True) -> Index:
    embeddings = np.stack([fake_vector(t) for t in texts]) if with_vectors else None
    model = "fake-model" if with_vectors else None
    return Index(chunks=make_chunks(texts), embeddings=embeddings, embedding_model=model)


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Hotel LIMIT: 150 euros!") == ["hotel", "limit", "150", "euros"]


def test_keyword_ranking_puts_the_matching_chunk_first_and_drops_non_matches() -> None:
    ranking = keyword_ranking(make_chunks(TEXTS), "What is the mileage rate per kilometre?")
    assert ranking[0][0] == 1
    assert 2 not in [position for position, _ in ranking]  # shares no word with the query


def test_keyword_ranking_values_rare_words_over_common_ones() -> None:
    chunks = make_chunks(["euros euros euros", "hotel", "euros", "euros"])
    ranking = keyword_ranking(chunks, "hotel euros")
    assert ranking[0][0] == 1  # "hotel" appears in one chunk, "euros" in three


def test_vector_ranking_orders_by_cosine_similarity() -> None:
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    ranking = vector_ranking(embeddings, np.array([1.0, 0.1], dtype=np.float32))
    assert [position for position, _ in ranking] == [0, 2, 1, 3]
    assert ranking[0][1] == pytest.approx(1 / math.sqrt(1.01))
    assert ranking[-1][1] == 0.0  # the all-zero vector does not crash


def test_vector_ranking_ignores_vector_length() -> None:
    embeddings = np.array([[10.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    ranking = vector_ranking(embeddings, np.array([1.0, 0.0], dtype=np.float32))
    assert ranking[0][0] == 0
    assert ranking[0][1] == pytest.approx(1.0)


def test_reciprocal_rank_fusion_uses_positions_not_raw_scores() -> None:
    by_vector = [(0, 0.99), (1, 0.98), (2, 0.10)]
    by_keyword = [(1, 25.0), (2, 3.0)]
    fused = reciprocal_rank_fusion([by_vector, by_keyword])
    assert [position for position, _ in fused] == [1, 2, 0]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_search_returns_top_k_chunks() -> None:
    index = make_index(TEXTS)
    query = "How long must passwords be?"
    results = search(index, query, "hybrid", top_k=2, query_vector=fake_vector(query))
    assert len(results) == 2
    assert results[0].chunk.text == TEXTS[2]


def test_vector_search_finds_the_matching_chunk() -> None:
    index = make_index(TEXTS)
    query = "hotel limit per night"
    results = search(index, query, "vector", top_k=1, query_vector=fake_vector(query))
    assert results[0].chunk.text == TEXTS[0]


def test_keyword_search_works_on_an_index_without_embeddings() -> None:
    results = search(make_index(TEXTS, with_vectors=False), "hotel night", "keyword", top_k=4)
    assert results[0].chunk.text == TEXTS[0]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_vector_modes_refuse_without_a_query_vector(mode: str) -> None:
    with pytest.raises(SearchError):
        search(make_index(TEXTS), "hotel", mode, top_k=4)  # type: ignore[arg-type]


def test_refuses_an_index_without_embeddings() -> None:
    with pytest.raises(SearchError, match="no embeddings"):
        check_vectors_usable(make_index(TEXTS, with_vectors=False), "fake-model")


def test_refuses_an_index_built_with_another_model() -> None:
    with pytest.raises(SearchError, match="index` again"):
        check_vectors_usable(make_index(TEXTS), "another-model")


def test_accepts_an_index_built_with_the_same_model() -> None:
    check_vectors_usable(make_index(TEXTS), "fake-model")


# --- command line, with no API key (the autouse fixture removes it) ---------------


def test_search_only_mode_works_without_a_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["index", str(SAMPLE_DOCS)]) == 0
    assert "No GEMINI_API_KEY" in capsys.readouterr().err

    assert main(["search", "How much is mileage per kilometre?"]) == 0
    captured = capsys.readouterr()
    assert "Search mode: keyword" in captured.out
    first_result = captured.out.split("\n1. ")[1]
    assert first_result.startswith("[expense_policy.md]")


def test_vector_search_without_a_key_explains_what_to_do(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["index", str(SAMPLE_DOCS)]) == 0
    assert main(["search", "mileage", "--mode", "vector"]) == 1
    assert "needs GEMINI_API_KEY" in capsys.readouterr().err


def test_search_before_indexing_gives_a_clear_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "mileage"]) == 1
    assert "No index found" in capsys.readouterr().err
