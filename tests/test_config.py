from pathlib import Path

import pytest

from docproof.config import DEFAULT_BASE_URL, SettingsError, load_settings


def test_defaults_when_nothing_is_set() -> None:
    settings = load_settings({})
    assert settings.api_key == ""
    assert not settings.has_api_key
    assert settings.base_url == DEFAULT_BASE_URL
    assert settings.chat_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "gemini-embedding-001"
    assert (settings.chunk_words, settings.chunk_overlap) == (120, 30)
    assert settings.db_path == Path("docproof.db")


def test_values_come_from_the_environment() -> None:
    settings = load_settings(
        {
            "GEMINI_API_KEY": "test-key",
            "DOCPROOF_CHAT_MODEL": "other-chat",
            "DOCPROOF_EMBEDDING_MODEL": "other-embed",
            "DOCPROOF_CHUNK_WORDS": "200",
            "DOCPROOF_CHUNK_OVERLAP": "50",
            "DOCPROOF_DB_PATH": "data/index.db",
        }
    )
    assert settings.has_api_key
    assert settings.chat_model == "other-chat"
    assert settings.embedding_model == "other-embed"
    assert (settings.chunk_words, settings.chunk_overlap) == (200, 50)
    assert settings.db_path == Path("data/index.db")


def test_api_key_never_appears_in_repr() -> None:
    settings = load_settings({"GEMINI_API_KEY": "secret-value-123"})
    assert "secret-value-123" not in repr(settings)
    assert "secret-value-123" not in str(settings)


def test_not_a_number_gives_a_clear_error() -> None:
    with pytest.raises(SettingsError, match="DOCPROOF_CHUNK_WORDS"):
        load_settings({"DOCPROOF_CHUNK_WORDS": "lots"})


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(SettingsError, match="OVERLAP"):
        load_settings({"DOCPROOF_CHUNK_WORDS": "50", "DOCPROOF_CHUNK_OVERLAP": "50"})
