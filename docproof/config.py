"""Settings, read from environment variables (and a local .env file, if there is one)."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class SettingsError(ValueError):
    """A setting has a value that cannot be used."""


@dataclass(frozen=True)
class Settings:
    # repr=False keeps the key out of printed settings, logs and error messages.
    api_key: str = field(default="", repr=False)
    base_url: str = DEFAULT_BASE_URL
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    chunk_words: int = 120
    chunk_overlap: int = 30
    db_path: Path = Path("docproof.db")
    request_timeout: float = 30.0  # seconds to wait for one API reply
    max_retries: int = 4  # extra attempts after a 429, 5xx or connection error
    # Seconds between API requests, to stay under the free per-minute limit.
    min_request_interval: float = 4.0
    embed_batch_size: int = 50  # texts sent in one embeddings request

    @property
    def has_api_key(self) -> bool:
        return self.api_key != ""


def _read_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number, got {raw!r}") from None


def _read_float(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = environ.get(name, "").strip()
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a number, got {raw!r}") from None


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from the environment.

    With no argument, a local .env file is loaded first (it never overrides variables
    that are already set). Tests pass their own mapping instead, so they never touch
    the real environment or the real .env.
    """
    if environ is None:
        load_dotenv()
        environ = os.environ

    def text(name: str, default: str) -> str:
        return environ.get(name, "").strip() or default

    settings = Settings(
        api_key=environ.get("GEMINI_API_KEY", "").strip(),
        base_url=text("DOCPROOF_BASE_URL", DEFAULT_BASE_URL),
        chat_model=text("DOCPROOF_CHAT_MODEL", Settings.chat_model),
        embedding_model=text("DOCPROOF_EMBEDDING_MODEL", Settings.embedding_model),
        chunk_words=_read_int(environ, "DOCPROOF_CHUNK_WORDS", Settings.chunk_words),
        chunk_overlap=_read_int(environ, "DOCPROOF_CHUNK_OVERLAP", Settings.chunk_overlap),
        db_path=Path(text("DOCPROOF_DB_PATH", str(Settings.db_path))),
        request_timeout=_read_float(environ, "DOCPROOF_REQUEST_TIMEOUT", Settings.request_timeout),
        max_retries=_read_int(environ, "DOCPROOF_MAX_RETRIES", Settings.max_retries),
        min_request_interval=_read_float(
            environ, "DOCPROOF_MIN_REQUEST_INTERVAL", Settings.min_request_interval
        ),
        embed_batch_size=_read_int(environ, "DOCPROOF_EMBED_BATCH_SIZE", Settings.embed_batch_size),
    )
    if settings.request_timeout <= 0:
        raise SettingsError("DOCPROOF_REQUEST_TIMEOUT must be more than 0")
    if settings.max_retries < 0 or settings.min_request_interval < 0:
        raise SettingsError(
            "DOCPROOF_MAX_RETRIES and DOCPROOF_MIN_REQUEST_INTERVAL cannot be negative"
        )
    if settings.embed_batch_size < 1:
        raise SettingsError("DOCPROOF_EMBED_BATCH_SIZE must be at least 1")
    if settings.chunk_words < 1:
        raise SettingsError("DOCPROOF_CHUNK_WORDS must be at least 1")
    if not 0 <= settings.chunk_overlap < settings.chunk_words:
        raise SettingsError(
            "DOCPROOF_CHUNK_OVERLAP must be at least 0 and smaller than DOCPROOF_CHUNK_WORDS"
        )
    return settings
