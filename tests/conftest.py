from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def no_real_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Every test runs without the real key and with its own database.

    An empty GEMINI_API_KEY in the environment also stops a real .env from being used,
    because load_dotenv never overrides a variable that is already set.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("DOCPROOF_DB_PATH", str(tmp_path / "test.db"))
    yield
