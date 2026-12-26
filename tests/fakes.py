"""Test doubles that stand in for the real API."""

import zlib

import numpy as np

from docproof.llm import LLMError, Vectors
from docproof.search import tokenize

DIMENSIONS = 64


def fake_vector(text: str) -> np.ndarray:
    """A bag-of-words vector: texts that share words get similar vectors."""
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    for word in tokenize(text):
        vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
    return vector


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> Vectors:
        self.calls.append(list(texts))
        return np.stack([fake_vector(t) for t in texts])

    @property
    def texts_embedded(self) -> int:
        return sum(len(call) for call in self.calls)


class FailingEmbedder:
    def embed(self, texts: list[str]) -> Vectors:
        raise LLMError("HTTP 503: the service is unavailable")
