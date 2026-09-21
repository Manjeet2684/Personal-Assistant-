"""Deterministic providers for tests and offline verification.

The fake embedding model is a hashed bag-of-words projection: it is not good at
semantics, but it is stable, fast and needs no network, which is exactly what
the test suite and scripts/verify.py require.
"""

import hashlib
import re

import numpy as np

from app.models import LLMResult
from app.providers.base import ProviderError

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


class FakeEmbeddingProvider:
    model_name = "fake-embedding-256"
    dim = 256
    # Calibrated the same way as the real model: measured against
    # eval/dataset.json so unrelated questions fall below the floor.
    suggested_cosine_min = 0.45

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN.findall(text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            vector[0] = 1.0
            norm = 1.0
        return vector / norm

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class FakeLLMProvider:
    """Echoes back grounded content so tests can assert on prompt structure."""

    name = "fake"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, str]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    async def complete(self, *, system: str, user: str) -> LLMResult:
        self.calls.append({"system": system, "user": user})
        if self.fail:
            raise ProviderError("fake provider failure")

        ids = re.findall(r'<source id="([^"]+)"', user)
        if not ids:
            return LLMResult(text="No sources were provided.", model="fake")
        citation = " ".join(f"[{i}]" for i in ids[:2])
        return LLMResult(
            text=f"Grounded answer based on the provided sources. {citation}",
            model="fake",
            input_tokens=len(user) // 4,
            output_tokens=12,
        )
