from typing import Protocol, runtime_checkable

import numpy as np

from app.models import LLMResult


class ProviderError(Exception):
    """Raised when an upstream provider fails. Surfaced to the API as 502."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    async def complete(self, *, system: str, user: str) -> LLMResult: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_name: str
    dim: int
    # Similarity below which this model's scores stop meaning "related".
    suggested_cosine_min: float

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...
