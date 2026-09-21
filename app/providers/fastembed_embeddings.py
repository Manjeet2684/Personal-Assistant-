"""Local ONNX embeddings.

The model runs in-process on CPU, so document text never leaves the machine at
index time. The first run downloads the model (~80-130 MB) into the fastembed
cache; after that it works offline.
"""

import logging
import threading

import numpy as np

from app.providers.base import ProviderError

logger = logging.getLogger(__name__)

_DIMS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}


class FastEmbedProvider:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.dim = _DIMS.get(model_name, 384)
        # bge scores unrelated text around 0.55-0.70, so a low floor would never
        # fire. MiniLM-style models sit much lower.
        self.suggested_cosine_min = 0.62 if model_name.startswith("BAAI/bge") else 0.35
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise ProviderError("fastembed is not installed.") from exc
            logger.info("loading embedding model %s", self.model_name)
            try:
                self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"failed to load embedding model: {exc}") from exc
            probe = np.array(list(self._model.embed(["dimension probe"]))[0], dtype=np.float32)
            self.dim = int(probe.shape[0])
            logger.info("embedding model ready (dim=%d)", self.dim)

    def _embed(self, texts: list[str]) -> np.ndarray:
        self.load()
        assert self._model is not None
        try:
            vectors = np.array(list(self._model.embed(texts)), dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"embedding failed: {exc}") from exc
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect an instruction prefix on the query side only.
        prefixed = (
            f"Represent this sentence for searching relevant passages: {text}"
            if self.model_name.startswith("BAAI/bge")
            else text
        )
        return self._embed([prefixed])[0]
