"""Composition root.

Everything the request handlers need is built here once, so swapping a provider
is a change in this file rather than throughout the application.
"""

import logging

from app.config import Settings
from app.generate.chat import ChatService
from app.ingest.service import IngestService
from app.providers.base import EmbeddingProvider, LLMProvider
from app.retrieve.hybrid import HybridRetriever
from app.store import Store

logger = logging.getLogger(__name__)


def build_embedder(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_provider == "fake":
        from app.providers.fake import FakeEmbeddingProvider

        return FakeEmbeddingProvider()
    from app.providers.fastembed_embeddings import FastEmbedProvider

    return FastEmbedProvider(settings.embedding_model)


def build_llm(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "fake":
        from app.providers.fake import FakeLLMProvider

        return FakeLLMProvider()
    from app.providers.openai_llm import OpenAILLMProvider

    return OpenAILLMProvider(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
    )


class AppState:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.files_dir.mkdir(parents=True, exist_ok=True)

        self.store = Store(settings.db_path)
        self.embedder = embedder or build_embedder(settings)
        self.llm = llm or build_llm(settings)

        self.cosine_min = (
            settings.cosine_min
            if settings.cosine_min is not None
            else getattr(self.embedder, "suggested_cosine_min", 0.30)
        )

        self.ingest = IngestService(self.store, settings, self.embedder)
        self.retriever = HybridRetriever(self.store, self.embedder, self.cosine_min)
        self.chat = ChatService(self.store, self.retriever, self.llm, settings, self.cosine_min)

        self.default_space_id = self.store.ensure_default_space()
        interrupted = self.store.mark_interrupted()
        if interrupted:
            logger.warning("marked %d interrupted document(s) as failed", interrupted)
        self._warn_on_model_drift()

    def _warn_on_model_drift(self) -> None:
        indexed = [m for m in self.store.embedding_models() if m != self.embedder.model_name]
        if indexed:
            logger.warning(
                "index contains embeddings from %s but the active model is %s; "
                "those documents must be re-indexed to be searchable",
                ", ".join(indexed),
                self.embedder.model_name,
            )

    def embedder_ready(self) -> bool:
        return bool(getattr(self.embedder, "loaded", True))

    def warm_embedder(self) -> None:
        loader = getattr(self.embedder, "load", None)
        if callable(loader):
            loader()

    def close(self) -> None:
        self.store.close()
