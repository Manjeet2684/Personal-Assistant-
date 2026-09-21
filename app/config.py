from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".txt",
    ".md",
    ".markdown",
    ".docx",
    ".java",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".json",
    ".xml",
    ".yml",
    ".yaml",
    ".properties",
    ".sql",
    ".html",
    ".css",
}

CODE_EXTENSIONS: set[str] = {
    ".java",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".json",
    ".xml",
    ".yml",
    ".yaml",
    ".properties",
    ".sql",
    ".html",
    ".css",
}

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".java": "java",
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".json": "json",
    ".xml": "xml",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".properties": "properties",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    pa_host: str = "127.0.0.1"
    pa_port: int = 8000

    max_upload_mb: int = 25
    data_dir: Path = Path("./data")

    # Absolute similarity floor for the evidence gate. Leave unset to use the
    # floor calibrated for the active embedding model; cosine scales differ a
    # lot between models, so one hard-coded number does not fit all of them.
    cosine_min: float | None = None
    retrieval_k: int = 8
    max_chunks_per_document: int = 3

    enable_query_rewrite: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"


@lru_cache
def get_settings() -> Settings:
    return Settings()
