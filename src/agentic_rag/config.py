"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration for the RAG application."""

    chroma_directory: Path
    collection_name: str
    embedding_model: str
    chat_model: str
    ollama_timeout_seconds: float
    request_timeout_seconds: float
    retriever_k: int
    max_web_searches: int

    @classmethod
    def from_environment(cls) -> "Settings":
        """Load settings once, using project-relative paths for stable execution."""
        load_dotenv(PROJECT_ROOT / ".env")
        chroma_directory = Path(os.getenv("CHROMA_DIRECTORY", ".chroma"))
        if not chroma_directory.is_absolute():
            chroma_directory = PROJECT_ROOT / chroma_directory

        return cls(
            chroma_directory=chroma_directory,
            collection_name=os.getenv("CHROMA_COLLECTION", "rag-chroma"),
            embedding_model=os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma"),
            chat_model=os.getenv("OLLAMA_CHAT_MODEL", "gemma4:e4b-it-qat"),
            ollama_timeout_seconds=float(
                os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
            ),
            request_timeout_seconds=float(
                os.getenv("REQUEST_TIMEOUT_SECONDS", "30")
            ),
            retriever_k=int(os.getenv("RETRIEVER_K", "4")),
            max_web_searches=int(os.getenv("MAX_WEB_SEARCHES", "1")),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide immutable settings instance."""
    return Settings.from_environment()
