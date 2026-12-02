"""Factories for external integrations used by the workflow."""

from __future__ import annotations

import os

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_tavily import TavilySearch

from agentic_rag.config import Settings


def create_embeddings(settings: Settings) -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        client_kwargs={"timeout": settings.ollama_timeout_seconds},
    )


def create_chat_model(settings: Settings, *, temperature: float = 0) -> ChatOllama:
    return ChatOllama(
        model=settings.chat_model,
        temperature=temperature,
        client_kwargs={"timeout": settings.ollama_timeout_seconds},
    )


def create_retriever(settings: Settings):
    """Open the existing local vector collection without triggering ingestion."""
    vector_store = Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_directory),
        embedding_function=create_embeddings(settings),
    )
    return vector_store.as_retriever(search_kwargs={"k": settings.retriever_k})


def create_web_search(settings: Settings) -> TavilySearch:
    """Create Tavily lazily so local-only queries do not require a Tavily key."""
    if not os.getenv("TAVILY_API_KEY"):
        raise RuntimeError(
            "TAVILY_API_KEY is required when the workflow falls back to web search. "
            "Copy .env.example to .env and add the key."
        )
    return TavilySearch(max_results=3)
