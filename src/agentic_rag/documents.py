"""Utilities for converting retrieved documents into model-ready context."""

from __future__ import annotations

from langchain_core.documents import Document


def format_documents(documents: list[Document]) -> str:
    """Preserve source attribution while building a compact LLM context string."""
    if not documents:
        return "No supporting documents were found."

    sections = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown source")
        sections.append(f"[Source {index}: {source}]\n{document.page_content}")
    return "\n\n".join(sections)
