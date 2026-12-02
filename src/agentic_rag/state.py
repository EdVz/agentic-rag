"""State shared by the LangGraph nodes."""

from __future__ import annotations

from typing import NotRequired, Required, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict):
    """Minimal, explicit state passed between workflow nodes."""

    question: Required[str]
    documents: NotRequired[list[Document]]
    generation: NotRequired[str]
    should_web_search: NotRequired[bool]
    web_search_attempts: NotRequired[int]
