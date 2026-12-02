"""The corrective RAG workflow and its routing decisions."""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from agentic_rag.chains import (
    create_answer_grader,
    create_generation_chain,
    create_grounding_grader,
    create_retrieval_grader,
)
from agentic_rag.clients import (
    create_chat_model,
    create_retriever,
    create_web_search,
)
from agentic_rag.config import Settings
from agentic_rag.documents import format_documents
from agentic_rag.state import RAGState


logger = logging.getLogger(__name__)

RETRIEVE = "retrieve"
GRADE_DOCUMENTS = "grade_documents"
WEB_SEARCH = "web_search"
GENERATE = "generate"


def build_graph(settings: Settings):
    """Build a graph with explicit dependencies and no import-time network calls."""
    retriever = create_retriever(settings)
    llm = create_chat_model(settings)
    retrieval_grader = create_retrieval_grader(llm)
    generation_chain = create_generation_chain(llm)
    grounding_grader = create_grounding_grader(llm)
    answer_grader = create_answer_grader(llm)
    search_tool = None

    def retrieve(state: RAGState) -> dict[str, list[Document]]:
        logger.info("Retrieving local context")
        return {"documents": retriever.invoke(state["question"])}

    def grade_documents(state: RAGState) -> dict[str, object]:
        logger.info("Grading %d retrieved documents", len(state["documents"]))
        relevant_documents = [
            document
            for document in state["documents"]
            if retrieval_grader.invoke(
                {"question": state["question"], "document": document.page_content}
            ).is_yes
        ]
        # Only spend a web-search request when local retrieval found no useful context.
        return {
            "documents": relevant_documents,
            "should_web_search": not relevant_documents,
        }

    def web_search(state: RAGState) -> dict[str, object]:
        nonlocal search_tool
        logger.info("Searching the web for fallback context")
        if search_tool is None:
            search_tool = create_web_search(settings)
        response = search_tool.invoke({"query": state["question"]})
        search_documents = [
            Document(
                page_content=result["content"],
                metadata={
                    "source": result.get("url", "unknown source"),
                    "title": result.get("title", "Untitled result"),
                },
            )
            for result in response.get("results", [])
            if result.get("content")
        ]
        return {
            "documents": [*state.get("documents", []), *search_documents],
            "web_search_attempts": state.get("web_search_attempts", 0) + 1,
        }

    def generate(state: RAGState) -> dict[str, str]:
        logger.info("Generating an answer")
        generation = generation_chain.invoke(
            {
                "question": state["question"],
                "context": format_documents(state.get("documents", [])),
            }
        )
        return {"generation": generation}

    def route_after_document_grading(
        state: RAGState,
    ) -> Literal["web_search", "generate"]:
        return WEB_SEARCH if state["should_web_search"] else GENERATE

    def route_after_generation(
        state: RAGState,
    ) -> Literal["web_search", "__end__"]:
        context = format_documents(state.get("documents", []))
        is_grounded = grounding_grader.invoke(
            {"context": context, "generation": state["generation"]}
        ).is_yes
        is_useful = is_grounded and answer_grader.invoke(
            {"question": state["question"], "generation": state["generation"]}
        ).is_yes

        if is_useful:
            logger.info("Answer passed grounding and usefulness checks")
            return END
        if state.get("web_search_attempts", 0) < settings.max_web_searches:
            logger.info("Answer did not pass validation; retrying with web context")
            return WEB_SEARCH
        logger.warning("Answer did not pass validation; retry limit reached")
        return END

    workflow = StateGraph(RAGState)
    workflow.add_node(RETRIEVE, retrieve)
    workflow.add_node(GRADE_DOCUMENTS, grade_documents)
    workflow.add_node(WEB_SEARCH, web_search)
    workflow.add_node(GENERATE, generate)
    workflow.add_edge(START, RETRIEVE)
    workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
    workflow.add_conditional_edges(
        GRADE_DOCUMENTS,
        route_after_document_grading,
        {WEB_SEARCH: WEB_SEARCH, GENERATE: GENERATE},
    )
    workflow.add_edge(WEB_SEARCH, GENERATE)
    workflow.add_conditional_edges(
        GENERATE,
        route_after_generation,
        {WEB_SEARCH: WEB_SEARCH, END: END},
    )
    return workflow.compile()
