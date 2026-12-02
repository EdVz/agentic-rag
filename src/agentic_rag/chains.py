"""Prompt and structured-output chain factories."""

from __future__ import annotations

from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


class BinaryGrade(BaseModel):
    """A constrained result returned by an evaluator model."""

    is_yes: bool = Field(description="Whether the evaluation criterion is satisfied.")


def create_generation_chain(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the user's question using only the supplied context. "
                "If the context is insufficient, say so. Be concise (at most three sentences).",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def create_retrieval_grader(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Decide whether the document contains information relevant to the "
                "user's question. Return true for relevant and false otherwise.",
            ),
            ("human", "Question: {question}\n\nDocument:\n{document}"),
        ]
    )
    return prompt | llm.with_structured_output(BinaryGrade)


def create_grounding_grader(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Decide whether the answer is supported by the supplied context. "
                "Return true only if it is grounded in that context.",
            ),
            ("human", "Context:\n{context}\n\nAnswer:\n{generation}"),
        ]
    )
    return prompt | llm.with_structured_output(BinaryGrade)


def create_answer_grader(llm: ChatOllama):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Decide whether the answer directly addresses the user's question. "
                "Return true when it does.",
            ),
            ("human", "Question: {question}\n\nAnswer:\n{generation}"),
        ]
    )
    return prompt | llm.with_structured_output(BinaryGrade)
