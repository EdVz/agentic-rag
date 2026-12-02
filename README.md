# Agentic RAG

A compact corrective-RAG example built with LangGraph, Chroma, Ollama, and Tavily.
It retrieves local context first, grades relevance, uses web search only when local
context is insufficient, generates an answer, and validates that answer before
returning it.