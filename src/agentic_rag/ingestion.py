"""Idempotent ingestion into the local Chroma collection."""

from __future__ import annotations

import hashlib
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.clients import create_embeddings
from agentic_rag.config import Settings


SOURCE_URLS = (
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
)


def load_web_page(url: str, *, timeout_seconds: float) -> Document:
    """Fetch a page with a timeout and reduce it to visible text."""
    request = Request(url, headers={"User-Agent": "agentic-rag-ingestion/1.0"})
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            html = response.read()
    except HTTPError as error:
        raise RuntimeError(f"Could not download {url}: HTTP {error.code}") from error
    except URLError as error:
        raise RuntimeError(f"Could not download {url}: {error.reason}") from error
    except TimeoutError as error:
        raise RuntimeError(f"Timed out downloading {url}.") from error

    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript"]):
        element.decompose()
    text = soup.get_text("\n", strip=True)
    if not text:
        raise RuntimeError(f"Downloaded {url}, but it contained no readable text.")
    return Document(page_content=text, metadata={"source": url})


def document_id(document: Document) -> str:
    """Create a stable ID, making repeated ingestion an upsert instead of a duplicate."""
    source = str(document.metadata.get("source", ""))
    content = document.page_content
    return hashlib.sha256(f"{source}\0{content}".encode()).hexdigest()


def ingest_documents(settings: Settings, *, reset: bool = False) -> int:
    """Fetch, split, and upsert source pages. Reset is explicit and opt-in."""
    documents = [
        load_web_page(url, timeout_seconds=settings.request_timeout_seconds)
        for url in SOURCE_URLS
    ]
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )
    chunks = splitter.split_documents(documents)
    vector_store = Chroma(
        collection_name=settings.collection_name,
        persist_directory=str(settings.chroma_directory),
        embedding_function=create_embeddings(settings),
    )
    if reset:
        vector_store.delete_collection()
        vector_store = Chroma(
            collection_name=settings.collection_name,
            persist_directory=str(settings.chroma_directory),
            embedding_function=create_embeddings(settings),
        )
    vector_store.add_documents(chunks, ids=[document_id(chunk) for chunk in chunks])
    return len(chunks)
