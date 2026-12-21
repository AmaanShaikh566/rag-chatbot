"""Turn text into embedding vectors with Ollama."""

import numpy as np
import ollama

EMBEDDING_MODEL = "nomic-embed-text"

# nomic-embed-text expects a prefix that says what the text is for.
# Documents and questions get different prefixes so they land in the
# right places relative to each other.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed_documents(texts: list[str]) -> np.ndarray:
    """Embed many document chunks. Returns a matrix: one row per text."""
    return _embed([DOCUMENT_PREFIX + text for text in texts])


def embed_query(question: str) -> np.ndarray:
    """Embed a single question. Returns one vector."""
    return _embed([QUERY_PREFIX + question])[0]


def _embed(texts: list[str]) -> np.ndarray:
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return np.array(response.embeddings, dtype=np.float32)
