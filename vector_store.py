"""Save, load and search the index: chunk vectors plus their chunks.

All storage lives in this file, so it can be swapped for a vector
database (for example Pinecone) later without touching the rest.

index/
├── embeddings.npy   matrix with one row per chunk
└── chunks.json      the chunks, in the same order as the rows
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from loader import Chunk

INDEX_DIR = Path("index")
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.json"


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: higher means closer in meaning


def save_index(chunks: list[Chunk], embeddings: np.ndarray) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Got {len(chunks)} chunks but {len(embeddings)} embeddings"
        )
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(EMBEDDINGS_FILE, embeddings)
    CHUNKS_FILE.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_index() -> tuple[list[Chunk], np.ndarray]:
    if not EMBEDDINGS_FILE.exists() or not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            "No index found. Build it first with: uv run build_index.py"
        )
    embeddings = np.load(EMBEDDINGS_FILE)
    chunks = [
        Chunk(**item) for item in json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    ]
    return chunks, embeddings


def search_index(
    query_vector: np.ndarray,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    top_k: int = 3,
) -> list[SearchResult]:
    """Return the `top_k` chunks closest to the query, best match first."""
    # Cosine similarity: dot product divided by the lengths of both vectors.
    lengths = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vector)
    scores = embeddings @ query_vector / lengths

    best_rows = np.argsort(scores)[::-1][:top_k]
    return [SearchResult(chunks[row], float(scores[row])) for row in best_rows]
