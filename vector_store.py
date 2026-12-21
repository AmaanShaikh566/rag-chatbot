"""Save and load the index: chunk vectors plus the chunks they came from.

All storage lives in this file, so it can be swapped for a vector
database (for example Pinecone) later without touching the rest.

index/
├── embeddings.npy   matrix with one row per chunk
└── chunks.json      the chunks, in the same order as the rows
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from loader import Chunk

INDEX_DIR = Path("index")
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
CHUNKS_FILE = INDEX_DIR / "chunks.json"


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
