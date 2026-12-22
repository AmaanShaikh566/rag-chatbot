"""Read every document in data/, chunk it, embed it and save the index."""

import sys

from embedder import embed_documents
from loader import load_documents, split_into_chunks
from vector_store import save_index

DATA_DIR = "data"


def build_index() -> None:
    documents = load_documents(DATA_DIR)
    if not documents:
        print(f"No usable .md, .txt or .pdf files found in {DATA_DIR}/")
        return

    chunks = []
    for document in documents:
        document_chunks = split_into_chunks(document)
        print(f"{document.source}: {len(document_chunks)} chunks")
        chunks.extend(document_chunks)

    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embed_documents([chunk.text for chunk in chunks])

    save_index(chunks, embeddings)
    print(f"Saved index: {embeddings.shape[0]} vectors of {embeddings.shape[1]} numbers")


if __name__ == "__main__":
    try:
        build_index()
    except ConnectionError as error:
        sys.exit(str(error))  # Ollama isn't running
