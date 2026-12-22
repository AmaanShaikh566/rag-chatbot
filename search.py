"""Find the chunks that best match a question.

Usage: uv run search.py "How many days of leave do I get?"
"""

import sys

from embedder import embed_query
from vector_store import SearchResult, load_index, search_index


def search(question: str, top_k: int = 3) -> list[SearchResult]:
    chunks, embeddings = load_index()
    return search_index(embed_query(question), chunks, embeddings, top_k)


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit('Usage: uv run search.py "your question"')

    try:
        results = search(question)
    except (ConnectionError, FileNotFoundError) as error:
        sys.exit(str(error))  # Ollama isn't running, or there is no index yet

    for result in results:
        print(f"--- score {result.score:.3f} | {result.chunk.source} #{result.chunk.index} ---")
        print(result.chunk.text)
        print()


if __name__ == "__main__":
    main()
