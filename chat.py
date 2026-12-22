"""Chat with your documents in the terminal.

Usage: uv run chat.py
"""

import sys

import ollama

from embedder import embed_query
from generator import generate_answer
from vector_store import load_index, search_index

TOP_K = 3
MAX_HISTORY_MESSAGES = 6  # the last 3 questions and their answers


def main() -> None:
    try:
        chunks, embeddings = load_index()
    except FileNotFoundError as error:
        sys.exit(str(error))

    print("Ask a question about your documents. Type 'exit' to quit.\n")
    history: list[dict[str, str]] = []
    previous_question = ""

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D or Ctrl+C
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        try:
            # A follow-up like "and for part-time staff?" means little on its
            # own, so we search with the previous question in front of it.
            search_text = f"{previous_question} {question}".strip()
            results = search_index(embed_query(search_text), chunks, embeddings, TOP_K)

            print("Bot: ", end="", flush=True)
            answer = ""
            for piece in generate_answer(question, results, history):
                print(piece, end="", flush=True)
                answer += piece
            print("\n")
        except (ConnectionError, ollama.ResponseError) as error:
            sys.exit(str(error))  # Ollama isn't running, or a model is missing

        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        history = history[-MAX_HISTORY_MESSAGES:]
        previous_question = question


if __name__ == "__main__":
    main()
