"""Write an answer to a question from the retrieved chunks, using Ollama."""

from collections.abc import Iterator

import ollama

from vector_store import SearchResult

CHAT_MODEL = "qwen2:7b"

SYSTEM_PROMPT = """You answer questions using only the context in the user's message.

Rules:
- Use only facts stated in the context. Do not use outside knowledge and do not guess.
- Apply general rules in the context to the specific case asked about. For example, a rule about "staff" also covers a barista.
- If the context does not contain the answer, reply exactly: I don't know based on the documents.
- Some of the context may be unrelated to the question. Ignore those parts.
- Keep the answer short: one to three sentences."""


def generate_answer(
    question: str,
    results: list[SearchResult],
    history: list[dict[str, str]],
) -> Iterator[str]:
    """Yield the answer piece by piece as the model writes it.

    `history` holds the earlier messages of the conversation, oldest first.
    """
    context = "\n\n".join(
        f"[{result.chunk.source}]\n{result.chunk.text}" for result in results
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    # Temperature 0 makes the model pick the most likely words: factual, not creative.
    stream = ollama.chat(
        model=CHAT_MODEL, messages=messages, stream=True, options={"temperature": 0}
    )
    for part in stream:
        yield part.message.content
