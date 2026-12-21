"""Load documents from a folder and split them into chunks."""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt"}


@dataclass
class Document:
    source: str  # file name the text came from
    text: str


@dataclass
class Chunk:
    source: str  # file name the chunk came from
    index: int  # position of the chunk inside that file (0, 1, 2, ...)
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Read every supported text file in `folder` (and its subfolders)."""
    folder = Path(folder)
    documents = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            text = path.read_text(encoding="utf-8")
            documents.append(Document(source=path.name, text=text))
    return documents


def split_into_chunks(document: Document, max_chars: int = 400) -> list[Chunk]:
    """Split a document into chunks of at most `max_chars` characters.

    We split on blank lines first, so each paragraph (or markdown section)
    stays together. Small neighbouring paragraphs are packed into the same
    chunk until it would get too long.
    """
    paragraphs = [p.strip() for p in document.text.split("\n\n") if p.strip()]

    pieces = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long_text(paragraph, max_chars))

    chunk_texts = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > max_chars:
            chunk_texts.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunk_texts.append(current)

    return [
        Chunk(source=document.source, index=i, text=text)
        for i, text in enumerate(chunk_texts)
    ]


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Split one long paragraph into pieces by whole words."""
    pieces = []
    current = ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces
