"""Load documents from a folder and split them into chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError

TEXT_EXTENSIONS = {".md", ".txt"}


@dataclass
class Document:
    source: str  # where the text came from: "notes.md" or "report.pdf (page 3)"
    text: str


@dataclass
class Chunk:
    source: str  # copied from the document
    index: int  # position of the chunk inside that document (0, 1, 2, ...)
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Read every supported file in `folder` (and its subfolders).

    A text file becomes one document. A PDF becomes one document per page,
    so each chunk knows which page it came from.
    """
    folder = Path(folder)
    documents = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        extension = path.suffix.lower()
        if extension in TEXT_EXTENSIONS:
            text = path.read_text(encoding="utf-8")
            documents.append(Document(source=path.name, text=text))
        elif extension == ".pdf":
            documents.extend(_load_pdf(path))
    return documents


def _load_pdf(path: Path) -> list[Document]:
    """Read a PDF. A file we can't use is skipped with a warning."""
    try:
        pages = [page.extract_text() for page in PdfReader(path).pages]
    except FileNotDecryptedError:
        print(f"Skipped {path.name}: it needs a password to open")
        return []
    except (PyPdfError, DependencyError) as error:
        print(f"Skipped {path.name}: {error}")
        return []

    documents = [
        Document(source=f"{path.name} (page {number})", text=text)
        for number, text in enumerate(pages, start=1)
        if text.strip()
    ]
    if not documents:
        print(f"Skipped {path.name}: no text found (it may be a scan)")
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
    """Split one long paragraph at sentence ends, or between words if a
    single sentence is still too long."""
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        parts.extend([sentence] if len(sentence) <= max_chars else sentence.split())

    pieces = []
    current = ""
    for part in parts:
        if current and len(current) + 1 + len(part) > max_chars:
            pieces.append(current)
            current = part
        else:
            current = f"{current} {part}" if current else part
    if current:
        pieces.append(current)
    return pieces
