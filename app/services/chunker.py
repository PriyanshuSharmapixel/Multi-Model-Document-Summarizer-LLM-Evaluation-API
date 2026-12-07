"""Long-document chunking utilities powered by LangChain text splitters."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_document(
    document: str,
    chunk_size: int = 1800,
    chunk_overlap: int = 200,
) -> list[str]:
    """Split a long document into overlapping semantic chunks."""
    cleaned = document.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )
    chunks = splitter.split_text(cleaned)
    return [c.strip() for c in chunks if c.strip()]
