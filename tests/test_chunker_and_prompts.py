"""Tests for long-document chunking and versioned prompt registry."""

from pathlib import Path
import pytest

from app.services.chunker import chunk_document
from app.services.prompt_registry import PromptNotFoundError, PromptRegistry


def test_chunk_document_short_and_empty() -> None:
    assert chunk_document("   ") == []
    short = "Short single-chunk paragraph."
    assert chunk_document(short, chunk_size=500, chunk_overlap=50) == [short]


def test_chunk_document_splits_long_text() -> None:
    paragraph = "Cloud infrastructure telemetry showed 42% lower tail latency after batching. " * 25
    chunks = chunk_document(paragraph, chunk_size=400, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(len(c) <= 400 for c in chunks)


def test_prompt_registry_loads_and_renders_versions() -> None:
    registry = PromptRegistry(Path("prompts"))
    summarize_prompts = registry.list_prompts(task="summarize")
    versions = {p.version for p in summarize_prompts}
    assert {"v1", "v2", "v3"}.issubset(versions)

    sys_p, usr_p = registry.render(
        "summarize",
        "v3",
        document="Sample technical document text.",
        min_length=30,
        max_length=120,
    )
    assert "faithfulness" in usr_p.lower()
    assert "Sample technical document text." in usr_p
    assert len(sys_p) > 10


def test_prompt_registry_raises_for_missing_version() -> None:
    registry = PromptRegistry(Path("prompts"))
    with pytest.raises(PromptNotFoundError):
        registry.get("summarize", "v99")
