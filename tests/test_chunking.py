import pytest
from app.services.chunking import (
    FixedSizeChunker,
    SemanticStructuralChunker,
    ChunkStrategy,
    get_chunker,
)


def test_fixed_size_chunker_basic():
    text = "A" * 1200
    chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)
    chunks = chunker.chunk(text)

    assert len(chunks) == 3
    assert chunks[0].index == 0
    assert chunks[0].char_count == 500
    assert chunks[1].index == 1
    assert chunks[1].char_count == 500


def test_fixed_size_chunker_overlap():
    text = "0123456789" * 10
    chunker = FixedSizeChunker(chunk_size=30, chunk_overlap=10)
    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    for c in chunks:
        assert c.char_count <= 30


def test_fixed_size_chunker_empty():
    chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)
    assert chunker.chunk("") == []
    assert chunker.chunk("   ") == []


def test_fixed_size_chunker_invalid_params():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0)
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=100, chunk_overlap=100)


def test_semantic_chunker_paragraphs():
    text = (
        "Retrieval-Augmented Generation enhances LLMs. It pulls relevant context from vector databases.\n\n"
        "Qdrant is a fast vector database. It supports high performance similarity search.\n\n"
        "FastAPI provides async REST APIs. Python 3.12 delivers high speed."
    )
    chunker = SemanticStructuralChunker(max_chunk_size=150)
    chunks = chunker.chunk(text)

    assert len(chunks) >= 2
    for c in chunks:
        assert c.char_count <= 150
        assert c.text != ""


def test_semantic_chunker_empty():
    chunker = SemanticStructuralChunker()
    assert chunker.chunk("") == []


def test_get_chunker_factory():
    fixed = get_chunker(ChunkStrategy.FIXED, chunk_size=300, chunk_overlap=30)
    assert isinstance(fixed, FixedSizeChunker)

    semantic = get_chunker(ChunkStrategy.SEMANTIC, chunk_size=400)
    assert isinstance(semantic, SemanticStructuralChunker)
