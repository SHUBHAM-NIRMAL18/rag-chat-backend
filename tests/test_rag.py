import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.rag import RAGPipeline, RetrievedChunk
from app.services.vectorstore import QdrantVectorStore


def test_rag_prompt_builder():
    pipeline = RAGPipeline()
    chunks = [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="handbook.pdf",
            chunk_index=0,
            text="Our standard vacation policy provides 20 days off annually.",
            score=0.92,
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-1",
            filename="handbook.pdf",
            chunk_index=1,
            text="Employees can carry over up to 5 days into the next year.",
            score=0.88,
        ),
    ]
    history = [
        {"role": "user", "content": "Hello, I am a new employee."},
        {"role": "assistant", "content": "Welcome! How can I help you today?"},
    ]

    prompt, system_instruction = pipeline.build_prompt(
        query="How many vacation days do I get?",
        retrieved_chunks=chunks,
        conversation_history=history,
    )

    assert "handbook.pdf" in prompt
    assert "20 days off annually" in prompt
    assert "Hello, I am a new employee" in prompt
    assert "How many vacation days do I get?" in prompt
    assert "expert AI assistant" in system_instruction


@pytest.mark.asyncio
async def test_rag_retrieve_chunks():
    mock_embeddings = MagicMock()
    mock_embeddings.embed_query = AsyncMock(return_value=[0.1] * 768)

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.search = AsyncMock(
        return_value=[
            {
                "id": "vec-123",
                "score": 0.95,
                "payload": {
                    "document_id": "doc-abc",
                    "filename": "guide.txt",
                    "chunk_index": 0,
                    "text": "FastAPI is modern and fast.",
                },
            }
        ]
    )

    pipeline = RAGPipeline(embeddings=mock_embeddings)
    retrieved = await pipeline.retrieve(query="What is FastAPI?", vector_store=mock_vectorstore, limit=1)

    assert len(retrieved) == 1
    assert retrieved[0].chunk_id == "vec-123"
    assert retrieved[0].filename == "guide.txt"
    assert retrieved[0].text == "FastAPI is modern and fast."
    assert retrieved[0].score == 0.95
