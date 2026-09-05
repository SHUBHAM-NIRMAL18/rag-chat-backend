import pytest
from unittest.mock import AsyncMock, MagicMock
from app.services.query_rewriter import ConversationalQueryRewriter
from app.services.reranker import FlashRankReranker, GeminiLLMReranker
from app.services.rag import RAGPipeline, RetrievedChunk
from app.services.vectorstore import QdrantVectorStore
from app.schemas.chat import ChatRequest, ChatResponse, SourceCitation


@pytest.mark.asyncio
async def test_query_rewriter_skips_when_no_history():
    mock_llm = MagicMock()
    mock_llm.generate_text = AsyncMock()

    rewriter = ConversationalQueryRewriter(llm=mock_llm)
    result = await rewriter.rewrite_query("What is the refund policy?", conversation_history=[])

    assert result == "What is the refund policy?"
    mock_llm.generate_text.assert_not_called()


@pytest.mark.asyncio
async def test_query_rewriter_resolves_pronouns_with_history():
    mock_llm = MagicMock()
    mock_llm.generate_text = AsyncMock(return_value="What is the refund policy for Enterprise tier subscriptions?")

    rewriter = ConversationalQueryRewriter(llm=mock_llm)
    history = [
        {"role": "user", "content": "Tell me about Enterprise tier subscriptions."},
        {"role": "assistant", "content": "Enterprise tier offers 24/7 dedicated support and custom billing."},
    ]
    result = await rewriter.rewrite_query("What is its refund policy?", conversation_history=history)

    assert result == "What is the refund policy for Enterprise tier subscriptions?"
    mock_llm.generate_text.assert_called_once()


@pytest.mark.asyncio
async def test_query_rewriter_fallback_on_error():
    mock_llm = MagicMock()
    mock_llm.generate_text = AsyncMock(side_effect=RuntimeError("LLM connection error"))

    rewriter = ConversationalQueryRewriter(llm=mock_llm)
    history = [{"role": "user", "content": "Test"}]
    result = await rewriter.rewrite_query("How does it work?", conversation_history=history)

    # Should gracefully return original query
    assert result == "How does it work?"


@pytest.mark.asyncio
async def test_flashrank_reranker_scores_and_sorts():
    reranker = FlashRankReranker()
    chunks = [
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            filename="fruits.txt",
            chunk_index=0,
            text="Apples and bananas are nutritious fruits eaten around the world.",
            score=0.85,
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="doc-2",
            filename="fastapi_guide.txt",
            chunk_index=0,
            text="FastAPI is a modern high-performance web framework for building APIs with Python.",
            score=0.72,
        ),
    ]

    reranked = await reranker.rerank(query="What is FastAPI Python web framework?", chunks=chunks, top_k=2)

    assert len(reranked) == 2
    # FastAPI chunk must be ranked first despite lower initial vector score
    assert reranked[0].chunk_id == "chunk-2"
    assert reranked[0].rerank_score is not None
    assert reranked[0].rerank_score > reranked[1].rerank_score


@pytest.mark.asyncio
async def test_rag_pipeline_advanced_two_stage_retrieval():
    mock_embeddings = MagicMock()
    mock_embeddings.embed_query = AsyncMock(return_value=[0.1] * 768)

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.search = AsyncMock(
        return_value=[
            {
                "id": "c-1",
                "score": 0.88,
                "payload": {"document_id": "d-1", "filename": "doc.txt", "chunk_index": 0, "text": "Kubernetes orchestration."},
            },
            {
                "id": "c-2",
                "score": 0.20,  # Below threshold
                "payload": {"document_id": "d-1", "filename": "doc.txt", "chunk_index": 1, "text": "Unrelated content."},
            },
        ]
    )

    mock_rewriter = MagicMock()
    mock_rewriter.rewrite_query = AsyncMock(return_value="Standalone query about Kubernetes")

    pipeline = RAGPipeline(
        embeddings=mock_embeddings,
        query_rewriter=mock_rewriter,
        score_threshold=0.35,
    )

    history = [{"role": "user", "content": "We use Kubernetes."}]
    chunks, search_query = await pipeline.retrieve_pipeline(
        query="How does it scale?",
        vector_store=mock_vectorstore,
        conversation_history=history,
        limit=4,
        enable_rewriting=True,
        enable_reranking=True,
    )

    # Low score chunk (0.20) should have been pruned by threshold 0.35
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "c-1"
    assert search_query == "Standalone query about Kubernetes"


def test_chat_schema_advanced_fields():
    req = ChatRequest(
        session_id="test-session-123",
        message="What is the pricing?",
        enable_rewriting=True,
        enable_reranking=True,
        score_threshold=0.45,
    )
    assert req.enable_rewriting is True
    assert req.enable_reranking is True
    assert req.score_threshold == 0.45

    cit = SourceCitation(
        chunk_id="chunk-1",
        document_id="doc-1",
        filename="pricing.pdf",
        chunk_index=0,
        score=0.88,
        rerank_score=0.96,
        text_snippet="Pricing starts at $20/mo",
    )
    assert cit.rerank_score == 0.96

    resp = ChatResponse(
        session_id="test-session-123",
        response="Starts at $20/mo",
        sources=[cit],
        rewritten_query="What is the monthly pricing plan?",
    )
    assert resp.rewritten_query == "What is monthly pricing plan?" or "pricing" in resp.rewritten_query
