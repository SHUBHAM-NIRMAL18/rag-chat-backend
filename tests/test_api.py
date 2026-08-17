import pytest
import io
import json
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.api.deps import get_db, get_redis, get_vector_store
from app.services.vectorstore import QdrantVectorStore
from app.services.rag import RetrievedChunk


@pytest.mark.asyncio
async def test_health_and_readiness_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Liveness
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

        v1_resp = await client.get("/api/v1/health")
        assert v1_resp.status_code == 200
        assert v1_resp.json()["status"] == "ok"

        # Readiness Probe
        ready_resp = await client.get("/health/ready")
        assert ready_resp.status_code in [200, 503]
        data = ready_resp.json()
        assert "components" in data
        assert "postgres" in data["components"]
        assert "redis" in data["components"]
        assert "qdrant" in data["components"]


@pytest.mark.asyncio
async def test_ingest_txt_file_and_deduplication():
    mock_db = AsyncMock()
    mock_exec = MagicMock()
    mock_exec.scalar_one_or_none = MagicMock(return_value=None)
    mock_db.execute = AsyncMock(return_value=mock_exec)
    mock_db.add = MagicMock()
    mock_db.add_all = MagicMock()
    mock_db.commit = AsyncMock()
    mock_db.refresh = AsyncMock()

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.upsert_chunks = AsyncMock(return_value=["vec-1", "vec-2"])

    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_vector_store] = lambda: mock_vectorstore

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        file_content = b"This is a sample document for RAG ingestion testing. It contains useful information."
        files = {"file": ("test_doc.txt", io.BytesIO(file_content), "text/plain")}

        resp = await client.post("/api/v1/ingest?strategy=fixed&chunk_size=100&chunk_overlap=20", files=files)
        assert resp.status_code == 201
        data = resp.json()
        assert data["filename"] == "test_doc.txt"
        assert data["chunk_strategy"] == "fixed"
        assert data["chunk_count"] >= 1
        assert data["content_hash"] is not None

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint_with_scoping(monkeypatch):
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_redis.lrange = AsyncMock(return_value=[])
    mock_redis.rpush = AsyncMock()
    mock_redis.expire = AsyncMock()

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.search = AsyncMock(return_value=[])

    async def mock_generate_grounded_answer(*args, **kwargs):
        chunk = RetrievedChunk(
            chunk_id="c1",
            document_id="doc-uuid-456",
            filename="guide.txt",
            chunk_index=0,
            text="Sample text",
            score=0.95,
        )
        return "This is a grounded answer.", [chunk]

    monkeypatch.setattr("app.api.v1.chat.rag_pipeline.generate_grounded_answer", mock_generate_grounded_answer)

    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_redis] = lambda: mock_redis
    app.dependency_overrides[get_vector_store] = lambda: mock_vectorstore

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "session_id": "test-session-123",
            "message": "Hello, how does retrieval work?",
            "document_id": "doc-uuid-456",
        }
        resp = await client.post("/api/v1/chat", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "test-session-123"
        assert data["response"] == "This is a grounded answer."
        assert len(data["sources"]) == 1
        assert data["sources"][0]["document_id"] == "doc-uuid-456"

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_stream_endpoint(monkeypatch):
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_redis.lrange = AsyncMock(return_value=[])
    mock_redis.rpush = AsyncMock()
    mock_redis.expire = AsyncMock()

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.search = AsyncMock(return_value=[])

    async def mock_stream_grounded_answer(*args, **kwargs):
        chunk = RetrievedChunk(
            chunk_id="c1",
            document_id="doc-1",
            filename="guide.txt",
            chunk_index=0,
            text="Sample snippet",
            score=0.92,
        )
        async def token_gen():
            yield "Explain "
            yield "RAG."
        return token_gen(), [chunk]

    monkeypatch.setattr("app.api.v1.chat.rag_pipeline.stream_grounded_answer", mock_stream_grounded_answer)

    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_redis] = lambda: mock_redis
    app.dependency_overrides[get_vector_store] = lambda: mock_vectorstore

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "session_id": "test-stream-123",
            "message": "Explain RAG in simple terms",
        }
        resp = await client.post("/api/v1/chat/stream", json=payload)
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = resp.text
        assert "event: sources" in body
        assert "event: token" in body
        assert "event: done" in body

    app.dependency_overrides.clear()
