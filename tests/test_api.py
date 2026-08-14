import pytest
import io
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.api.deps import get_db, get_redis, get_vector_store
from app.services.vectorstore import QdrantVectorStore


@pytest.mark.asyncio
async def test_health_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"

        v1_resp = await client.get("/api/v1/health")
        assert v1_resp.status_code == 200
        assert v1_resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_ingest_txt_file():
    mock_db = AsyncMock()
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

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_chat_endpoint():
    mock_db = AsyncMock()
    mock_redis = AsyncMock()
    mock_redis.lrange = AsyncMock(return_value=[])
    mock_redis.rpush = AsyncMock()
    mock_redis.expire = AsyncMock()

    mock_vectorstore = MagicMock(spec=QdrantVectorStore)
    mock_vectorstore.search = AsyncMock(return_value=[])

    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_redis] = lambda: mock_redis
    app.dependency_overrides[get_vector_store] = lambda: mock_vectorstore

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "session_id": "test-session-123",
            "message": "Hello, can you help me?",
        }
        resp = await client.post("/api/v1/chat", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "test-session-123"
        assert "response" in data

    app.dependency_overrides.clear()
