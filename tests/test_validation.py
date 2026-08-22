import pytest
import io
import json
from unittest.mock import AsyncMock, MagicMock
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.api.deps import get_db, get_redis, get_vector_store
from app.schemas.chat import ChatRequest
from app.schemas.booking import BookingSlots
from app.services.booking import BookingService
from app.services.chunking import SemanticStructuralChunker, FixedSizeChunker, get_chunker, ChunkStrategy
from app.services.parser import DocumentParserService
from app.services.vectorstore import QdrantVectorStore


# ==========================================
# 1. Chat Schema & Endpoint Validations
# ==========================================

@pytest.mark.asyncio
async def test_chat_empty_or_whitespace_message_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Whitespace-only message
        resp = await client.post("/api/v1/chat", json={"session_id": "s1", "message": "   "})
        assert resp.status_code == 422
        data = resp.json()
        assert "detail" in data
        assert any("message" in e.get("field", "") for e in data.get("errors", []))


@pytest.mark.asyncio
async def test_chat_message_too_long_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        long_message = "A" * 4001
        resp = await client.post("/api/v1/chat", json={"session_id": "s1", "message": long_message})
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_chat_invalid_session_id_rejected():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Invalid characters like spaces, slashes, or special symbols
        resp = await client.post("/api/v1/chat", json={"session_id": "bad/session/id!", "message": "Hello"})
        assert resp.status_code == 422


@pytest.mark.asyncio
async def test_chat_top_k_bounds():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Negative top_k
        resp_neg = await client.post("/api/v1/chat", json={"session_id": "s1", "message": "Hello", "top_k": 0})
        assert resp_neg.status_code == 422

        # top_k > 50
        resp_large = await client.post("/api/v1/chat", json={"session_id": "s1", "message": "Hello", "top_k": 51})
        assert resp_large.status_code == 422


@pytest.mark.asyncio
async def test_chat_history_path_param_validation():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Path with special illegal characters
        resp = await client.get("/api/v1/chat/history/invalid%20session%20id!")
        assert resp.status_code == 422


# ==========================================
# 2. Ingestion & File Upload Validations
# ==========================================

@pytest.mark.asyncio
async def test_ingest_overlap_greater_than_chunk_size():
    mock_db = AsyncMock()
    mock_vs = MagicMock(spec=QdrantVectorStore)
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_vector_store] = lambda: mock_vs

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        file_content = b"Some valid content for chunking."
        files = {"file": ("test.txt", io.BytesIO(file_content), "text/plain")}
        # chunk_overlap (100) >= chunk_size (100)
        resp = await client.post("/api/v1/ingest?strategy=fixed&chunk_size=100&chunk_overlap=100", files=files)
        assert resp.status_code == 400
        assert "chunk_overlap" in resp.json()["detail"]

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_ingest_empty_file_rejected():
    mock_db = AsyncMock()
    mock_vs = MagicMock(spec=QdrantVectorStore)
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_vector_store] = lambda: mock_vs

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("empty.txt", io.BytesIO(b""), "text/plain")}
        resp = await client.post("/api/v1/ingest", files=files)
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_ingest_unsupported_file_extension_rejected():
    mock_db = AsyncMock()
    mock_vs = MagicMock(spec=QdrantVectorStore)
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_vector_store] = lambda: mock_vs

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("script.exe", io.BytesIO(b"binary data"), "application/octet-stream")}
        resp = await client.post("/api/v1/ingest", files=files)
        assert resp.status_code == 400
        assert "Unsupported file format" in resp.json()["detail"]

    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_ingest_invalid_json_file():
    mock_db = AsyncMock()
    mock_vs = MagicMock(spec=QdrantVectorStore)
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_vector_store] = lambda: mock_vs

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("data.json", io.BytesIO(b"{ invalid json content ]"), "application/json")}
        resp = await client.post("/api/v1/ingest", files=files)
        assert resp.status_code == 400
        assert "Invalid JSON file format" in resp.json()["detail"]

    app.dependency_overrides.clear()


def test_filename_sanitization():
    # Null bytes
    with pytest.raises(Exception):
        DocumentParserService.sanitize_filename("test\x00.txt")

    # Path traversal
    assert DocumentParserService.sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert DocumentParserService.sanitize_filename("..\\..\\windows\\system32.txt") == "system32.txt"
    assert DocumentParserService.sanitize_filename("") == "unnamed_document"


# ==========================================
# 3. Booking Validations
# ==========================================

def test_booking_slots_email_validation():
    # Valid email
    slots = BookingSlots(name="Alice Doe", email="alice@test.com", date="2026-09-01", time="10:00")
    assert slots.email == "alice@test.com"

    # Invalid email regex
    with pytest.raises(ValueError, match="not a valid email address"):
        BookingSlots(email="not-an-email")


def test_booking_slots_name_validation():
    # Name too short
    with pytest.raises(ValueError, match="at least 2 characters"):
        BookingSlots(name="A")


@pytest.mark.asyncio
async def test_booking_save_past_date_rejection():
    mock_db = AsyncMock()
    service = BookingService()

    slots = BookingSlots(
        name="John Doe",
        email="john@example.com",
        date="2020-01-01",  # clearly past date
        time="10:00 AM",
    )

    with pytest.raises(ValueError, match="past date"):
        await service.save_booking(
            db=mock_db,
            session_id="session-past-date",
            slots=slots,
        )


# ==========================================
# 4. Chunking Component Validations
# ==========================================

def test_semantic_chunker_bounds_validation():
    with pytest.raises(ValueError, match="max_chunk_size must be at least 50"):
        SemanticStructuralChunker(max_chunk_size=30)

    with pytest.raises(ValueError, match="min_chunk_size must be strictly less than max_chunk_size"):
        SemanticStructuralChunker(max_chunk_size=100, min_chunk_size=150)
