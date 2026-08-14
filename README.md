# Document-Aware RAG Chatbot Backend with Interview Booking

A production-grade Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **Qdrant** vector database, **PostgreSQL** (async SQLAlchemy), **Redis** conversation memory, and **Google Gemini** for embeddings and conversational reasoning with autonomous interview booking slot extraction.

---

## Architecture Overview

```
                        +---------------------------------------------+
                        |                 Client App                  |
                        +----------------------+----------------------+
                                               |
                     +-------------------------+-------------------------+
                     |                                                   |
             [Document Ingestion]                                [Conversational Chat]
                     |                                                   |
                     v                                                   v
           POST /api/v1/ingest                                   POST /api/v1/chat
                     |                                                   |
      +--------------+--------------+                     +--------------+--------------+
      |                             |                     |                             |
[Fixed / Semantic             [Gemini Embed]        [Redis Memory]               [Custom Retrieval]
    Chunking]               (text-embedding-004)   (Fetch Session Turns)        (Cosine Search in Qdrant)
      |                             |                     |                             |
      v                             v                     +--------------+--------------+
[PostgreSQL Audit]          [Qdrant Vector DB]                           |
 (Document & Chunks)       (Indexed Chunks + Payload)                    v
                                                              [Custom Prompt Builder]
                                                                (Grounding + Context)
                                                                         |
                                                                         v
                                                               [Gemini LLM Generation]
                                                               (Grounded Response / Slots)
                                                                         |
                                                          +--------------+--------------+
                                                          |                             |
                                                   [Save Redis Turn]             [Booking Detected?]
                                                                                        |
                                                                                        v
                                                                                [PostgreSQL Booking]
```

---

## Key Features

- **Document Ingestion Pipeline (`POST /api/v1/ingest`)**:
  - Upload `.pdf` (via `pypdf`) or `.txt` files.
  - Selectable chunking strategies:
    - **Fixed-size**: Window-based character chunking with configurable overlap.
    - **Semantic/Structural**: Sentence and paragraph boundary-aware chunking for cohesive thoughts.
  - Embeddings generated via Google Gemini `text-embedding-004` (768 dimensions).
  - High-performance vector indexing in **Qdrant**.
  - Document metadata and chunk audit trails in **PostgreSQL**.

- **Conversational Grounded RAG (`POST /api/v1/chat`)**:
  - Multi-turn conversation history stored in **Redis** with configurable session TTL.
  - **Explicit Custom Retrieval**: Direct similarity query against Qdrant (no black-box LangChain abstractions).
  - Grounded prompt construction enforcing answer fidelity to retrieved document chunks.
  - Returns answer along with source document citations and similarity scores.

- **Automated Interview Booking**:
  - LLM-driven slot extraction for: `name`, `email`, `date`, `time`.
  - Multi-turn state tracking for missing fields with natural follow-up prompts.
  - Automatic persistence to PostgreSQL `bookings` table upon complete confirmation.

---

## Tech Stack

| Component | Technology |
|---|---|
| Web Framework | FastAPI, Uvicorn, Pydantic v2 |
| Relational DB | PostgreSQL 16 (Async SQLAlchemy, asyncpg) |
| Vector Database | Qdrant (`qdrant-client`) |
| In-Memory Cache | Redis 7 (`redis.asyncio`) |
| LLM & Embeddings | Google Gemini SDK (`google-genai`) |
| PDF Extraction | `pypdf` |
| Test Suite | `pytest`, `pytest-asyncio`, `httpx` |
| Containerization | Docker, Docker Compose |

---

## Project Structure

```
rag-chat-backend/
├── app/
│   ├── api/
│   │   ├── deps.py                # Dependency injection providers (DB, Redis, VectorStore)
│   │   └── v1/
│   │       ├── router.py          # Unified v1 router
│   │       ├── ingestion.py       # POST /api/v1/ingest
│   │       ├── documents.py       # GET, DELETE /api/v1/documents
│   │       ├── chat.py            # POST /api/v1/chat, GET history
│   │       └── booking.py         # GET, DELETE /api/v1/bookings
│   ├── core/
│   │   ├── config.py              # Centralized Pydantic application settings
│   │   └── logging.py             # Structured logging setup
│   ├── db/
│   │   ├── postgres.py            # Async engine, session maker, init_db
│   │   └── redis.py               # Async Redis connection pool
│   ├── models/
│   │   ├── document.py            # Document and DocumentChunk ORM models
│   │   └── booking.py             # Booking ORM model
│   ├── schemas/
│   │   ├── ingestion.py           # Ingestion request and response models
│   │   ├── chat.py                # Chat request, response, and citations
│   │   └── booking.py             # Booking slots and intent schemas
│   ├── services/
│   │   ├── chunking.py            # FixedSizeChunker & SemanticStructuralChunker
│   │   ├── embeddings.py          # Gemini embedding service with batching
│   │   ├── vectorstore.py         # Custom Qdrant client wrapper
│   │   ├── llm.py                 # Gemini LLM chat and JSON completion
│   │   ├── redis_memory.py        # Multi-turn session memory
│   │   ├── rag.py                 # Custom retrieval and prompt pipeline
│   │   ├── booking.py             # Slot extraction and booking persistence
│   │   └── parser.py              # PDF/TXT extraction service
│   └── main.py                    # FastAPI app initialization and lifespan
├── tests/
│   ├── test_chunking.py           # Fixed and semantic chunking tests
│   ├── test_rag.py                # Prompt builder and retrieval tests
│   ├── test_booking.py            # Booking slot extraction tests
│   └── test_api.py                # API endpoint integration tests
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Getting Started

### 1. Clone & Environment Setup

```bash
# Clone the repository
git clone https://github.com/SHUBHAM-NIRMAL18/rag-chat-backend.git
cd rag-chat-backend

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```

Edit `.env` and configure your credentials:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=rag_chat_db
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/rag_chat_db
QDRANT_HOST=localhost
QDRANT_PORT=6333
REDIS_HOST=localhost
REDIS_PORT=6379
```

### 3. Start Infrastructure Services

Use Docker Compose to run PostgreSQL, Qdrant, and Redis:
```bash
docker compose up -d postgres qdrant redis
```

### 4. Run the Application

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive Swagger API documentation is available at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Reference & Examples

### 1. Ingest a Document (`POST /api/v1/ingest`)

Upload a `.pdf` or `.txt` file with selectable chunking strategy (`fixed` or `semantic`).

```bash
curl -X POST "http://localhost:8000/api/v1/ingest?strategy=semantic&chunk_size=500" \
  -F "file=@company_policy.pdf"
```

**Response (`201 Created`)**:
```json
{
  "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "filename": "company_policy.pdf",
  "file_type": ".pdf",
  "file_size_bytes": 1048576,
  "chunk_strategy": "semantic",
  "chunk_count": 14,
  "created_at": "2026-08-14T23:45:00Z",
  "message": "Document successfully ingested, chunked, embedded, and indexed."
}
```

### 2. Chat with RAG (`POST /api/v1/chat`)

Query the documents across multi-turn sessions:

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-session-101",
    "message": "What is the remote work policy described in the handbook?"
  }'
```

**Response (`200 OK`)**:
```json
{
  "session_id": "user-session-101",
  "response": "According to the company policy, employees are eligible for up to 3 days of remote work per week with manager approval.",
  "sources": [
    {
      "chunk_id": "8f3b20bb-b44c-4e89-9801-6c2e55a7cb9a",
      "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "filename": "company_policy.pdf",
      "chunk_index": 2,
      "score": 0.8921,
      "text_snippet": "Remote Work Guidelines: Employees are permitted to work remotely up to 3 days per week..."
    }
  ],
  "booking": null
}
```

### 3. Interview Booking Flow in Chat

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "user-session-101",
    "message": "I would like to book an interview. My name is Jane Doe, email is jane@example.com, for August 25th at 3:00 PM."
  }'
```

**Response (`200 OK`)**:
```json
{
  "session_id": "user-session-101",
  "response": "🎉 Great news! Your interview has been successfully booked for August 25th at 3:00 PM. A confirmation has been sent to jane@example.com.",
  "sources": [],
  "booking": {
    "status": "CONFIRMED",
    "booking": {
      "id": "e6745ef0-7cd3-4e86-a70d-5847e2467d51",
      "session_id": "user-session-101",
      "name": "Jane Doe",
      "email": "jane@example.com",
      "booking_date": "August 25th",
      "booking_time": "3:00 PM",
      "status": "CONFIRMED",
      "created_at": "2026-08-14T23:46:00Z"
    }
  }
}
```

### 4. Inspect Bookings (`GET /api/v1/bookings`)

```bash
curl -X GET "http://localhost:8000/api/v1/bookings"
```

---

## Running Tests

Execute the automated test suite with `pytest`:
```bash
pytest tests/ -v
```
