import uuid
from typing import List
from fastapi import APIRouter, Depends, File, Query, UploadFile, status, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.api.deps import get_db, get_vector_store
from app.core.config import settings
from app.models.document import Document, DocumentChunk
from app.schemas.ingestion import IngestionResponse
from app.services.chunking import ChunkStrategy, get_chunker
from app.services.embeddings import embedding_service
from app.services.parser import document_parser
from app.services.vectorstore import QdrantVectorStore

router = APIRouter(tags=["Ingestion"])


@router.post(
    "/ingest",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest a document (.pdf, .txt, .md, .json) with deduplication",
)
async def ingest_document(
    file: UploadFile = File(..., description="Document file (.pdf, .txt, .md, .json)"),
    strategy: ChunkStrategy = Query(ChunkStrategy.FIXED, description="Chunking strategy: fixed or semantic"),
    chunk_size: int = Query(settings.DEFAULT_CHUNK_SIZE, ge=50, le=10000, description="Max characters per chunk (50-10000)"),
    chunk_overlap: int = Query(settings.DEFAULT_CHUNK_OVERLAP, ge=0, le=5000, description="Overlap characters for fixed chunking (0-5000)"),
    db: AsyncSession = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
) -> IngestionResponse:
    if strategy == ChunkStrategy.FIXED and chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail=f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size}).",
        )

    text, ext, file_size, content_hash = await document_parser.extract_text_from_file(file)
    safe_filename = document_parser.sanitize_filename(file.filename or "unknown")

    # Check for duplicate document via SHA-256 content hash
    existing_query = select(Document).where(Document.content_hash == content_hash)
    existing_doc = (await db.execute(existing_query)).scalar_one_or_none()
    if existing_doc:
        return IngestionResponse(
            document_id=existing_doc.id,
            filename=existing_doc.filename,
            file_type=existing_doc.file_type,
            file_size_bytes=existing_doc.file_size_bytes,
            chunk_strategy=ChunkStrategy(existing_doc.chunk_strategy),
            chunk_count=existing_doc.chunk_count,
            content_hash=existing_doc.content_hash,
            created_at=existing_doc.created_at,
            message="Document already exists with identical content. Returning existing indexed document.",
        )

    try:
        chunker = get_chunker(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        text_chunks = chunker.chunk(text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text_chunks:
        raise HTTPException(status_code=400, detail="Document could not be chunked.")

    document_id = uuid.uuid4()
    chunk_texts = [c.text for c in text_chunks]

    embeddings = await embedding_service.embed_texts(chunk_texts)

    payloads = [
        {
            "document_id": str(document_id),
            "chunk_index": c.index,
            "text": c.text,
            "filename": safe_filename,
            "file_type": ext,
            "strategy": strategy.value,
        }
        for c in text_chunks
    ]

    vector_ids = [str(uuid.uuid4()) for _ in text_chunks]
    await vector_store.upsert_chunks(vectors=embeddings, payloads=payloads, ids=vector_ids)

    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)

    doc_record = Document(
        id=document_id,
        filename=safe_filename,
        file_type=ext,
        file_size_bytes=file_size,
        chunk_strategy=strategy.value,
        chunk_count=len(text_chunks),
        content_hash=content_hash,
        created_at=now,
    )
    db.add(doc_record)

    chunk_records = [
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=document_id,
            chunk_index=c.index,
            vector_id=vid,
            text_content=c.text,
            created_at=now,
        )
        for c, vid in zip(text_chunks, vector_ids)
    ]
    db.add_all(chunk_records)
    await db.commit()
    await db.refresh(doc_record)

    return IngestionResponse(
        document_id=doc_record.id,
        filename=doc_record.filename,
        file_type=doc_record.file_type,
        file_size_bytes=doc_record.file_size_bytes,
        chunk_strategy=strategy,
        chunk_count=doc_record.chunk_count,
        content_hash=doc_record.content_hash,
        created_at=doc_record.created_at,
        message="Document successfully ingested, chunked, embedded, and indexed.",
    )
