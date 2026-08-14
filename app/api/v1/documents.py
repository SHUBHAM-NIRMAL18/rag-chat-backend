import uuid
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete
from app.api.deps import get_db, get_vector_store
from app.models.document import Document, DocumentChunk
from app.schemas.ingestion import (
    DocumentResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    ChunkMetadata,
)
from app.services.vectorstore import QdrantVectorStore

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("", response_model=DocumentListResponse, summary="List all ingested documents")
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    total_query = select(func.count(Document.id))
    total = (await db.execute(total_query)).scalar() or 0

    query = select(Document).order_by(Document.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    docs = result.scalars().all()

    return DocumentListResponse(
        total=total,
        documents=[DocumentResponse.model_validate(doc) for doc in docs],
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse, summary="Get document details and chunks")
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> DocumentDetailResponse:
    query = select(Document).where(Document.id == document_id)
    result = await db.execute(query)
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunk_query = select(DocumentChunk).where(DocumentChunk.document_id == document_id).order_by(DocumentChunk.chunk_index.asc())
    chunk_result = await db.execute(chunk_query)
    chunks = chunk_result.scalars().all()

    chunk_metas = [
        ChunkMetadata(
            chunk_index=c.chunk_index,
            vector_id=c.vector_id,
            char_count=len(c.text_content),
            text_preview=c.text_content[:150] + ("..." if len(c.text_content) > 150 else ""),
        )
        for c in chunks
    ]

    return DocumentDetailResponse(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        chunk_strategy=doc.chunk_strategy,
        chunk_count=doc.chunk_count,
        created_at=doc.created_at,
        chunks=chunk_metas,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete a document and its vectors")
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
) -> None:
    query = select(Document).where(Document.id == document_id)
    result = await db.execute(query)
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    await vector_store.delete_document_chunks(str(document_id))
    await db.delete(doc)
    await db.commit()
