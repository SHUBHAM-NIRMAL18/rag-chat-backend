from typing import List, Optional
import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict
from app.services.chunking import ChunkStrategy


class ChunkMetadata(BaseModel):
    chunk_index: int
    vector_id: str
    char_count: int
    text_preview: str


class IngestionResponse(BaseModel):
    document_id: uuid.UUID
    filename: str
    file_type: str
    file_size_bytes: int
    chunk_strategy: ChunkStrategy
    chunk_count: int
    content_hash: Optional[str] = None
    created_at: datetime
    message: str = "Document successfully ingested and indexed"


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    file_type: str
    file_size_bytes: int
    chunk_strategy: str
    chunk_count: int
    content_hash: Optional[str] = None
    created_at: datetime


class DocumentDetailResponse(DocumentResponse):
    chunks: List[ChunkMetadata] = []


class DocumentListResponse(BaseModel):
    total: int
    documents: List[DocumentResponse]
