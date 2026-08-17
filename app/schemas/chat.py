from typing import List, Optional, Any
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier for multi-turn history")
    message: str = Field(..., min_length=1, description="User message")
    top_k: Optional[int] = Field(None, description="Number of document chunks to retrieve")
    document_id: Optional[str] = Field(None, description="Optional document ID to scope retrieval to a specific document")


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text_snippet: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    sources: List[SourceCitation] = []
    booking: Optional[Any] = None


class ChatTurn(BaseModel):
    role: str
    content: str
    timestamp: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    total_messages: int
    history: List[ChatTurn]
