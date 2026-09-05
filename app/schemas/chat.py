import re
from typing import List, Optional, Any
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique session identifier for multi-turn history",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User message (1-4000 characters)",
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=50,
        description="Number of document chunks to retrieve (1-50)",
    )
    document_id: Optional[str] = Field(
        None,
        max_length=64,
        description="Optional document ID to scope retrieval to a specific document",
    )
    enable_rewriting: Optional[bool] = Field(
        None,
        description="Optional toggle to enable or disable conversational query rewriting",
    )
    enable_reranking: Optional[bool] = Field(
        None,
        description="Optional toggle to enable or disable two-stage reranking",
    )
    score_threshold: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Optional minimum relevance score threshold (0.0 - 1.0)",
    )

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("session_id cannot be empty or whitespace only")
        if not re.match(r"^[a-zA-Z0-9_\-\.:]+$", cleaned):
            raise ValueError("session_id contains invalid characters. Only alphanumeric, dashes, underscores, dots, and colons are allowed.")
        return cleaned

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("message cannot be empty or whitespace only")
        return cleaned


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    score: float
    rerank_score: Optional[float] = None
    text_snippet: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    sources: List[SourceCitation] = []
    rewritten_query: Optional[str] = None
    booking: Optional[Any] = None


class ChatTurn(BaseModel):
    role: str
    content: str
    timestamp: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    total_messages: int
    history: List[ChatTurn]
