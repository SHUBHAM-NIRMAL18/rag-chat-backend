from typing import List, Optional
from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession
import redis.asyncio as aioredis
from app.api.deps import get_db, get_redis, get_vector_store
from app.schemas.chat import ChatRequest, ChatResponse, SourceCitation, SessionHistoryResponse, ChatTurn
from app.schemas.booking import BookingResponse
from app.services.booking import booking_service
from app.services.rag import rag_pipeline
from app.services.redis_memory import redis_memory_service
from app.services.vectorstore import QdrantVectorStore

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse, summary="Send a chat message (RAG + Interview Booking)")
async def chat_message(
    payload: ChatRequest,
    redis_client: aioredis.Redis = Depends(get_redis),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    history = await redis_memory_service.get_history(redis_client, payload.session_id)

    booking_result = await booking_service.extract_slots_from_conversation(
        current_message=payload.message,
        conversation_history=history,
    )

    booking_payload: Optional[dict] = None
    sources: List[SourceCitation] = []
    answer: str = ""

    if booking_result.is_complete:
        saved_booking = await booking_service.save_booking(
            db=db,
            session_id=payload.session_id,
            slots=booking_result.slots,
        )
        answer = (
            f"🎉 Great news! Your interview has been successfully booked for {saved_booking.booking_date} "
            f"at {saved_booking.booking_time}. A confirmation has been sent to {saved_booking.email}."
        )
        booking_payload = {
            "status": "CONFIRMED",
            "booking": BookingResponse.model_validate(saved_booking).model_dump(mode="json"),
        }
    elif booking_result.is_booking_intent:
        answer = booking_result.message or "I can help you book an interview. Could you please share your name, email, preferred date, and time?"
        booking_payload = {
            "status": "IN_PROGRESS",
            "slots": booking_result.slots.model_dump(),
            "missing_fields": booking_result.missing_fields,
        }
    else:
        answer, retrieved_chunks = await rag_pipeline.generate_grounded_answer(
            query=payload.message,
            vector_store=vector_store,
            conversation_history=history,
            limit=payload.top_k,
        )
        sources = [
            SourceCitation(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                score=round(c.score, 4),
                text_snippet=c.text[:200] + ("..." if len(c.text) > 200 else ""),
            )
            for c in retrieved_chunks
        ]

    await redis_memory_service.add_turn(
        redis_client=redis_client,
        session_id=payload.session_id,
        user_message=payload.message,
        assistant_message=answer,
    )

    return ChatResponse(
        session_id=payload.session_id,
        response=answer,
        sources=sources,
        booking=booking_payload,
    )


@router.get("/history/{session_id}", response_model=SessionHistoryResponse, summary="Get conversation history for a session")
async def get_chat_history(
    session_id: str,
    redis_client: aioredis.Redis = Depends(get_redis),
) -> SessionHistoryResponse:
    history = await redis_memory_service.get_history(redis_client, session_id)
    turns = [
        ChatTurn(
            role=item.get("role", "unknown"),
            content=item.get("content", ""),
            timestamp=item.get("timestamp", ""),
        )
        for item in history
    ]
    return SessionHistoryResponse(
        session_id=session_id,
        total_messages=len(turns),
        history=turns,
    )


@router.delete("/history/{session_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Clear session conversation history")
async def clear_chat_history(
    session_id: str,
    redis_client: aioredis.Redis = Depends(get_redis),
) -> None:
    await redis_memory_service.clear_session(redis_client, session_id)
