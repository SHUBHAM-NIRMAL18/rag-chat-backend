import json
from typing import List, Optional, AsyncGenerator
from fastapi import APIRouter, Depends, Path, status
from fastapi.responses import StreamingResponse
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

    rewritten_query: Optional[str] = None

    if booking_result.is_complete:
        try:
            saved_booking = await booking_service.save_booking(
                db=db,
                session_id=payload.session_id,
                slots=booking_result.slots,
            )
            answer = (
                f"🎉 Great news! Your interview has been successfully booked for {saved_booking.booking_date} "
                f"at {saved_booking.booking_time}. A confirmation has been registered for {saved_booking.email}."
            )
            booking_payload = {
                "status": "CONFIRMED",
                "booking": BookingResponse.model_validate(saved_booking).model_dump(mode="json"),
            }
        except ValueError as e:
            answer = f"⚠️ {str(e)}"
            booking_payload = {
                "status": "SLOT_UNAVAILABLE",
                "slots": booking_result.slots.model_dump(),
                "error": str(e),
            }
    elif booking_result.is_booking_intent:
        answer = booking_result.message or "I can help you book an interview. Could you please share your name, email, preferred date, and time?"
        booking_payload = {
            "status": "IN_PROGRESS",
            "slots": booking_result.slots.model_dump(),
            "missing_fields": booking_result.missing_fields,
        }
    else:
        rag_res = await rag_pipeline.generate_grounded_answer(
            query=payload.message,
            vector_store=vector_store,
            conversation_history=history,
            limit=payload.top_k,
            score_threshold=payload.score_threshold,
            filter_doc_id=payload.document_id,
            enable_rewriting=payload.enable_rewriting,
            enable_reranking=payload.enable_reranking,
            redis_client=redis_client,
        )
        if len(rag_res) == 3:
            answer, retrieved_chunks, search_query = rag_res
        else:
            answer, retrieved_chunks = rag_res
            search_query = payload.message

        if search_query != payload.message:
            rewritten_query = search_query

        sources = [
            SourceCitation(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                score=round(c.score, 4),
                rerank_score=round(c.rerank_score, 4) if c.rerank_score is not None else None,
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
        rewritten_query=rewritten_query,
        booking=booking_payload,
    )


@router.post("/stream", summary="Stream chat response using Server-Sent Events (SSE)")
async def chat_message_stream(
    payload: ChatRequest,
    redis_client: aioredis.Redis = Depends(get_redis),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    db: AsyncSession = Depends(get_db),
):
    """Real-time token-by-token streaming endpoint via Server-Sent Events."""
    history = await redis_memory_service.get_history(redis_client, payload.session_id)

    booking_result = await booking_service.extract_slots_from_conversation(
        current_message=payload.message,
        conversation_history=history,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        nonlocal history
        full_text_accum = []

        if booking_result.is_complete:
            try:
                saved_booking = await booking_service.save_booking(
                    db=db,
                    session_id=payload.session_id,
                    slots=booking_result.slots,
                )
                answer = (
                    f"🎉 Great news! Your interview has been successfully booked for {saved_booking.booking_date} "
                    f"at {saved_booking.booking_time}. A confirmation has been registered for {saved_booking.email}."
                )
                b_dict = {
                    "status": "CONFIRMED",
                    "booking": BookingResponse.model_validate(saved_booking).model_dump(mode="json"),
                }
            except ValueError as e:
                answer = f"⚠️ {str(e)}"
                b_dict = {
                    "status": "SLOT_UNAVAILABLE",
                    "slots": booking_result.slots.model_dump(),
                    "error": str(e),
                }

            yield f"event: booking\ndata: {json.dumps(b_dict)}\n\n"
            yield f"event: token\ndata: {json.dumps({'token': answer})}\n\n"
            full_text_accum.append(answer)

        elif booking_result.is_booking_intent:
            answer = booking_result.message or "I can help you book an interview. Could you please share your name, email, preferred date, and time?"
            b_dict = {
                "status": "IN_PROGRESS",
                "slots": booking_result.slots.model_dump(),
                "missing_fields": booking_result.missing_fields,
            }
            yield f"event: booking\ndata: {json.dumps(b_dict)}\n\n"
            yield f"event: token\ndata: {json.dumps({'token': answer})}\n\n"
            full_text_accum.append(answer)

        else:
            rag_stream_res = await rag_pipeline.stream_grounded_answer(
                query=payload.message,
                vector_store=vector_store,
                conversation_history=history,
                limit=payload.top_k,
                score_threshold=payload.score_threshold,
                filter_doc_id=payload.document_id,
                enable_rewriting=payload.enable_rewriting,
                enable_reranking=payload.enable_reranking,
                redis_client=redis_client,
            )
            if len(rag_stream_res) == 3:
                stream_gen, retrieved_chunks, search_query = rag_stream_res
            else:
                stream_gen, retrieved_chunks = rag_stream_res
                search_query = payload.message

            if search_query and search_query != payload.message:
                yield f"event: query_rewrite\ndata: {json.dumps({'original': payload.message, 'rewritten': search_query})}\n\n"

            citations = [
                {
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "filename": c.filename,
                    "chunk_index": c.chunk_index,
                    "score": round(c.score, 4),
                    "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
                    "text_snippet": c.text[:200] + ("..." if len(c.text) > 200 else ""),
                }
                for c in retrieved_chunks
            ]
            yield f"event: sources\ndata: {json.dumps({'sources': citations, 'rewritten_query': search_query if search_query != payload.message else None})}\n\n"

            async for token in stream_gen:
                full_text_accum.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"

        complete_response = "".join(full_text_accum)
        await redis_memory_service.add_turn(
            redis_client=redis_client,
            session_id=payload.session_id,
            user_message=payload.message,
            assistant_message=complete_response,
        )

        yield f"event: done\ndata: {json.dumps({'session_id': payload.session_id, 'full_text': complete_response})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{session_id}", response_model=SessionHistoryResponse, summary="Get conversation history for a session")
async def get_chat_history(
    session_id: str = Path(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_\-\.:]+$", description="Session identifier"),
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
    session_id: str = Path(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_\-\.:]+$", description="Session identifier"),
    redis_client: aioredis.Redis = Depends(get_redis),
) -> None:
    await redis_memory_service.clear_session(redis_client, session_id)
