from typing import Dict
from fastapi import APIRouter
from app.api.v1.ingestion import router as ingestion_router
from app.api.v1.documents import router as documents_router
from app.api.v1.chat import router as chat_router
from app.api.v1.booking import router as booking_router

api_router = APIRouter()

api_router.include_router(ingestion_router)
api_router.include_router(documents_router)
api_router.include_router(chat_router)
api_router.include_router(booking_router)


@api_router.get("/health", summary="Health Check")
async def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "rag-chat-backend"}
