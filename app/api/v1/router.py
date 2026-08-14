from typing import Dict
from fastapi import APIRouter

api_router = APIRouter()


@api_router.get("/health", summary="Health Check")
async def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "rag-chat-backend"}
