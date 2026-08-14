import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import redis.asyncio as aioredis
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RedisMemoryService:
    def __init__(self, ttl: Optional[int] = None):
        self.ttl = ttl or settings.REDIS_SESSION_TTL

    def _get_key(self, session_id: str) -> str:
        return f"chat:session:{session_id}"

    async def get_history(self, redis_client: aioredis.Redis, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        key = self._get_key(session_id)
        raw_items = await redis_client.lrange(key, -limit, -1)
        history: List[Dict[str, Any]] = []

        for item in raw_items:
            try:
                history.append(json.loads(item))
            except json.JSONDecodeError:
                continue

        return history

    async def add_message(
        self,
        redis_client: aioredis.Redis,
        session_id: str,
        role: str,
        content: str,
    ) -> None:
        key = self._get_key(session_id)
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        await redis_client.rpush(key, json.dumps(message))
        await redis_client.expire(key, self.ttl)

    async def add_turn(
        self,
        redis_client: aioredis.Redis,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        await self.add_message(redis_client, session_id, "user", user_message)
        await self.add_message(redis_client, session_id, "assistant", assistant_message)

    async def clear_session(self, redis_client: aioredis.Redis, session_id: str) -> None:
        key = self._get_key(session_id)
        await redis_client.delete(key)


redis_memory_service = RedisMemoryService()
