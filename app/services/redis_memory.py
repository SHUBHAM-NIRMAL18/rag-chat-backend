import json
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import redis.asyncio as aioredis
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RedisMemoryService:
    def __init__(self, ttl: Optional[int] = None, max_messages: Optional[int] = None):
        self.ttl = ttl or settings.REDIS_SESSION_TTL
        self.max_messages = max_messages or settings.REDIS_MEMORY_MAX_MESSAGES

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
        pipe = await redis_client.pipeline(transaction=True)
        pipe.rpush(key, json.dumps(message))
        # Cap the list to max_messages to prevent unbounded memory growth
        pipe.ltrim(key, -self.max_messages, -1)
        pipe.expire(key, self.ttl)
        await pipe.execute()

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
