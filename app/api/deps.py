from typing import AsyncGenerator
from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession
import redis.asyncio as aioredis
from app.db.postgres import get_db_session
from app.db.redis import get_redis_client
from app.services.vectorstore import QdrantVectorStore

vector_store_instance = QdrantVectorStore()


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async for session in get_db_session():
        yield session


async def get_redis() -> aioredis.Redis:
    return await get_redis_client()


def get_vector_store() -> QdrantVectorStore:
    return vector_store_instance
