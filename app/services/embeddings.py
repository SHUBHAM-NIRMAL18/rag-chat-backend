import asyncio
import hashlib
import json
from typing import List, Optional, Any
from google import genai
from google.genai import types
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class GeminiEmbeddingService:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._client: Optional[genai.Client] = None
        if self.api_key:
            self._client = genai.Client(api_key=self.api_key)

    def _get_client(self) -> Optional[genai.Client]:
        if self._client is None and settings.GEMINI_API_KEY:
            self.api_key = settings.GEMINI_API_KEY
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def _async_embed_content(
        self,
        client: genai.Client,
        model: str,
        contents: Any,
        config: types.EmbedContentConfig,
    ):
        """Non-blocking call to Gemini embedding generation with safe fallback."""
        try:
            if hasattr(client, "aio") and hasattr(client.aio, "models"):
                return await client.aio.models.embed_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
        except Exception as e:
            logger.debug(f"client.aio embed_content fallback triggered: {e}")

        return await asyncio.to_thread(
            client.models.embed_content,
            model=model,
            contents=contents,
            config=config,
        )

    async def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []

        client = self._get_client()
        if not client:
            logger.warning("GEMINI_API_KEY is not configured. Generating dummy embeddings for local development.")
            return [[0.0] * settings.QDRANT_VECTOR_SIZE for _ in texts]

        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                response = await self._async_embed_content(
                    client=client,
                    model=self.model_name,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=settings.QDRANT_VECTOR_SIZE,
                    ),
                )
                if response and hasattr(response, "embeddings"):
                    for emb in response.embeddings:
                        all_embeddings.append(emb.values)
                else:
                    all_embeddings.extend([[0.0] * settings.QDRANT_VECTOR_SIZE for _ in batch])
            except Exception as e:
                logger.warning(f"embed_texts batch failed: {e}. Using fallback dummy vectors.")
                all_embeddings.extend([[0.0] * settings.QDRANT_VECTOR_SIZE for _ in batch])

        return all_embeddings

    @staticmethod
    def _cache_key(query: str) -> str:
        """Deterministic cache key for a query embedding."""
        h = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
        return f"emb_cache:{h}"

    async def embed_query(
        self,
        query: str,
        redis_client=None,
    ) -> List[float]:
        """Embed a single query string with optional Redis caching.

        If a redis_client is provided and the query has been embedded before,
        the cached vector is returned directly — saving a Gemini API call.
        """
        # Check cache first
        if redis_client is not None:
            try:
                cache_key = self._cache_key(query)
                cached = await redis_client.get(cache_key)
                if cached:
                    logger.debug(f"Embedding cache HIT for query: {query[:50]}...")
                    return json.loads(cached)
            except Exception as e:
                logger.debug(f"Embedding cache read failed (non-fatal): {e}")

        # Generate fresh embedding
        client = self._get_client()
        if not client:
            logger.warning("GEMINI_API_KEY is not configured. Generating dummy query embedding for local development.")
            return [0.0] * settings.QDRANT_VECTOR_SIZE

        vector = [0.0] * settings.QDRANT_VECTOR_SIZE
        try:
            response = await self._async_embed_content(
                client=client,
                model=self.model_name,
                contents=query,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=settings.QDRANT_VECTOR_SIZE,
                ),
            )
            if response and hasattr(response, "embeddings") and response.embeddings:
                vector = response.embeddings[0].values
        except Exception as e:
            logger.warning(f"embed_query failed: {e}. Using fallback dummy vector.")

        # Store in cache
        if redis_client is not None:
            try:
                cache_key = self._cache_key(query)
                await redis_client.set(
                    cache_key,
                    json.dumps(vector),
                    ex=settings.EMBEDDING_CACHE_TTL,
                )
                logger.debug(f"Embedding cached for query: {query[:50]}...")
            except Exception as e:
                logger.debug(f"Embedding cache write failed (non-fatal): {e}")

        return vector


embedding_service = GeminiEmbeddingService()
