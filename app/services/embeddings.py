from typing import List, Optional
import google.generativeai as genai
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class GeminiEmbeddingService:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.EMBEDDING_MODEL
        if self.api_key:
            genai.configure(api_key=self.api_key)

    def _normalize_model_name(self) -> str:
        if not self.model_name.startswith("models/"):
            return f"models/{self.model_name}"
        return self.model_name

    async def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []

        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. Generating deterministic dummy embeddings for local testing.")
            return [[0.0] * settings.QDRANT_VECTOR_SIZE for _ in texts]

        model = self._normalize_model_name()
        all_embeddings: List[List[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = genai.embed_content(
                model=model,
                content=batch,
                task_type="retrieval_document",
            )
            embeddings = response.get("embedding", [])
            all_embeddings.extend(embeddings)

        return all_embeddings

    async def embed_query(self, query: str) -> List[float]:
        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. Generating deterministic dummy query embedding for local testing.")
            return [0.0] * settings.QDRANT_VECTOR_SIZE

        model = self._normalize_model_name()
        response = genai.embed_content(
            model=model,
            content=query,
            task_type="retrieval_query",
        )
        return response.get("embedding", [])


embedding_service = GeminiEmbeddingService()
