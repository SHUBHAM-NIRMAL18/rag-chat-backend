from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from app.core.config import settings
from app.core.logging import get_logger
from app.services.embeddings import GeminiEmbeddingService, embedding_service
from app.services.vectorstore import QdrantVectorStore

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class RAGPipeline:
    def __init__(
        self,
        embeddings: Optional[GeminiEmbeddingService] = None,
        top_k: Optional[int] = None,
    ):
        self.embeddings = embeddings or embedding_service
        self.top_k = top_k or settings.TOP_K_RETRIEVAL

    async def retrieve(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        k = limit or self.top_k
        query_vector = await self.embeddings.embed_query(query)

        search_results = await vector_store.search(
            query_vector=query_vector,
            limit=k,
            score_threshold=score_threshold,
        )

        retrieved: List[RetrievedChunk] = []
        for r in search_results:
            payload = r.get("payload", {})
            retrieved.append(
                RetrievedChunk(
                    chunk_id=r.get("id", ""),
                    document_id=payload.get("document_id", ""),
                    filename=payload.get("filename", "unknown"),
                    chunk_index=payload.get("chunk_index", 0),
                    text=payload.get("text", ""),
                    score=r.get("score", 0.0),
                )
            )

        return retrieved
