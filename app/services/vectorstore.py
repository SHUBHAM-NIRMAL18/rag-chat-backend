from typing import List, Dict, Any, Optional
import uuid
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as rest_models
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class QdrantVectorStore:
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        grpc_port: Optional[int] = None,
        collection_name: Optional[str] = None,
        vector_size: Optional[int] = None,
    ):
        self.host = host or settings.QDRANT_HOST
        self.port = port or settings.QDRANT_PORT
        self.grpc_port = grpc_port or settings.QDRANT_GRPC_PORT
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME
        self.vector_size = vector_size or settings.QDRANT_VECTOR_SIZE
        self._collection_verified = False

        # Use gRPC for faster vector operations (~2-3x speedup over REST)
        self.client = AsyncQdrantClient(
            host=self.host,
            port=self.port,
            grpc_port=self.grpc_port,
            prefer_grpc=True,
        )

    async def ensure_collection(self) -> None:
        """Create the collection if it doesn't exist. Call once at startup."""
        if self._collection_verified:
            return

        collections = await self.client.get_collections()
        collection_names = [col.name for col in collections.collections]

        if self.collection_name not in collection_names:
            logger.info(f"Creating Qdrant collection '{self.collection_name}' with size {self.vector_size}...")
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=rest_models.VectorParams(
                    size=self.vector_size,
                    distance=rest_models.Distance.COSINE,
                ),
            )
            logger.info(f"Qdrant collection '{self.collection_name}' created.")
        else:
            logger.info(f"Qdrant collection '{self.collection_name}' already exists.")

        self._collection_verified = True

    async def upsert_chunks(
        self,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        point_ids = ids if ids is not None else [str(uuid.uuid4()) for _ in range(len(vectors))]

        points = [
            rest_models.PointStruct(
                id=pid,
                vector=vec,
                payload=payload,
            )
            for pid, vec, payload in zip(point_ids, vectors, payloads)
        ]

        await self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        return point_ids

    async def search(
        self,
        query_vector: List[float],
        limit: int = 4,
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_filter = None
        if filter_doc_id:
            query_filter = rest_models.Filter(
                must=[
                    rest_models.FieldCondition(
                        key="document_id",
                        match=rest_models.MatchValue(value=filter_doc_id),
                    )
                ]
            )

        search_result = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True,
        )

        return [
            {
                "id": str(point.id),
                "score": point.score,
                "payload": point.payload or {},
            }
            for point in search_result.points
        ]

    async def delete_document_chunks(self, document_id: str) -> None:
        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=rest_models.FilterSelector(
                filter=rest_models.Filter(
                    must=[
                        rest_models.FieldCondition(
                            key="document_id",
                            match=rest_models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
        )

    async def close(self) -> None:
        await self.client.close()
