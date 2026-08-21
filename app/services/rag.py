from typing import List, Dict, Any, Optional, Tuple, AsyncGenerator
import redis.asyncio as aioredis
from dataclasses import dataclass
from app.core.config import settings
from app.core.logging import get_logger
from app.services.embeddings import GeminiEmbeddingService, embedding_service
from app.services.llm import GeminiLLMService, llm_service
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
        llm: Optional[GeminiLLMService] = None,
        top_k: Optional[int] = None,
    ):
        self.embeddings = embeddings or embedding_service
        self.llm = llm or llm_service
        self.top_k = top_k or settings.TOP_K_RETRIEVAL

    async def retrieve(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> List[RetrievedChunk]:
        k = limit or self.top_k
        query_vector = await self.embeddings.embed_query(query, redis_client=redis_client)

        search_results = await vector_store.search(
            query_vector=query_vector,
            limit=k,
            score_threshold=score_threshold,
            filter_doc_id=filter_doc_id,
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

    def build_prompt(
        self,
        query: str,
        retrieved_chunks: List[RetrievedChunk],
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, str]:
        system_instruction = (
            "You are an expert AI assistant grounded in retrieved company/project documents. "
            "Your job is to provide accurate, helpful, and concise answers based strictly on the retrieved document context. "
            "If the context does not contain the answer, politely state that the information is not available in the uploaded documents. "
            "If the user is asking to schedule or book an interview, assist them naturally."
        )

        context_blocks: List[str] = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_blocks.append(f"[Source {i} - File: {chunk.filename}, Chunk #{chunk.chunk_index}]:\n{chunk.text}")

        context_text = "\n\n".join(context_blocks) if context_blocks else "No relevant document context found."

        history_blocks: List[str] = []
        if conversation_history:
            for turn in conversation_history:
                role = "User" if turn.get("role") == "user" else "Assistant"
                content = turn.get("content", "")
                history_blocks.append(f"{role}: {content}")
        history_text = "\n".join(history_blocks) if history_blocks else "No prior conversation history."

        prompt = f"""--- RETRIEVED DOCUMENT CONTEXT ---
{context_text}

--- RECENT CONVERSATION HISTORY ---
{history_text}

--- CURRENT USER QUERY ---
User: {query}

Assistant:"""

        return prompt, system_instruction

    async def generate_grounded_answer(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        limit: Optional[int] = None,
        filter_doc_id: Optional[str] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> Tuple[str, List[RetrievedChunk]]:
        chunks = await self.retrieve(
            query=query,
            vector_store=vector_store,
            limit=limit,
            filter_doc_id=filter_doc_id,
            redis_client=redis_client,
        )
        prompt, system_instruction = self.build_prompt(query, chunks, conversation_history)
        answer = await self.llm.generate_text(prompt=prompt, system_instruction=system_instruction)
        return answer, chunks

    async def stream_grounded_answer(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        limit: Optional[int] = None,
        filter_doc_id: Optional[str] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> Tuple[AsyncGenerator[str, None], List[RetrievedChunk]]:
        chunks = await self.retrieve(
            query=query,
            vector_store=vector_store,
            limit=limit,
            filter_doc_id=filter_doc_id,
            redis_client=redis_client,
        )
        prompt, system_instruction = self.build_prompt(query, chunks, conversation_history)
        stream_gen = self.llm.stream_text(prompt=prompt, system_instruction=system_instruction)
        return stream_gen, chunks


rag_pipeline = RAGPipeline()
