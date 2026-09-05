from typing import List, Dict, Any, Optional, Tuple, AsyncGenerator
import redis.asyncio as aioredis
from dataclasses import dataclass
from app.core.config import settings
from app.core.logging import get_logger
from app.services.embeddings import GeminiEmbeddingService, embedding_service
from app.services.llm import GeminiLLMService, llm_service
from app.services.vectorstore import QdrantVectorStore
from app.services.query_rewriter import ConversationalQueryRewriter, query_rewriter as default_query_rewriter
from app.services.reranker import BaseReranker, reranker_service as default_reranker

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
    rerank_score: Optional[float] = None


class RAGPipeline:
    def __init__(
        self,
        embeddings: Optional[GeminiEmbeddingService] = None,
        llm: Optional[GeminiLLMService] = None,
        query_rewriter: Optional[ConversationalQueryRewriter] = None,
        reranker: Optional[BaseReranker] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ):
        self.embeddings = embeddings or embedding_service
        self.llm = llm or llm_service
        self.query_rewriter = query_rewriter or default_query_rewriter
        self.reranker = reranker or default_reranker
        self.top_k = top_k or settings.TOP_K_RETRIEVAL
        self.score_threshold = score_threshold if score_threshold is not None else settings.RETRIEVAL_SCORE_THRESHOLD

    async def retrieve(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> List[RetrievedChunk]:
        """Low-level direct vector search against Qdrant."""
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
                    rerank_score=None,
                )
            )

        return retrieved

    async def retrieve_pipeline(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
        enable_rewriting: Optional[bool] = None,
        enable_reranking: Optional[bool] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> Tuple[List[RetrievedChunk], str]:
        """
        Two-stage Advanced RAG retrieval pipeline:
        1. Contextual Query Disambiguation (Query Rewriter)
        2. Stage 1: Candidate Over-fetching from Qdrant
        3. Dynamic Relevance Score Threshold Filtering
        4. Stage 2: Cross-Encoder / FlashRank Reranking
        """
        # Step 1: Query Rewriting
        should_rewrite = settings.ENABLE_QUERY_REWRITING if enable_rewriting is None else enable_rewriting
        search_query = query
        if should_rewrite:
            search_query = await self.query_rewriter.rewrite_query(query, conversation_history)

        # Step 2: Stage 1 Candidate Retrieval (over-fetch if reranking is enabled)
        final_k = limit or self.top_k
        should_rerank = settings.ENABLE_RERANKING if enable_reranking is None else enable_reranking
        fetch_k = max(final_k * 3, settings.RETRIEVAL_CANDIDATES_LIMIT) if should_rerank else final_k

        threshold = score_threshold if score_threshold is not None else self.score_threshold

        candidates = await self.retrieve(
            query=search_query,
            vector_store=vector_store,
            limit=fetch_k,
            score_threshold=threshold,
            filter_doc_id=filter_doc_id,
            redis_client=redis_client,
        )

        if threshold is not None and threshold > 0.0:
            candidates = [c for c in candidates if c.score >= threshold]

        if not candidates:
            logger.info(f"No document candidates passed threshold ({threshold}) for query: '{search_query}'")
            return [], search_query

        # Step 3: Stage 2 Reranking
        if should_rerank and len(candidates) > 0:
            reranked = await self.reranker.rerank(
                query=query,  # Rerank using the user's authentic question
                chunks=candidates,
                top_k=final_k,
            )
            return reranked, search_query

        # Fallback if reranking is disabled
        for c in candidates:
            if c.rerank_score is None:
                c.rerank_score = c.score

        return candidates[:final_k], search_query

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
            score_info = f"Vector Score: {chunk.score:.4f}"
            if chunk.rerank_score is not None:
                score_info += f", Rerank Score: {chunk.rerank_score:.4f}"
            context_blocks.append(
                f"[Source {i} - File: {chunk.filename}, Chunk #{chunk.chunk_index} ({score_info})]:\n{chunk.text}"
            )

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
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
        enable_rewriting: Optional[bool] = None,
        enable_reranking: Optional[bool] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> Tuple[str, List[RetrievedChunk], str]:
        chunks, search_query = await self.retrieve_pipeline(
            query=query,
            vector_store=vector_store,
            conversation_history=conversation_history,
            limit=limit,
            score_threshold=score_threshold,
            filter_doc_id=filter_doc_id,
            enable_rewriting=enable_rewriting,
            enable_reranking=enable_reranking,
            redis_client=redis_client,
        )
        prompt, system_instruction = self.build_prompt(query, chunks, conversation_history)
        answer = await self.llm.generate_text(prompt=prompt, system_instruction=system_instruction)
        return answer, chunks, search_query

    async def stream_grounded_answer(
        self,
        query: str,
        vector_store: QdrantVectorStore,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_doc_id: Optional[str] = None,
        enable_rewriting: Optional[bool] = None,
        enable_reranking: Optional[bool] = None,
        redis_client: Optional[aioredis.Redis] = None,
    ) -> Tuple[AsyncGenerator[str, None], List[RetrievedChunk], str]:
        chunks, search_query = await self.retrieve_pipeline(
            query=query,
            vector_store=vector_store,
            conversation_history=conversation_history,
            limit=limit,
            score_threshold=score_threshold,
            filter_doc_id=filter_doc_id,
            enable_rewriting=enable_rewriting,
            enable_reranking=enable_reranking,
            redis_client=redis_client,
        )
        prompt, system_instruction = self.build_prompt(query, chunks, conversation_history)
        stream_gen = self.llm.stream_text(prompt=prompt, system_instruction=system_instruction)
        return stream_gen, chunks, search_query


rag_pipeline = RAGPipeline()
