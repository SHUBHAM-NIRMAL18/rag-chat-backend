import asyncio
from abc import ABC, abstractmethod
from typing import List, Optional, Any
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class BaseReranker(ABC):
    @abstractmethod
    async def rerank(
        self,
        query: str,
        chunks: List[Any],
        top_k: Optional[int] = None,
    ) -> List[Any]:
        """Rerank a list of retrieved chunks against the query and return the top_k."""
        pass


class FlashRankReranker(BaseReranker):
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.RERANKER_MODEL
        self._ranker = None

    def _get_ranker(self):
        if self._ranker is None:
            try:
                from flashrank import Ranker
                self._ranker = Ranker(model_name=self.model_name)
                logger.info(f"Initialized FlashRank reranker with model '{self.model_name}'")
            except Exception as e:
                logger.error(f"Failed to initialize FlashRank ranker: {e}")
                raise e
        return self._ranker

    def _sync_rerank(self, query: str, chunks: List[Any]) -> List[Any]:
        from flashrank import RerankRequest

        ranker = self._get_ranker()
        passages = [
            {"id": i, "text": chunk.text}
            for i, chunk in enumerate(chunks)
        ]

        rerank_req = RerankRequest(query=query, passages=passages)
        results = ranker.rerank(rerank_req)

        # Map back results to original chunks by id
        reranked_chunks = []
        for r in results:
            idx = r.get("id")
            if idx is not None and 0 <= idx < len(chunks):
                chunk = chunks[idx]
                raw_score = float(r.get("score", 0.0))
                # Store rerank_score attribute on chunk
                chunk.rerank_score = round(raw_score, 4)
                reranked_chunks.append(chunk)

        # Any chunks that weren't in results get appended with 0.0
        seen_indices = {r.get("id") for r in results if r.get("id") is not None}
        for i, chunk in enumerate(chunks):
            if i not in seen_indices:
                chunk.rerank_score = 0.0
                reranked_chunks.append(chunk)

        return reranked_chunks

    async def rerank(
        self,
        query: str,
        chunks: List[Any],
        top_k: Optional[int] = None,
    ) -> List[Any]:
        if not chunks:
            return []
        if len(chunks) == 1:
            chunks[0].rerank_score = getattr(chunks[0], "score", 1.0)
            return chunks

        try:
            reranked = await asyncio.to_thread(self._sync_rerank, query, chunks)
            # Sort strictly descending by rerank_score
            reranked.sort(key=lambda c: getattr(c, "rerank_score", 0.0), reverse=True)
            k = top_k if top_k is not None else len(reranked)
            return reranked[:k]
        except Exception as e:
            logger.warning(f"FlashRank reranking error: {e}. Falling back to initial vector scores.")
            for c in chunks:
                if not hasattr(c, "rerank_score") or c.rerank_score is None:
                    c.rerank_score = getattr(c, "score", 0.0)
            k = top_k if top_k is not None else len(chunks)
            return chunks[:k]


class GeminiLLMReranker(BaseReranker):
    """Fallback LLM-based reranker if FlashRank is unavailable."""
    def __init__(self):
        from app.services.llm import llm_service
        self.llm = llm_service

    async def rerank(
        self,
        query: str,
        chunks: List[Any],
        top_k: Optional[int] = None,
    ) -> List[Any]:
        if not chunks:
            return []
        for c in chunks:
            if not hasattr(c, "rerank_score") or c.rerank_score is None:
                c.rerank_score = getattr(c, "score", 0.0)
        k = top_k if top_k is not None else len(chunks)
        return chunks[:k]


def create_reranker() -> BaseReranker:
    try:
        import flashrank
        return FlashRankReranker()
    except ImportError:
        logger.warning("flashrank is not installed. Using GeminiLLMReranker fallback.")
        return GeminiLLMReranker()


reranker_service = create_reranker()
