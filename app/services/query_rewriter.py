from typing import List, Dict, Any, Optional
from app.core.config import settings
from app.core.logging import get_logger
from app.services.llm import GeminiLLMService, llm_service

logger = get_logger(__name__)


class ConversationalQueryRewriter:
    def __init__(self, llm: Optional[GeminiLLMService] = None):
        self.llm = llm or llm_service

    def _should_skip_rewriting(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, Any]]],
    ) -> bool:
        """Fast check to avoid redundant LLM calls when rewriting is unnecessary."""
        if not conversation_history or len(conversation_history) == 0:
            return True
        if len(query.strip()) <= 1:
            return True
        return False

    async def rewrite_query(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Transforms a conversational follow-up query containing pronouns or references
        into a self-contained, standalone search query optimized for dense vector retrieval.
        """
        trimmed_query = query.strip()
        if self._should_skip_rewriting(trimmed_query, conversation_history):
            return trimmed_query

        # Format the last 4-6 turns of conversation history for context
        recent_turns = conversation_history[-6:] if conversation_history else []
        history_lines = []
        for turn in recent_turns:
            role = "User" if turn.get("role") == "user" else "Assistant"
            content = turn.get("content", "").strip()
            # Truncate very long turn content to save context and speed up LLM call
            if len(content) > 300:
                content = content[:300] + "..."
            history_lines.append(f"{role}: {content}")

        history_context = "\n".join(history_lines)

        system_instruction = (
            "You are an expert search query optimizer for a RAG (Retrieval-Augmented Generation) system. "
            "Your task is to analyze the conversation history and the user's latest message, then formulate a "
            "single, standalone, explicit search query suitable for semantic vector retrieval.\n\n"
            "Rules:\n"
            "1. Resolve all pronouns (e.g., 'it', 'they', 'this', 'that', 'its', 'the second one') using the conversation context.\n"
            "2. If the user asks a follow-up question (e.g., 'What about security?', 'How much does it cost?', 'Can you show an example?'), "
            "make the specific topic or entity explicit.\n"
            "3. If the user's latest query is already completely standalone and self-contained, return it unchanged.\n"
            "4. Do NOT answer the question. Output ONLY the rewritten search query with NO quotes, prefixes, markdown, or commentary."
        )

        prompt = f"""Conversation History:
{history_context}

Latest User Message:
{trimmed_query}

Standalone Search Query:"""

        try:
            rewritten = await self.llm.generate_text(
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=0.0,
            )
            rewritten_clean = rewritten.strip().strip('"\'')
            if rewritten_clean and len(rewritten_clean) > 2:
                logger.info(f"Query rewritten: '{trimmed_query}' -> '{rewritten_clean}'")
                return rewritten_clean
        except Exception as e:
            logger.warning(f"Conversational query rewriting failed ({e}). Falling back to original query.")

        return trimmed_query


query_rewriter = ConversationalQueryRewriter()
