import asyncio
import json
from typing import AsyncGenerator, Dict, Any, Optional
from google import genai
from google.genai import types
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class GeminiLLMService:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model_name = model_name or settings.GEMINI_MODEL
        self._client: Optional[genai.Client] = None
        if self.api_key:
            self._client = genai.Client(api_key=self.api_key)

    def _get_client(self) -> Optional[genai.Client]:
        if self._client is None and settings.GEMINI_API_KEY:
            self.api_key = settings.GEMINI_API_KEY
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def _async_generate_content(
        self,
        client: genai.Client,
        model: str,
        contents: str,
        config: types.GenerateContentConfig,
    ):
        """Non-blocking call to Gemini content generation with safe fallback."""
        try:
            if hasattr(client, "aio") and hasattr(client.aio, "models"):
                return await client.aio.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
        except Exception as e:
            logger.debug(f"client.aio generate_content fallback triggered: {e}")

        return await asyncio.to_thread(
            client.models.generate_content,
            model=model,
            contents=contents,
            config=config,
        )

    async def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        client = self._get_client()
        if not client:
            logger.warning("GEMINI_API_KEY is not configured. Returning fallback response.")
            return "GEMINI_API_KEY is not configured. Please set GEMINI_API_KEY in your .env file to enable live AI responses."

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )

        candidate_models = [self.model_name, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-flash-latest"]
        seen_models = set()
        last_exception = None

        for m in candidate_models:
            if not m or m in seen_models:
                continue
            seen_models.add(m)
            try:
                response = await self._async_generate_content(client, m, prompt, config)
                return response.text or ""
            except Exception as e:
                last_exception = e
                logger.warning(f"Gemini generate_text failed with model {m}: {e}. Retrying with next available model...")

        logger.error(f"All candidate models failed for generate_text: {last_exception}")
        return "I encountered a temporary service availability issue while contacting the AI model. Please try again in a moment."

    async def stream_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[str, None]:
        client = self._get_client()
        if not client:
            logger.warning("GEMINI_API_KEY is not configured for streaming.")
            yield "GEMINI_API_KEY is not configured. Please set GEMINI_API_KEY in your .env file."
            return

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )

        candidate_models = [self.model_name, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-flash-latest"]
        seen_models = set()

        for m in candidate_models:
            if not m or m in seen_models:
                continue
            seen_models.add(m)
            try:
                if hasattr(client, "aio") and hasattr(client.aio, "models"):
                    stream = await client.aio.models.generate_content_stream(
                        model=m,
                        contents=prompt,
                        config=config,
                    )
                    async for chunk in stream:
                        if chunk.text:
                            yield chunk.text
                    return
                else:
                    full_text = await self.generate_text(prompt, system_instruction, temperature)
                    for word in full_text.split(" "):
                        yield word + " "
                    return
            except Exception as e:
                logger.warning(f"Gemini stream_text failed with model {m}: {e}. Trying fallback...")

        # Safe fallback
        full_text = await self.generate_text(prompt, system_instruction, temperature)
        for word in full_text.split(" "):
            yield word + " "

    async def generate_json(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        client = self._get_client()
        if not client:
            logger.warning("GEMINI_API_KEY is not configured. Returning empty structured response.")
            return {}

        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            system_instruction=system_instruction,
        )

        candidate_models = [self.model_name, "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-flash-latest"]
        seen_models = set()
        last_exception = None

        for m in candidate_models:
            if not m or m in seen_models:
                continue
            seen_models.add(m)
            try:
                response = await self._async_generate_content(client, m, prompt, config)
                raw_text = response.text or "{}"
                return json.loads(raw_text)
            except Exception as e:
                last_exception = e
                logger.warning(f"Gemini generate_json failed with model {m}: {e}. Retrying with next available model...")

        logger.error(f"All candidate models failed for generate_json: {last_exception}")
        return {}


llm_service = GeminiLLMService()
