from typing import Optional, Dict, Any
import json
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

        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )
        return response.text or ""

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

        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config,
        )

        raw_text = response.text or "{}"
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse LLM JSON output: {raw_text}")
            return {}


llm_service = GeminiLLMService()
