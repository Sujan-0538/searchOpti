"""
LLM Service abstraction.
Provides OpenRouterLLM (production) and PlaceholderLLM (testing fallback).
"""
from abc import ABC, abstractmethod
import json
import logging
from openai import OpenAI
from config import OPENROUTER_API_KEY, OPENROUTER_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS

logger = logging.getLogger(__name__)


class LLMService(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        pass


class OpenRouterLLM(LLMService):
    """
    Production LLM using OpenRouter's OpenAI-compatible API.
    """

    def __init__(self, model: str = OPENROUTER_MODEL, api_key: str = None):
        self.model = model
        self.api_key = api_key or OPENROUTER_API_KEY

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found. Set it in .env or pass directly."
            )

        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
        )

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            content = response.choices[0].message.content
            tokens = response.usage.total_tokens if response.usage else "N/A"
            logger.info("[OpenRouterLLM] Model: %s | Tokens: %s", self.model, tokens)
            return content
        except Exception as e:
            logger.error("[OpenRouterLLM] Error: %s", e)
            raise


class PlaceholderLLM(LLMService):
    """Fallback for testing without an API key."""

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        logger.info("[PlaceholderLLM] Prompt: %s...", prompt[:80])
        if "sub_queries" in system_prompt.lower() or "decompose" in system_prompt.lower():
            return json.dumps({"sub_queries": [prompt]})
        elif "synthesize" in system_prompt.lower():
            return "Based on the retrieved documents, here is the answer..."
        elif "verify" in system_prompt.lower() or "grounded" in system_prompt.lower():
            return json.dumps({"is_grounded": True, "explanation": "Matches source."})
        return "Placeholder response."
