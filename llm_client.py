# llm_client.py
import os
import json
from abc import ABC, abstractmethod
from typing import Optional, Any, Dict

from ollama import AsyncClient as OllamaClient


class BaseLLMClient(ABC):
    @abstractmethod
    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        raise NotImplementedError

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """
        Best-effort JSON parsing with retries.

        Many LLMs sometimes wrap JSON in extra text/markdown.
        This method tries:
          1) direct json.loads(raw)
          2) extracting the first {...} block from the response
        """
        last_err: Optional[Exception] = None

        # Small guard to strongly encourage a pure JSON response
        json_guard = "\n\nReturn ONLY valid JSON. No markdown. No extra text."

        for _ in range(max_retries + 1):
            try:
                raw = await self.chat(system_prompt, user_prompt + json_guard, temperature=temperature)

                # 1) Try to parse the whole response as JSON
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    pass

                # 2) Try to extract the first JSON object {...} from the response
                start = raw.find("{")
                end = raw.rfind("}")
                if start != -1 and end != -1 and end > start:
                    return json.loads(raw[start : end + 1])

                raise json.JSONDecodeError("No JSON object found", raw, 0)

            except Exception as e:
                last_err = e

        raise ValueError(f"Could not parse JSON from model after {max_retries+1} attempts: {last_err}") from last_err


class OllamaLLMClient(BaseLLMClient):
    """
    Async Ollama client.

    Defaults:
      - model: env OLLAMA_MODEL or "llama3"
      - base_url: env OLLAMA_BASE_URL or "http://127.0.0.1:11434"
    """

    def __init__(self, model: str = "llama3", base_url: Optional[str] = None):
        self.model = model
        base_url = base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
        self.client = OllamaClient(host=base_url)

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        resp = await self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature},
        )
        return resp["message"]["content"]


def create_llm(
    provider: str = "ollama",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    **_ignored: Any,  # Key point: ignore extra kwargs so callers won't crash
) -> BaseLLMClient:
    """
    Factory function.
    The orchestrator can pass model/base_url, but if not provided we fall back to env defaults.
    """
    provider = (provider or "ollama").lower()

    if provider == "ollama":
        model = model or os.getenv("OLLAMA_MODEL") or "llama3"
        return OllamaLLMClient(model=model, base_url=base_url)

    raise ValueError(f"Unsupported provider: {provider}")
