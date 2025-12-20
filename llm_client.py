# llm_client.py
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from ollama import AsyncClient as OllamaAsyncClient

load_dotenv()

_JSON_BLOCK = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_candidate(raw: str) -> str:
    """
    Extract JSON from:
    - raw JSON
    - ```json ... ```
    - text that contains a JSON object somewhere inside
    """
    raw = (raw or "").strip()

    m = _JSON_BLOCK.search(raw)
    if m:
        return m.group(1).strip()

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1].strip()

    return raw


def _escape_control_chars_inside_strings(s: str) -> str:
    """
    Fix common "almost JSON" issue:
    model returns JSON where string values contain literal newlines/tabs.
    json.loads then fails with 'Invalid control character'.

    We escape control chars only when inside a JSON string literal.
    """
    out: list[str] = []
    in_string = False
    escape = False

    for ch in s:
        if escape:
            out.append(ch)
            escape = False
            continue

        if ch == "\\":
            out.append(ch)
            escape = True
            continue

        if ch == '"':
            out.append(ch)
            in_string = not in_string
            continue

        if in_string:
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue

        out.append(ch)

    return "".join(out)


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
        """
        last_err: Optional[Exception] = None

        json_guard = "\n\nReturn ONLY valid JSON. No markdown. No extra text."

        for _ in range(max_retries + 1):
            try:
                raw = await self.chat(system_prompt, user_prompt + json_guard, temperature=temperature)
                candidate = _escape_control_chars_inside_strings(_extract_json_candidate(raw))
                return json.loads(candidate)
            except Exception as e:
                last_err = e

        raise ValueError(f"Could not parse JSON from model after {max_retries+1} attempts: {last_err}") from last_err


class OllamaLLMClient(BaseLLMClient):
    """
    Async Ollama client using the official ollama Python package.

    Env support:
      - OLLAMA_HOST (your .env uses this)
      - OLLAMA_MODEL
    """

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None):
        self.model = model or os.getenv("OLLAMA_MODEL") or "llama3"
        # Accept both names just in case (you currently use OLLAMA_HOST)
        host = host or os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
        self.client = OllamaAsyncClient(host=host)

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
    provider: Optional[str] = None,
    model: Optional[str] = None,
    host: Optional[str] = None,
    **_ignored: Any,
) -> BaseLLMClient:
    """
    Factory function.
    Your .env:
      LLM_PROVIDER=ollama
      OLLAMA_HOST=http://localhost:11434
      OLLAMA_MODEL=llama3
    """
    provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").strip().lower()

    if provider != "ollama":
        raise ValueError(f"Unsupported provider: {provider}. This project is configured for Ollama only.")

    return OllamaLLMClient(model=model, host=host)
