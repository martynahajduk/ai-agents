from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar

from llm_client import BaseLLMClient
from memory import SharedMemory
from tracing import AgentTracer

T = TypeVar("T")


class BaseAgent(ABC):
    """
    Base class for all agents.

    Improvements vs baseline:
    - Centralized retry + timeout logic for LLM calls
    - Small helpers for text and JSON LLM calls
    - Preserves the existing public API: subclasses still implement run(...)
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        llm: BaseLLMClient,
        memory: SharedMemory,
        trace_id: Optional[str] = None,
        *,
        max_retries: int = 2,
        timeout_s: float = 10000.0,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm
        self.memory = memory
        self.tracer = AgentTracer(agent_name=name, trace_id=trace_id)

        self.max_retries = max_retries
        self.timeout_s = timeout_s

    @abstractmethod
    async def run(self, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError

    async def _with_retry(self, fn: Callable[[], Awaitable[T]], *, label: str) -> T:
        """
        Run an async function with retry + timeout.

        Why TypeVar("T")?
        - If fn returns str, this returns str; if fn returns dict, this returns dict.
        - Improves type-checking and IDE autocompletion.
        """
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                return await asyncio.wait_for(fn(), timeout=self.timeout_s)
            except Exception as e:
                last_err = e

                # Exponential-ish backoff with small jitter
                if attempt < self.max_retries:
                    sleep_s = 0.4 * (2**attempt) + random.random() * 0.2
                    self.tracer.add_step(
                        thought="LLM call failed, retrying with backoff",
                        action=f"retry:{label}",
                        observation=f"attempt={attempt+1}/{self.max_retries}, error={type(e).__name__}: {e}",
                    )
                    await asyncio.sleep(sleep_s)

        # Final failure
        self.tracer.add_step(
            thought="LLM call failed after retries",
            action=f"fail:{label}",
            observation=f"error={type(last_err).__name__}: {last_err}",
        )
        raise last_err  # type: ignore[misc]

    async def _chat(self, user_prompt: str, *, temperature: float = 0.2, label: str = "chat") -> str:
        """Convenience wrapper for LLM chat() with retry/timeout."""
        return await self._with_retry(
            lambda: self.llm.chat(self.system_prompt, user_prompt, temperature=temperature),
            label=label,
        )

    async def _chat_json(
        self,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        label: str = "chat_json",
        json_retries: int = 2,
    ) -> Dict[str, Any]:
        """Convenience wrapper for LLM chat_json() with retry/timeout."""
        return await self._with_retry(
            lambda: self.llm.chat_json(self.system_prompt, user_prompt, temperature=temperature, max_retries=json_retries),
            label=label,
        )
