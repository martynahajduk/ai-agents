# agents/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from llm_client import BaseLLMClient
from memory import SharedMemory
from tracing import AgentTracer


class BaseAgent(ABC):
    """
    Base class for all agents.
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        llm: BaseLLMClient,
        memory: SharedMemory,
        trace_id: Optional[str] = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm
        self.memory = memory
        self.tracer = AgentTracer(agent_name=name, trace_id=trace_id)

    @abstractmethod
    async def run(self, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError
