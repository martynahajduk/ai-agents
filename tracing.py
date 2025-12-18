# tracing.py
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import time
import uuid


@dataclass
class TraceStep:
    """
    One small step in the agent trace.
    Keeping it super simple: thought/action/observation + timestamp.
    """
    step_id: str
    step_number: int
    thought: str
    action: str
    observation: str
    timestamp: float


class AgentTracer:
    """
    Execution trace for an agent.

    IMPORTANT:
    Your BaseAgent calls: AgentTracer(agent_name=..., trace_id=...)
    So we must support those kwargs, otherwise everything explodes.

    Also: some code calls as_dict(), some calls get_full_trace().
    So we support both (aliases).
    """

    def __init__(self, agent_name: Optional[str] = None, trace_id: Optional[str] = None):
        self.agent_name = agent_name or "agent"
        self.trace_id = trace_id or str(uuid.uuid4())
        self.steps: List[TraceStep] = []

    def add_step(self, thought: str, action: str, observation: str) -> TraceStep:
        step = TraceStep(
            step_id=str(uuid.uuid4()),
            step_number=len(self.steps) + 1,
            thought=thought,
            action=action,
            observation=observation,
            timestamp=time.time(),
        )
        self.steps.append(step)
        return step

    def get_full_trace(self) -> Dict[str, Any]:
        return {
            "agent": self.agent_name,
            "trace_id": self.trace_id,
            "total_steps": len(self.steps),
            "steps": [asdict(s) for s in self.steps],
        }

    def as_dict(self) -> Dict[str, Any]:
        # Some agents call tracer.as_dict() so yeah, we keep it.
        return self.get_full_trace()

    def to_dict(self) -> Dict[str, Any]:
        # Another common name, just in case.
        return self.get_full_trace()
