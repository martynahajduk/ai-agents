from __future__ import annotations

from typing import Any, Dict, List

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile
from prompts import get_prompt


class InterviewPrepAgent(BaseAgent):
    """
    Agent 4 of 4: Interview Preparation

    Generates realistic interview questions and tailored talking points.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        memory: SharedMemory,
        trace_id: str | None = None,
    ):
        prompt = get_prompt("interview_prep_agent")
        super().__init__(
            name="interview_prep",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, job_profile: JobProfile, resume_text: str) -> Dict[str, Any]:
        must_have = [getattr(r, "name", str(r)) for r in (job_profile.must_have_requirements or [])]
        nice_to_have = [getattr(r, "name", str(r)) for r in (job_profile.nice_to_have_requirements or [])]

        facts = self.memory.get("facts_allowlist", {}) or {}

        user_prompt = f"""You are preparing a candidate for an interview.

Job title: {job_profile.title}
Company: {job_profile.company}

Must-have requirements:
{chr(10).join(f"- {req}" for req in must_have)}

Nice-to-have requirements:
{chr(10).join(f"- {req}" for req in nice_to_have)}

Allowed factual claims:
{facts}

Optimized Resume:
{resume_text}

Return STRICT JSON with two keys only:
{{
  "questions": ["..."],
  "talking_points": ["..."]
}}
"""

        interview = await self._chat_json(user_prompt, temperature=0.3, label="interview_prep", json_retries=2)

        # IMPORTANT: orchestrator expects {"result": ...}
        return {"result": interview, "trace": self.tracer.as_dict()}
