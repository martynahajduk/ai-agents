from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from prompts import get_prompt


class MatchCriticAgent(BaseAgent):
    """
    Match Critic Agent

    Purpose:
    - Look at missing requirements after optimization
    - Suggest *truthful* resume edits (only things supported by ORIGINAL resume)

    Think of it as the "quality guard":
    it helps when the resume got prettier but match score dropped.
    """

    def __init__(self, llm, memory, trace_id: Optional[str] = None):
        prompt = get_prompt("v1.1-match-critic")
        super().__init__(
            name="match_critic",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, **kwargs) -> Dict[str, Any]:
        job_profile = kwargs.get("job_profile")
        optimized_resume = kwargs.get("optimized_resume")
        missing_must = kwargs.get("missing_must_have") or []
        missing_nice = kwargs.get("missing_nice_to_have") or []
        original_resume = kwargs.get("original_resume")

        if job_profile is None:
            raise ValueError("MatchCriticAgent requires job_profile.")
        if optimized_resume is None:
            raise ValueError("MatchCriticAgent requires optimized_resume.")
        if original_resume is None:
            raise ValueError("MatchCriticAgent requires original_resume.")

        user_prompt = f"""You are a strict reviewer.

Return STRICT JSON only:
{{
  "critic_notes": ["string", "..."]
}}

Rules:
- Only propose changes that stay truthful to the ORIGINAL resume.
- If something is missing but NOT in the original resume, do NOT suggest adding it as a claim.
- Focus on making sure important existing skills are explicitly stated.

JOB REQUIREMENTS (missing):
Must-have missing:
- """ + "\n- ".join(map(str, missing_must)) + """

Nice-to-have missing:
- """ + "\n- ".join(map(str, missing_nice)) + f"""

ORIGINAL RESUME (truth source):
{original_resume}

CURRENT OPTIMIZED RESUME:
{optimized_resume}
""".strip()

        data = await self.llm.chat_json(self.system_prompt, user_prompt, temperature=0.0)
        notes = data.get("critic_notes", [])
        if not isinstance(notes, list):
            notes = []

        self.tracer.add_step(
            thought="Reviewed missing requirements and proposed truthful fixes.",
            action="llm_chat_json",
            observation=f"critic_notes={len(notes)}",
        )

        return {"result": {"critic_notes": notes}, "trace": self.tracer.as_dict()}
