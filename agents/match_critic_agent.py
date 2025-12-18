from __future__ import annotations

from typing import Any, Dict, List

from agents.base import BaseAgent
from prompts import get_prompt


class MatchCriticAgent(BaseAgent):
    """
    Match Critic Agent

    Purpose:
    - Look at missing requirements after optimization
    - Suggest *truthful* resume edits (e.g., "mention Power BI in skills" if it's already true)

    This agent exists to prevent the classic issue:
    "optimizer rewrote resume nicely but removed keywords -> match score drops".
    """

    def __init__(self, llm, memory, trace_id: str):
        prompt = get_prompt("v1.1-match-critic")
        super().__init__(
            name="match_critic",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, **kwargs) -> Dict[str, Any]:
        job_profile = kwargs["job_profile"]
        optimized_resume = kwargs["optimized_resume"]
        missing_must = kwargs["missing_must_have"]
        missing_nice = kwargs["missing_nice_to_have"]
        original_resume = kwargs["original_resume"]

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
- """ + "\n- ".join(missing_must) + """

Nice-to-have missing:
- """ + "\n- ".join(missing_nice) + f"""

ORIGINAL RESUME (truth source):
{original_resume}

CURRENT OPTIMIZED RESUME:
{optimized_resume}
"""

        data = await self.llm.chat_json(self.system_prompt, user_prompt, temperature=0.0)
        notes = data.get("critic_notes", [])
        if not isinstance(notes, list):
            notes = []

        self.tracer.add_step(
            thought="I reviewed missing requirements and proposed truthful fixes.",
            action="llm_chat_json",
            observation=f"critic_notes={len(notes)}",
        )

        return {"result": {"critic_notes": notes}, "trace": self.tracer.as_dict()}
