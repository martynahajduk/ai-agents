# agents/interview_prep_agent.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.base import BaseAgent


INTERVIEW_PREP_SYSTEM_PROMPT = """
You are the Interview Prep Agent.

Goal:
Generate interview preparation materials for the job + candidate.

Output:
- 8–12 likely interview questions (strings)
- 8–12 talking points (strings)

Rules:
- Use only resume facts (no inventing experience).
- Questions should map to MUST HAVEs and job responsibilities.
- Talking points should be actionable: "what to say" + "what example to use".
"""


class InterviewPrepAgent(BaseAgent):
    """
    Agent 4: Interview Prep Agent
    Generates likely interview questions + talking points.

    Orchestrator calls run(job_profile=..., resume_text=...)
    so we accept resume_text keyword.
    """

    def __init__(self, llm, memory):
        super().__init__(
            name="interview_prep_agent",
            system_prompt=INTERVIEW_PREP_SYSTEM_PROMPT,
            llm=llm,
            memory=memory,
        )

    async def run(
        self,
        job_profile: Any = None,
        resume_text: Optional[str] = None,
        optimized_resume_text: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        resume = resume_text or optimized_resume_text or kwargs.get("resume") or kwargs.get("cv_text")
        if not resume:
            raise ValueError("InterviewPrepAgent needs resume_text (or optimized_resume_text).")

        profile = job_profile or kwargs.get("job") or kwargs.get("profile")

        self.tracer.add_step(
            thought="I should generate questions + talking points based on job requirements and resume.",
            action="prepare_context",
            observation=f"Have job_profile={bool(profile)}, resume_chars={len(resume)}",
        )

        user_prompt = f"""
Create interview prep.

JOB PROFILE:
{profile}

RESUME TEXT:
{resume}

Return ONLY valid JSON (no markdown, no extra text):
{{
  "questions": ["..."],
  "talking_points": ["..."]
}}

Rules for JSON strings:
- Each item must be a single line (no newline characters inside strings).
- Keep each item under ~160 characters.
"""

        # First try JSON mode (nice + structured)
        questions: List[str] = []
        talking_points: List[str] = []

        try:
            data = await self.llm.chat_json(self.system_prompt, user_prompt, temperature=0.3)
            questions = list(data.get("questions") or [])
            talking_points = list(data.get("talking_points") or [])
        except Exception:
            # fallback: plain text parsing (so we don't die if JSON is a bit messy)
            raw = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.3)
            self.tracer.add_step(
                thought="JSON parsing failed, so I'm falling back to plain text parsing.",
                action="fallback_parse",
                observation=f"Raw length: {len(raw)}",
            )

            # super simple fallback: split lines and collect bullets
            lines = [ln.strip("-• \t") for ln in raw.splitlines() if ln.strip()]
            # naive heuristic: first half questions, second half talking points
            mid = len(lines) // 2
            questions = lines[:mid][:12]
            talking_points = lines[mid:][:12]

        result_obj = {
            "questions": questions[:12],
            "talking_points": talking_points[:12],
        }

        self.tracer.add_step(
            thought="I generated interview prep materials.",
            action="finalize",
            observation=f"questions={len(result_obj['questions'])}, talking_points={len(result_obj['talking_points'])}",
        )

        try:
            self.memory.set_interview_prep(result_obj)
        except Exception:
            pass

        return {
            "result": result_obj,
            "interview_prep": result_obj,  # extra key for safety
            "trace": self.tracer.as_dict(),
        }
