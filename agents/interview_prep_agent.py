from __future__ import annotations

from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from prompts import get_prompt  # ✅ prompt registry / versioning


class InterviewPrepAgent(BaseAgent):
    """
    Interview Prep Agent.
    Same idea: system prompt in prompts.py, user prompt dynamic here.
    """

    def __init__(self, llm, memory, trace_id: Optional[str] = None):
        prompt = get_prompt("v1.1-interview-prep")

        super().__init__(
            name="interview_prep_agent",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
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
            thought="Generate questions + talking points based on job requirements and resume facts.",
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
""".strip()

        questions: List[str] = []
        talking_points: List[str] = []

        try:
            data = await self.llm.chat_json(self.system_prompt, user_prompt, temperature=0.3)
            questions = list(data.get("questions") or [])
            talking_points = list(data.get("talking_points") or [])
        except Exception:
            raw = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.3)
            self.tracer.add_step(
                thought="JSON parsing failed, falling back to plain text parsing (better than crashing).",
                action="fallback_parse",
                observation=f"Raw length: {len(raw)}",
            )

            lines = [ln.strip("-• \t") for ln in raw.splitlines() if ln.strip()]
            mid = len(lines) // 2
            questions = lines[:mid][:12]
            talking_points = lines[mid:][:12]

        result_obj = {
            "questions": questions[:12],
            "talking_points": talking_points[:12],
        }

        self.tracer.add_step(
            thought="Interview prep generated.",
            action="finalize",
            observation=f"questions={len(result_obj['questions'])}, talking_points={len(result_obj['talking_points'])}",
        )

        try:
            self.memory.set_interview_prep(result_obj)
        except Exception:
            pass

        return {
            "result": result_obj,
            "interview_prep": result_obj,
            "trace": self.tracer.as_dict(),
        }
