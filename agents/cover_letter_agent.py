from __future__ import annotations

from typing import Any, Dict, Optional

from agents.base import BaseAgent
from prompts import get_prompt  # ✅ prompt registry / versioning


class CoverLetterAgent(BaseAgent):
    """
    Cover Letter Agent.
    System prompt is versioned in prompts.py.
    User prompt stays dynamic here (job + resume context).
    """

    def __init__(self, llm, memory, trace_id: Optional[str] = None):
        prompt = get_prompt("v1.1-cover-letter")

        super().__init__(
            name="cover_letter_agent",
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
            raise ValueError("CoverLetterAgent needs resume_text (or optimized_resume_text).")

        profile = job_profile or kwargs.get("job") or kwargs.get("profile")

        self.tracer.add_step(
            thought="Write a personalized cover letter using job requirements + resume facts only.",
            action="prepare_context",
            observation=f"Have job_profile={bool(profile)}, resume_chars={len(resume)}",
        )

        user_prompt = f"""
Write a cover letter.

JOB PROFILE (can be dict or dataclass):
{profile}

RESUME TEXT:
{resume}

Rules:
- Only use facts that appear in the resume.
- Mention a few matching skills/projects that clearly map to the job.
- No markdown headings, just the letter text.
""".strip()

        letter = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.4)

        self.tracer.add_step(
            thought="Cover letter generated.",
            action="llm_chat",
            observation=f"Cover letter length: {len(letter)} chars",
        )

        try:
            self.memory.set_cover_letter(letter)
        except Exception:
            pass

        return {
            "result": letter,
            "cover_letter": letter,
            "trace": self.tracer.as_dict(),
        }
