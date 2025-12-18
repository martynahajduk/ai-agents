# agents/cover_letter_agent.py
from __future__ import annotations

from typing import Any, Dict, Optional

from agents.base import BaseAgent


COVER_LETTER_SYSTEM_PROMPT = """
You are the Cover Letter Agent.

Goal:
Write a personalized cover letter for the given job using ONLY the info that exists in the resume.
No hallucinating degrees, companies, years, tools, etc.

Style:
- 200–350 words
- friendly + professional
- concrete and job-relevant
- focus on matching MUST HAVEs first, then NICE TO HAVEs
- don't paste the whole resume back
"""


class CoverLetterAgent(BaseAgent):
    """
    Agent 3: Cover Letter Agent
    Writes a personalized cover letter.

    Note:
    Orchestrator calls run(job_profile=..., resume_text=...)
    so we MUST accept resume_text as a keyword argument.
    """

    def __init__(self, llm, memory):
        super().__init__(
            name="cover_letter_agent",
            system_prompt=COVER_LETTER_SYSTEM_PROMPT,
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
        # accept a few aliases just to avoid future keyword mismatch pain
        resume = resume_text or optimized_resume_text or kwargs.get("resume") or kwargs.get("cv_text")
        if not resume:
            raise ValueError("CoverLetterAgent needs resume_text (or optimized_resume_text).")

        profile = job_profile or kwargs.get("job") or kwargs.get("profile")

        self.tracer.add_step(
            thought="I should write a personalized cover letter using job requirements + resume facts only.",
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
"""

        letter = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.4)

        self.tracer.add_step(
            thought="I generated the cover letter.",
            action="llm_chat",
            observation=f"Cover letter length: {len(letter)} chars",
        )

        # store in shared memory (optional but nice)
        try:
            self.memory.set_cover_letter(letter)
        except Exception:
            # if memory implementation changes, we don't want to crash here
            pass

        return {
            "result": letter,
            "cover_letter": letter,  # extra key = safer for orchestrator variations
            "trace": self.tracer.as_dict(),
        }
