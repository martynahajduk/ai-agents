from __future__ import annotations

import re
from typing import Any, Dict

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile
from prompts import get_prompt


def _strip_common_preamble(text: str) -> str:
    """Remove common LLM preambles like 'Here is ...' to keep outputs clean."""
    if not text:
        return text

    t = text.strip()
    # Remove patterns like: "Here is ...\n\n"
    t = re.sub(r"\Ahere is[^\n]*\n\s*\n", "", t, flags=re.IGNORECASE)

    # Remove a single leading line like "Here is the cover letter:"
    lines = t.splitlines()
    if lines:
        first = lines[0].strip().lower()
        if first.startswith("here is") and (first.endswith(":") or first.endswith(".")):
            t = "\n".join(lines[1:]).lstrip()

    return t


class CoverLetterAgent(BaseAgent):
    """
    Agent 3 of 4: Cover Letter Generator

    Generates a professional, concise, and truthful cover letter based on:
    - The job profile (requirements)
    - The optimized resume (as text)
    - Structured resume facts stored in memory (if available)
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        memory: SharedMemory,
        trace_id: str | None = None,
    ):
        prompt = get_prompt("cover_letter_agent")
        super().__init__(
            name="cover_letter",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, job_profile: JobProfile, resume_text: str) -> Dict[str, Any]:
        """
        Generate a cover letter that:
        - Matches the job posting.
        - Emphasizes the most relevant skills/experience.
        - Does NOT invent facts (uses allowed facts constraints).
        """

        # Pull structured resume profile from memory if available
        resume_profile = self.memory.get_resume_profile() or {}

        summary = resume_profile.get("summary", "")
        experience = resume_profile.get("experience", "")
        projects = resume_profile.get("projects", "")
        education = resume_profile.get("education", "")
        languages = resume_profile.get("languages", "")
        skills = resume_profile.get("skills", "")

        allowed_facts = self.memory.get("facts_allowlist", {}) or {}

        must_have = [getattr(r, "name", str(r)) for r in (job_profile.must_have_requirements or [])]
        nice_to_have = [getattr(r, "name", str(r)) for r in (job_profile.nice_to_have_requirements or [])]

        user_prompt = f"""Write a professional cover letter for the following job.

Job title: {job_profile.title}
Company: {job_profile.company}

Must-have requirements:
{chr(10).join(f"- {req}" for req in must_have)}

Nice-to-have requirements:
{chr(10).join(f"- {req}" for req in nice_to_have)}

Candidate context (from resume parsing):
Summary:
{summary}

Relevant Experience:
{experience}

Key Projects:
{projects}

Education:
{education}

Languages:
{languages}

Technical & Soft Skills:
{skills}

Allowed factual claims (truth constraints):
{allowed_facts}

Optimized Resume:
{resume_text}

Rules:
- Do NOT invent tools, employers, degrees, dates, or achievements.
- Keep it concise (~200-300 words).
- Use a confident but not arrogant tone.
- Return only the final cover letter text (no JSON, no markdown, no preamble).
"""

        cover_letter = await self._chat(user_prompt, temperature=0.3, label="cover_letter")
        clean = _strip_common_preamble(cover_letter).strip()

        # IMPORTANT: orchestrator expects {"result": ...}
        return {"result": clean, "trace": self.tracer.as_dict()}
