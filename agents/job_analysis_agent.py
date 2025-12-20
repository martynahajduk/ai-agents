from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field, field_validator

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile, JobRequirement
from prompts import get_prompt  # ✅ prompt registry / versioning


Category = Literal["hard_skill", "soft_skill", "experience", "education", "other"]


class RequirementPayload(BaseModel):
    """Schema for a single requirement item returned by the LLM."""

    name: str = Field(default="", min_length=1)
    category: Category = "other"

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, v: Any) -> str:
        """Be robust to minor LLM drift (e.g. 'Hard_Skill', 'skills', etc.)."""
        if not isinstance(v, str):
            return "other"
        v = v.strip().lower()
        allowed = {"hard_skill", "soft_skill", "experience", "education", "other"}
        return v if v in allowed else "other"

    @field_validator("name", mode="before")
    @classmethod
    def normalize_name(cls, v: Any) -> str:
        return str(v or "").strip()


class JobAnalysisPayload(BaseModel):
    """Schema for the structured job profile returned by the LLM."""

    title: str = ""
    company: Optional[str] = None
    seniority: Optional[str] = None
    must_have: List[RequirementPayload] = Field(default_factory=list)
    nice_to_have: List[RequirementPayload] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, v: Any) -> str:
        return str(v or "").strip()


def _clean_md(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^[#*\s:]+", "", t)
    t = t.replace("**", "").replace("__", "")
    return t.strip()


class JobAnalysisAgent(BaseAgent):
    def __init__(self, llm: BaseLLMClient, memory: SharedMemory, trace_id: Optional[str] = None):
        # ✅ system prompt comes from prompts.py (versioned)
        prompt = get_prompt("v1.1-job-analysis")

        super().__init__(
            name="job_analysis",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, job_posting: str) -> Dict[str, Any]:
        self.tracer.add_step(
            thought="Read the posting and extract core requirements.",
            action="analyze_text",
            observation=f"Job posting length: {len(job_posting)} characters.",
        )

        # This is dynamic context, so it stays here (not in prompts.py).
        user_prompt = f"""
Parse the following job posting and return JSON with this schema:

{{
  "title": "...",
  "company": "... or null",
  "seniority": "... or null",
  "must_have": [{{"name":"...", "category":"hard_skill|soft_skill|experience|education|other"}}],
  "nice_to_have": [{{"name":"...", "category":"hard_skill|soft_skill|experience|education|other"}}]
}}

Rules:
- Requirements should be short phrases (one per list item)
- Company and seniority should be null if not explicitly stated
- Put the most important things into must_have

JOB POSTING:
{job_posting}
""".strip()

        data = await self._chat_json(user_prompt, temperature=0.1, label="job_analysis")

        # --- Schema validation + one repair attempt ---
        try:
            payload = JobAnalysisPayload.model_validate(data)
        except Exception as e:
            self.tracer.add_step(
                thought="LLM output did not match schema; requesting a repair.",
                action="schema_repair",
                observation=f"{type(e).__name__}: {e}",
            )

            repair_prompt = f"""
You returned JSON that does not match the required schema.
Fix it and return ONLY valid JSON.

Original JSON:
{data}
""".strip()

            repaired = await self._chat_json(repair_prompt, temperature=0.0, label="job_analysis_repair")
            payload = JobAnalysisPayload.model_validate(repaired)

        title = _clean_md(payload.title) or "Unknown title"
        company = _clean_md(payload.company) if isinstance(payload.company, str) else None
        seniority = _clean_md(payload.seniority) if isinstance(payload.seniority, str) else None

        def to_reqs(items: Any, must_have: bool) -> List[JobRequirement]:
            reqs: List[JobRequirement] = []
            if not isinstance(items, list):
                return reqs

            for it in items:
                if not isinstance(it, dict):
                    continue

                name = _clean_md(str(it.get("name", "")))
                if not name:
                    continue

                category = str(it.get("category", "other")).strip().lower()
                if category not in {"hard_skill", "soft_skill", "experience", "education", "other"}:
                    category = "other"

                reqs.append(JobRequirement(name=name, category=category, must_have=must_have))
            return reqs

        must_have = to_reqs([r.model_dump() for r in payload.must_have], must_have=True)
        nice = to_reqs([r.model_dump() for r in payload.nice_to_have], must_have=False)

        profile = JobProfile(
            title=title,
            company=company,
            seniority=seniority,
            must_have_requirements=must_have,
            nice_to_have_requirements=nice,
        )

        self.memory.set_job_profile(profile)

        self.tracer.add_step(
            thought="Structured job profile extracted.",
            action="llm_chat_json",
            observation=f"Extracted {len(must_have)} must-have and {len(nice)} nice-to-have requirements.",
        )

        return {"result": profile, "trace": self.tracer.as_dict()}
