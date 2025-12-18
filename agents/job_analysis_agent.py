# agents/job_analysis_agent.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile, JobRequirement


def _clean_md(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^[#*\s:]+", "", t)
    t = t.replace("**", "").replace("__", "")
    return t.strip()


class JobAnalysisAgent(BaseAgent):
    def __init__(self, llm: BaseLLMClient, memory: SharedMemory, trace_id: Optional[str] = None):
        system_prompt = (
            "You are JobAnalysisAgent. Extract the key requirements from a job posting. "
            "Be concise and accurate. Do not invent requirements that are not in the posting."
        )
        super().__init__(
            name="job_analysis",
            system_prompt=system_prompt,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, job_posting: str) -> Dict[str, Any]:
        self.tracer.add_step(
            thought="I need to read the posting and identify core requirements.",
            action="analyze_text",
            observation=f"Job posting length: {len(job_posting)} characters.",
        )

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

        data = await self.llm.chat_json(self.system_prompt, user_prompt, temperature=0.1)

        title = _clean_md(str(data.get("title", "")))
        company = data.get("company", None)
        company = _clean_md(company) if isinstance(company, str) else None
        seniority = data.get("seniority", None)
        seniority = _clean_md(seniority) if isinstance(seniority, str) else None

        def to_reqs(items: Any, must_have: bool) -> List[JobRequirement]:
            out: List[JobRequirement] = []
            if not isinstance(items, list):
                return out
            for it in items:
                if isinstance(it, dict):
                    name = _clean_md(str(it.get("name", "")))
                    cat = str(it.get("category", "other")).strip().lower()
                    out.append(JobRequirement(name=name, category=cat, must_have=must_have))
                else:
                    out.append(JobRequirement(name=_clean_md(str(it)), category="other", must_have=must_have))

            seen = set()
            deduped: List[JobRequirement] = []
            for r in out:
                key = (r.name.lower(), r.category, r.must_have)
                if r.name and key not in seen:
                    seen.add(key)
                    deduped.append(r)
            return deduped

        must_have = to_reqs(data.get("must_have", []), must_have=True)
        nice = to_reqs(data.get("nice_to_have", []), must_have=False)

        profile = JobProfile(
            title=title or "Unknown title",
            company=company,
            seniority=seniority,
            must_have_requirements=must_have,
            nice_to_have_requirements=nice,
            raw_posting=job_posting,
        )

        self.memory.set_job_profile(profile)

        self.tracer.add_step(
            thought="I produced a structured analysis of the job posting.",
            action="llm_chat_json",
            observation=f"Extracted {len(must_have)} must-have and {len(nice)} nice-to-have requirements.",
        )

        return {"result": profile, "trace": self.tracer.as_dict()}
