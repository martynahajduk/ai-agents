# agents/resume_optimizer_agent.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import (
    JobProfile,
    JobRequirement,
    MatchDetail,
    MatchResult,
    OptimizedResumeOutput,
    ResumeProfile,
)


def _norm(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^a-z0-9+.#\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _tokens(text: str) -> List[str]:
    return [w for w in _norm(text).split(" ") if w]


def _requirement_keywords(req: JobRequirement) -> List[str]:
    kws = _tokens(req.name)
    kws = [k for k in kws if len(k) > 2 or k in {"c", "c#", "ai", "bi"}]
    return kws[:10]


def _match_requirement(req: JobRequirement, resume_text: str) -> Tuple[float, List[str]]:
    resume_lc = resume_text.lower()
    kws = _requirement_keywords(req)
    if not kws:
        return 0.0, []

    hits = [k for k in kws if k in resume_lc]
    score = 1.0 if hits else 0.0

    evidence = []
    if hits:
        for k in hits[:2]:
            idx = resume_lc.find(k)
            start = max(0, idx - 40)
            end = min(len(resume_text), idx + 60)
            evidence.append(resume_text[start:end].replace("\n", " ").strip())
    return score, evidence


def compute_match(job: JobProfile, resume_text: str) -> MatchResult:
    details: List[MatchDetail] = []

    def avg(scores: List[float]) -> float:
        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    must_scores: List[float] = []
    nice_scores: List[float] = []

    for req in job.must_have_requirements:
        s, ev = _match_requirement(req, resume_text)
        must_scores.append(s)
        details.append(MatchDetail(requirement=req, covered_by=ev, coverage_score=s))

    for req in job.nice_to_have_requirements:
        s, ev = _match_requirement(req, resume_text)
        nice_scores.append(s)
        details.append(MatchDetail(requirement=req, covered_by=ev, coverage_score=s))

    must_avg = avg(must_scores) * 100.0
    nice_avg = avg(nice_scores) * 100.0
    overall = (0.7 * must_avg + 0.3 * nice_avg)

    return MatchResult(
        overall_score=overall,
        must_have_coverage=must_avg,
        nice_to_have_coverage=nice_avg,
        details=details,
    )


def parse_resume(resume_text: str) -> ResumeProfile:
    lines = [l.strip() for l in resume_text.splitlines() if l.strip()]
    name = lines[0] if lines else None
    headline = lines[1] if len(lines) > 1 else None

    skills = []
    education = []
    experiences = []

    section = None
    for l in lines:
        header = l.upper()
        if header in {"TECHNICAL SKILLS", "SKILLS"}:
            section = "skills"
            continue
        if header in {"EDUCATION"}:
            section = "education"
            continue
        if header in {"PROFESSIONAL EXPERIENCE", "EXPERIENCE"}:
            section = "experience"
            continue

        if section == "skills":
            skills.append(l)
        elif section == "education":
            education.append(l)
        elif section == "experience":
            experiences.append(l)

    return ResumeProfile(
        name=name,
        headline=headline,
        skills=skills,
        experiences=experiences,
        education=education,
        raw_resume=resume_text,
    )


class ResumeOptimizerAgent(BaseAgent):
    def __init__(self, llm: BaseLLMClient, memory: SharedMemory, trace_id: Optional[str] = None):
        system_prompt = (
            "You are ResumeOptimizerAgent. Your job is to tailor a resume to match a job posting. "
            "IMPORTANT: do not invent experience, dates, employers, or degrees. "
            "You may rephrase and reorder, and you may highlight existing relevant projects/skills."
        )
        super().__init__(
            name="resume_optimizer",
            system_prompt=system_prompt,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(self, job_profile: JobProfile, resume_text: str) -> Dict[str, Any]:
        self.tracer.add_step(
            thought="I need a baseline match score for the original resume.",
            action="compute_match_before",
            observation="Computing keyword-based coverage against requirements.",
        )

        resume_profile = parse_resume(resume_text)
        self.memory.set_resume_profile(resume_profile)

        before = compute_match(job_profile, resume_text)
        self.memory.set_match_result("before", before)

        must = [r.name for r in job_profile.must_have_requirements]
        nice = [r.name for r in job_profile.nice_to_have_requirements]

        user_prompt = f"""
You will rewrite the resume for the job below.

JOB:
- Title: {job_profile.title}
- Company: {job_profile.company or "N/A"}
- Must-have: {must}
- Nice-to-have: {nice}

RULES:
- Stay truthful. Do NOT add fake employers, projects, certificates, degrees or years.
- Keep the original contact info.
- Make the Summary + Skills + Projects align with the job keywords.
- Output ONLY the optimized resume as plain text.

ORIGINAL RESUME:
{resume_text}
""".strip()

        self.tracer.add_step(
            thought="I will ask the LLM to rewrite the resume while staying truthful.",
            action="llm_chat",
            observation="Generating optimized resume text.",
        )

        optimized_resume = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.2)

        self.tracer.add_step(
            thought="Now I compute match score again on the optimized resume.",
            action="compute_match_after",
            observation="Computing coverage after optimization.",
        )

        after = compute_match(job_profile, optimized_resume)
        self.memory.set_match_result("after", after)

        explanation = (
            f"Match score changed from {before.overall_score:.1f} to {after.overall_score:.1f} "
            f"({after.overall_score - before.overall_score:+.1f}). "
            f"Must-have coverage: {before.must_have_coverage:.1f} → {after.must_have_coverage:.1f}. "
            f"Nice-to-have coverage: {before.nice_to_have_coverage:.1f} → {after.nice_to_have_coverage:.1f}."
        )

        output = OptimizedResumeOutput(
            original_resume=resume_text,
            optimized_resume=optimized_resume,
            match_result_before=before,
            match_result_after=after,
            explanation=explanation,
        )

        self.memory.set_optimized_resume_output(output)

        return {"result": output, "trace": self.tracer.as_dict()}
