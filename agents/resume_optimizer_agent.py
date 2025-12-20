from __future__ import annotations

from typing import Any, Dict, Optional

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile, OptimizedResumeOutput, ResumeProfile
from scoring import compute_match
from prompts import get_prompt


def _strip_json_appendix(text: str) -> str:
    if not text:
        return text

    t = text.strip()
    lower = t.lower()

    # 1) Explicit "JSON format" markers
    markers = [
        "here is the rewritten resume in json format",
        "rewritten resume in json format",
        "resume in json format",
        "json format:",
    ]
    for marker in markers:
        idx = lower.find(marker)
        if idx != -1:
            return t[:idx].rstrip()

    # 2) Fenced code blocks
    fence_idx = lower.find("```json")
    if fence_idx != -1:
        return t[:fence_idx].rstrip()

    fence_idx = lower.find("```")
    if fence_idx != -1 and "{" in t[fence_idx:]:
        return t[:fence_idx].rstrip()

    # 3) Raw JSON appended (line starts with "{")
    lines = t.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("{"):
            lookahead = "\n".join(lines[i:i + 6]).lower()
            if '":' in lookahead or "summary" in lookahead:
                return "\n".join(lines[:i]).rstrip()

    return t


def parse_resume(resume_text: str) -> ResumeProfile:
    """
    Simple resume parser for structured data extraction.
    Used for memory/debugging, not required for core functionality.
    """
    lines = [l.strip() for l in resume_text.splitlines() if l.strip()]

    name = lines[0] if lines else None
    headline = lines[1] if len(lines) > 1 else None

    skills = []
    education = []
    experiences = []
    section = None

    for line in lines:
        upper = line.upper()
        if upper in {"SKILLS", "TECHNICAL SKILLS"}:
            section = "skills"
            continue
        elif upper in {"EDUCATION"}:
            section = "education"
            continue
        elif upper in {"EXPERIENCE", "PROFESSIONAL EXPERIENCE"}:
            section = "experience"
            continue

        if section == "skills":
            skills.append(line)
        elif section == "education":
            education.append(line)
        elif section == "experience":
            experiences.append(line)

    return ResumeProfile(
        name=name,
        headline=headline,
        skills=skills,
        education=education,
        experiences=experiences,
        raw_resume=resume_text,
    )


class ResumeOptimizerAgent(BaseAgent):
    """
    Agent 2 of 4: Resume Optimization

    Takes job requirements and original resume, produces optimized version
    that better highlights relevant experience while staying truthful.
    """

    def __init__(
            self,
            llm: BaseLLMClient,
            memory: SharedMemory,
            trace_id: Optional[str] = None
    ):
        prompt = get_prompt("v1.2-resume-optimizer")

        super().__init__(
            name="resume_optimizer",
            system_prompt=prompt.system,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(
            self,
            job_profile: JobProfile,
            resume_text: str,
            **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Optimize resume for the given job.

        Args:
            job_profile: Extracted job requirements
            resume_text: Original resume

        Returns:
            Dict with 'result' (OptimizedResumeOutput) and 'trace'
        """

        # Step 1: Compute baseline score
        self.tracer.add_step(
            thought="Compute match score on original resume",
            action="compute_match_before",
            observation=f"Resume length: {len(resume_text)} chars",
        )

        resume_profile = parse_resume(resume_text)
        self.memory.set_resume_profile(resume_profile)

        match_before = compute_match(
            job_profile=job_profile,
            resume_text=resume_text
        )
        self.memory.set_match_result("before", match_before)

        # Step 2: Build optimization prompt
        must_have = [r.name for r in job_profile.must_have_requirements]
        nice_to_have = [r.name for r in job_profile.nice_to_have_requirements]

        user_prompt = f"""
Rewrite the resume for this job posting.

JOB:
Title: {job_profile.title}
Company: {job_profile.company or "Not specified"}

Must-have requirements:
{chr(10).join(f"- {req}" for req in must_have)}

Nice-to-have requirements:
{chr(10).join(f"- {req}" for req in nice_to_have)}

CANDIDATE RESUME:
{resume_text}

RULES:
- Do NOT invent experience, employers, degrees, dates, or certifications
- Keep it concise (1-page style preferred)
- Use bullet points in EXPERIENCE/PROJECTS sections
- Highlight relevant technical skills, remove unrelated content
- Preserve contact info and name if present
- OUTPUT: Return ONLY the resume text (no JSON, no markdown blocks, no commentary)
""".strip()

        # Step 3: Generate optimized resume
        self.tracer.add_step(
            thought="Generate optimized resume aligned with job requirements",
            action="llm_chat",
            observation=f"Must-have: {len(must_have)}, Nice-to-have: {len(nice_to_have)}",
        )

        optimized_raw = await self.llm.chat(
            self.system_prompt,
            user_prompt,
            temperature=0.2
        )

        # Step 4: Clean output (remove JSON artifacts)
        optimized_resume = _strip_json_appendix(optimized_raw)

        if optimized_resume != optimized_raw.strip():
            self.tracer.add_step(
                thought="Sanitized output (removed JSON appendix)",
                action="sanitize_output",
                observation="Detected and removed model artifacts",
            )

        # Step 5: Compute new score
        self.tracer.add_step(
            thought="Compute match score on optimized resume",
            action="compute_match_after",
            observation=f"Optimized length: {len(optimized_resume)} chars",
        )

        match_after = compute_match(
            job_profile=job_profile,
            resume_text=optimized_resume
        )
        self.memory.set_match_result("after", match_after)

        # Step 6: Build explanation
        delta = match_after.overall_score - match_before.overall_score
        explanation = (
            f"Match score: {match_before.overall_score:.1f} → "
            f"{match_after.overall_score:.1f} ({delta:+.1f})\n"
            f"Must-have coverage: {match_before.must_have_coverage:.1f}% → "
            f"{match_after.must_have_coverage:.1f}%\n"
            f"Nice-to-have coverage: {match_before.nice_to_have_coverage:.1f}% → "
            f"{match_after.nice_to_have_coverage:.1f}%"
        )

        output = OptimizedResumeOutput(
            original_resume=resume_text,
            optimized_resume=optimized_resume,
            match_result_before=match_before,
            match_result_after=match_after,
            explanation=explanation,
        )

        return {
            "result": output,
            "trace": self.tracer.as_dict(),
        }