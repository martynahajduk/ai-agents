from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from scoring import compute_match

from models import (
    JobProfile,
    JobRequirement,
    MatchDetail,
    MatchResult,
    OptimizedResumeOutput,
    ResumeProfile,
)


_WORD = re.compile(r"[a-zA-Z0-9+#._-]+")


def _requirement_keywords(req: JobRequirement) -> List[str]:
    name = (req.name or "").lower()
    toks = [t.lower() for t in _WORD.findall(name)]
    toks = [t for t in toks if len(t) >= 2]
    return toks[:12]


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
            start = max(0, idx - 60)
            end = min(len(resume_text), idx + 60)
            snippet = resume_text[start:end].strip()
            if snippet:
                evidence.append(snippet)
    return score, evidence


# Legacy/simple matcher kept only as reference (NOT used by the agent anymore).
def compute_match_simple(job: JobProfile, resume_text: str) -> MatchResult:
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
    for line in lines:
        up = line.upper()
        if up in {"SKILLS", "TECHNICAL SKILLS"}:
            section = "skills"
            continue
        if up in {"EDUCATION"}:
            section = "education"
            continue
        if up in {"EXPERIENCE", "PROFESSIONAL EXPERIENCE"}:
            section = "experience"
            continue

        if section == "skills":
            skills.append(line)
        elif section == "education":
            education.append(line)
        elif section == "experience":
            experiences.append(line)

    # IMPORTANT: keep raw_resume if your ResumeProfile requires it
    return ResumeProfile(
        name=name,
        headline=headline,
        skills=skills,
        education=education,
        experiences=experiences,
        raw_resume=resume_text,
    )


def _strip_json_appendix(text: str) -> str:
    """
    LLM sometimes appends junk like:
      - "Here is the rewritten resume in JSON format: { ... }"
      - ```json blocks
      - raw JSON object at the end

    We only want the resume text.
    """
    if not text:
        return text

    t = text.strip()
    lower = t.lower()

    # 1) explicit “json format” marker
    markers = [
        "here is the rewritten resume in json format",
        "rewritten resume in json format",
        "resume in json format",
        "json format:",
        "in json format:",
    ]
    for m in markers:
        idx = lower.find(m)
        if idx != -1:
            return t[:idx].rstrip()

    # 2) fenced code block
    fence_idx = lower.find("```json")
    if fence_idx != -1:
        return t[:fence_idx].rstrip()

    fence_idx2 = lower.find("```")
    if fence_idx2 != -1 and ("{" in t[fence_idx2:] or '"summary"' in lower[fence_idx2:]):
        return t[:fence_idx2].rstrip()

    # 3) raw JSON appended (line starts with "{")
    lines = t.splitlines()
    for i in range(len(lines)):
        s = lines[i].strip()
        if s.startswith("{"):
            lookahead = "\n".join(lines[i:i + 6]).lower()
            if '":' in lookahead or "summary" in lookahead or "education" in lookahead:
                cleaned = "\n".join(lines[:i]).rstrip()
                return cleaned if cleaned else t

    return t


class ResumeOptimizerAgent(BaseAgent):
    def __init__(self, llm: BaseLLMClient, memory: SharedMemory, trace_id: Optional[str] = None):
        system_prompt = (
            "You are ResumeOptimizerAgent. Rewrite the candidate resume to better match the job.\n"
            "Stay truthful: do NOT invent experience, employers, degrees, dates, or certifications.\n"
            "IMPORTANT OUTPUT RULE: return ONLY the resume text (plain text / simple markdown ok).\n"
            "Do NOT output JSON. Do NOT add intros like 'Here is the resume'.\n"
        )
        super().__init__(
            name="resume_optimizer",
            system_prompt=system_prompt,
            llm=llm,
            memory=memory,
            trace_id=trace_id,
        )

    async def run(
        self,
        job_profile: JobProfile,
        resume_text: str,
        critic_notes: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Reflection loop compatibility:
        - orchestrator may call run(..., critic_notes=[...])
        - we accept it and treat it as *optional guidance*
        - if it's None, behavior is identical to the non-reflection run
        """

        self.tracer.add_step(
            thought="Compute match score on the original resume using the shared scoring algorithm.",
            action="compute_match_before",
            observation="Computing keyword-based coverage against requirements.",
        )

        resume_profile = parse_resume(resume_text)
        self.memory.set_resume_profile(resume_profile)

        before = compute_match(job_profile=job_profile, resume_text=resume_text)
        self.memory.set_match_result("before", before)

        must = [r.name for r in job_profile.must_have_requirements]
        nice = [r.name for r in job_profile.nice_to_have_requirements]

        critic_block = ""
        if critic_notes:
            # keep it simple + non-invasive: guidance only
            critic_block = (
                "\n\nCRITIC NOTES (guidance from reviewer):\n- "
                + "\n- ".join([str(n).strip() for n in critic_notes if str(n).strip()])
                + "\n"
            )

        user_prompt = f"""
You will rewrite the resume for the job below.

JOB:
Title: {job_profile.title}
Company: {job_profile.company or ""}

Must-have requirements:
- """ + "\n- ".join(must) + """


Nice-to-have requirements:
- """ + "\n- ".join(nice) + critic_block + """

CANDIDATE RESUME:
""" + resume_text + """

Rules:
- Do NOT invent experience, employers, degrees, dates, or certifications.
- Keep it 1 page style. Prefer bullets in EXPERIENCE/PROJECTS.
- Keep strong, relevant technical stack and remove unrelated fluff.
- Preserve contact/name at top if present.
- OUTPUT FORMAT: return ONLY the resume text. No JSON. No code blocks. No extra commentary.
""".strip()

        self.tracer.add_step(
            thought="Generate an optimized resume aligned with the job requirements.",
            action="llm_chat",
            observation="Generating optimized resume text.",
        )

        optimized_resume_raw = await self.llm.chat(self.system_prompt, user_prompt, temperature=0.2)

        # --- FIX: remove appended JSON / fences / "here is ... json format" garbage ---
        optimized_resume = _strip_json_appendix(optimized_resume_raw)

        if optimized_resume != (optimized_resume_raw or "").strip():
            self.tracer.add_step(
                thought="Sanitize model output: it sometimes appends JSON which breaks scoring and downstream agents.",
                action="sanitize_output",
                observation="Detected JSON appendix and trimmed it off.",
            )

        self.tracer.add_step(
            thought="Compute match score again on the optimized resume using the same scoring algorithm.",
            action="compute_match_after",
            observation="Computing coverage after optimization.",
        )

        after = compute_match(job_profile=job_profile, resume_text=optimized_resume)
        self.memory.set_match_result("after", after)

        explanation = (
            f"Match score changed from {before.overall_score:.1f} to {after.overall_score:.1f} "
            f"({after.overall_score - before.overall_score:+.1f}). "
            f"Must-have coverage: {before.must_have_coverage:.1f} → {after.must_have_coverage:.1f}. "
            f"Nice-to-have coverage: {before.nice_to_have_coverage:.1f} → {after.nice_to_have_coverage:.1f}."
        )

        out = OptimizedResumeOutput(
            original_resume=resume_text,
            optimized_resume=optimized_resume,
            match_result_before=before,
            match_result_after=after,
            explanation=explanation,
        )

        return {"result": out, "trace": self.tracer.as_dict()}
