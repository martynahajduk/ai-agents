from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent
from llm_client import BaseLLMClient
from memory import SharedMemory
from models import JobProfile, OptimizedResumeOutput, ResumeProfile
from scoring import compute_match
from prompts import get_prompt


def _strip_json_appendix(text: str) -> str:
    """
    Some models accidentally append JSON-like blocks or explanations.
    This keeps your pipeline stable even if the model leaks formatting.
    """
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
    for m in markers:
        idx = lower.find(m)
        if idx != -1:
            return t[:idx].strip()

    # 2) If the model starts dumping a JSON object at the end, drop it.
    json_start = lower.rfind("\n{")
    if json_start != -1 and (len(t) - json_start) < 8000:
        # Heuristic: if trailing block looks JSON-ish, drop it
        tail = t[json_start:].strip()
        if tail.count("{") >= 1 and tail.count("}") >= 1 and ":" in tail:
            return t[:json_start].strip()

    return t


def _strip_common_preamble(text: str) -> str:
    """Remove common LLM preambles like 'Here is ...' to keep outputs clean."""
    if not text:
        return text

    t = text.strip()

    # Remove a single leading line like "Here is the rewritten resume:" / "Here is a cover letter:"
    lines = t.splitlines()
    if lines:
        first = lines[0].strip().lower()
        if first.startswith("here is") and (first.endswith(":") or first.endswith(".")):
            t = "\n".join(lines[1:]).lstrip()

    # Also handle "Here is ...\n\n<content>" patterns
    t = re.sub(r"\Ahere is[^\n]*\n\s*\n", "", t, flags=re.IGNORECASE)

    return t


def _normalize_bullets(lines: List[str]) -> List[str]:
    """Normalize bullet formatting to a clean ATS-friendly style."""
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        # Keep existing bullets but normalize common variants
        s = re.sub(r"^[•\-\–\—]\s*", "- ", s)
        out.append(s)
    return out


def _extract_resume_sections(resume_text: str) -> Dict[str, List[str]]:
    """
    Extract sections using common CV headings.
    This is heuristic-based and NOT tailored to any specific CV layout.
    """
    sections: Dict[str, List[str]] = {}
    current = "other"
    sections[current] = []

    heading_map = {
        "summary": {"summary", "profile", "about"},
        "experience": {"experience", "work experience", "employment"},
        "projects": {"projects", "project experience"},
        "education": {"education", "studies"},
        "skills": {"skills", "technical skills", "technologies"},
        "languages": {"languages"},
        "certifications": {"certifications", "certificates"},
    }

    def _match_heading(line: str) -> Optional[str]:
        cleaned = re.sub(r"[:\-]+$", "", line.strip().lower())
        for key, aliases in heading_map.items():
            if cleaned in aliases:
                return key
        return None

    for raw in resume_text.splitlines():
        line = raw.strip()
        if not line:
            continue

        # Heading detection: line is short, mostly letters, no bullet
        if len(line) <= 40 and not re.match(r"^[•\-\–\—]", line):
            h = _match_heading(line)
            if h:
                current = h
                sections.setdefault(current, [])
                continue

        sections.setdefault(current, []).append(raw)

    # Normalize bullets per section
    for k, v in list(sections.items()):
        sections[k] = _normalize_bullets(v)

    return sections


def _find_missing_requirement_terms(
    job_profile: "JobProfile",
    original_resume: str,
    optimized_resume: str,
    *,
    limit: int = 25,
) -> List[str]:
    """Return requirement terms that existed in the original resume but got dropped during rewriting."""
    req_lines: List[str] = []
    for r in (job_profile.must_have_requirements or []):
        req_lines.append(getattr(r, "name", str(r)))
    for r in (job_profile.nice_to_have_requirements or []):
        req_lines.append(getattr(r, "name", str(r)))

    req_text = "\n".join(req_lines)
    if not req_text.strip():
        return []

    # Tokenize requirement text into candidate terms (keeps tools like PowerBI, SQL, Airflow, dbt, GCP, etc.)
    candidates = re.findall(r"[A-Za-z][A-Za-z0-9+.#-]{2,}", req_text)

    # Minimal stopword filter to avoid junk terms.
    stop = {
        "and", "or", "with", "for", "the", "a", "an", "to", "of", "in", "on", "at", "as",
        "experience", "years", "strong", "hands", "ability", "working", "proficiency",
        "knowledge", "familiarity", "tools", "tool", "similar", "large", "scale", "datasets",
    }

    orig_low = original_resume.lower()
    opt_low = optimized_resume.lower()

    missing: List[str] = []
    seen_low: set[str] = set()

    for term in candidates:
        low = term.lower()
        if low in stop:
            continue
        if low in seen_low:
            continue
        if low in orig_low and low not in opt_low:
            missing.append(term)
            seen_low.add(low)
        if len(missing) >= limit:
            break

    return missing


class ResumeOptimizerAgent(BaseAgent):
    """
    Agent 2 of 4: Resume Optimizer

    - Extracts "allowed facts" (anti-hallucination guardrail)
    - Rewrites resume to better match job requirements
    - Runs a reflection check for invented claims (single repair pass)
    - Adds a regression guard so the ATS score does not drop after rewriting
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        memory: SharedMemory,
        trace_id: str | None = None,
    ):
        prompt = get_prompt("resume_optimizer_agent")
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

        Returns:
            {"result": OptimizedResumeOutput, "trace": ... , "match_before": ..., "match_after": ...}
        """

        # Keep richer structure in memory (without changing dataclasses)
        try:
            self.memory._store["resume_sections"] = _extract_resume_sections(resume_text)  # type: ignore[attr-defined]
        except Exception:
            pass

        # Step 1: Compute baseline score
        self.tracer.add_step(
            thought="Compute baseline match score on original resume",
            action="compute_match_before",
            observation=f"Original length: {len(resume_text)} chars",
        )
        match_before = compute_match(job_profile=job_profile, resume_text=resume_text)
        self.memory.set_match_result("before", match_before)

        # Step 2: Extract facts allowlist (truth constraints)
        self.tracer.add_step(
            thought="Extract a structured allowlist of factual claims from the original resume",
            action="extract_facts_allowlist",
            observation="Use LLM JSON extraction + store in shared memory",
        )
        facts = await self._extract_facts_allowlist(resume_text)
        self.memory.set("facts_allowlist", facts)

        must_have = [getattr(r, "name", str(r)) for r in (job_profile.must_have_requirements or [])]
        nice_to_have = [getattr(r, "name", str(r)) for r in (job_profile.nice_to_have_requirements or [])]

        user_prompt = f"""Rewrite the resume to better match the job requirements, while staying strictly truthful.

Job must-have requirements:
{chr(10).join(f"- {r}" for r in must_have)}

Job nice-to-have requirements:
{chr(10).join(f"- {r}" for r in nice_to_have)}

Allowed factual claims (truth constraints):
{facts}

Rules:
- Do NOT invent employers, degrees, tools, dates, titles, metrics, achievements.
- Do NOT remove existing relevant skills/tools from the original resume; you may reorder and rephrase.
- Keep ATS-friendly structure (Summary, Experience, Projects, Education, Skills, Languages).

Original resume:
\"\"\"{resume_text}\"\"\"

Return the rewritten resume as plain text (no JSON).
"""

        self.tracer.add_step(
            thought="Call LLM to rewrite resume under truthfulness constraints",
            action="llm_rewrite_resume",
            observation=f"Prompt built with {len(must_have)} must-have + {len(nice_to_have)} nice-to-have items",
        )

        optimized_raw = await self._chat(user_prompt, temperature=0.2, label="rewrite_resume")
        optimized_resume = _strip_common_preamble(_strip_json_appendix(optimized_raw)).strip()

        # Step 3: Reflection - truthfulness check
        self.tracer.add_step(
            thought="Run reflection step to detect invented claims",
            action="truthfulness_check",
            observation="Audit optimized resume vs extracted facts allowlist",
        )
        check = await self._truthfulness_check(optimized_resume, facts)
        has_violations = bool(check.get("has_violations"))
        violations = check.get("violations") or []

        # Step 4: If violations found, do a single repair pass
        if has_violations and isinstance(violations, list) and violations:
            self.tracer.add_step(
                thought="Violations detected, repairing resume once",
                action="repair_resume",
                observation=f"Violations: {violations[:3]}{'...' if len(violations) > 3 else ''}",
            )
            repaired = await self._repair_resume(optimized_resume, facts, violations)
            optimized_resume = _strip_common_preamble(_strip_json_appendix(repaired)).strip()

        # Step 5: Compute match score after optimization
        self.tracer.add_step(
            thought="Compute match score after optimization",
            action="compute_match_after",
            observation=f"Optimized length: {len(optimized_resume)} chars",
        )

        match_after = compute_match(job_profile=job_profile, resume_text=optimized_resume)
        self.memory.set_match_result("after", match_after)

        # Step 5b: Regression guard - never make the resume objectively less aligned.
        # If the score drops, try one constrained repair pass that only re-introduces
        # requirement terms that were present in the ORIGINAL resume (so we stay truthful).
        if match_after.overall_score + 1e-6 < match_before.overall_score:
            missing_terms = _find_missing_requirement_terms(job_profile, resume_text, optimized_resume, limit=25)
            if missing_terms:
                self.tracer.add_step(
                    thought="Match score dropped; restore dropped requirement keywords found in the original resume",
                    action="coverage_repair",
                    observation=f"Missing terms to restore: {', '.join(missing_terms[:10])}"
                                + ("..." if len(missing_terms) > 10 else ""),
                )
                optimized_resume = await self._coverage_repair(
                    job_profile=job_profile,
                    original_resume=resume_text,
                    current_resume=optimized_resume,
                    required_terms=missing_terms,
                    allowed_facts=facts,
                )
                match_after = compute_match(job_profile=job_profile, resume_text=optimized_resume)
                self.memory.set_match_result("after", match_after)

        # Step 6: Build explanation
        delta = match_after.overall_score - match_before.overall_score
        explanation = (
            "Resume optimized to better match job requirements while remaining truthful.\n"
            f"Score before: {match_before.overall_score:.2f}\n"
            f"Score after: {match_after.overall_score:.2f}\n"
            f"Delta: {delta:+.2f}"
        )

        result = OptimizedResumeOutput(
            optimized_resume=optimized_resume,
            explanation=explanation,
        )

        # IMPORTANT: orchestrator expects {"result": ...}
        return {
            "result": result,
            "trace": self.tracer.as_dict(),
            "match_before": match_before,
            "match_after": match_after,
        }

    async def _coverage_repair(
        self,
        *,
        job_profile: JobProfile,
        original_resume: str,
        current_resume: str,
        required_terms: List[str],
        allowed_facts: Dict[str, Any],
    ) -> str:
        """One-pass repair that restores dropped, job-relevant keywords without inventing new facts."""

        must_have = [getattr(r, "name", str(r)) for r in (job_profile.must_have_requirements or [])]
        nice_to_have = [getattr(r, "name", str(r)) for r in (job_profile.nice_to_have_requirements or [])]

        terms = "\n".join(f"- {t}" for t in required_terms)
        facts = json.dumps(allowed_facts, indent=2, ensure_ascii=False)

        user_prompt = f"""You are repairing a resume for keyword coverage.

Goal:
- Improve alignment with the job posting by restoring KEY TERMS that were present in the ORIGINAL resume but got removed.
- Do NOT add new skills/tools/experience that are not supported by the allowed facts.
- Do NOT change the person's identity, dates, employers, degrees, titles, or achievements.
- Keep the resume readable and ATS-friendly.

Job must-have requirements:
{chr(10).join(f"- {r}" for r in must_have)}

Job nice-to-have requirements:
{chr(10).join(f"- {r}" for r in nice_to_have)}

Required terms to restore (must appear somewhere in the resume, if still truthful):
{terms}

Allowed factual claims (truth constraints):
{facts}

ORIGINAL resume (ground truth):
\"\"\"{original_resume}\"\"\"

CURRENT optimized resume (needs repair):
\"\"\"{current_resume}\"\"\"

Return the repaired resume as plain text (no JSON, no markdown, no preamble).
"""

        repaired_raw = await self._chat(user_prompt, temperature=0.2, label="coverage_repair_llm")
        return _strip_common_preamble(_strip_json_appendix(repaired_raw)).strip()

    async def _extract_facts_allowlist(self, resume_text: str) -> Dict[str, Any]:
        """
        Extract allowlisted facts from resume as JSON.
        Stored in memory and used to prevent hallucinations.
        """
        user_prompt = f"""Extract a factual allowlist from this resume.

Return STRICT JSON with keys:
- "identity": {{...}}
- "education": [...]
- "experience": [...]
- "projects": [...]
- "skills": [...]
- "tools": [...]
- "languages": [...]
- "certifications": [...]
- "other": [...]

Resume:
\"\"\"{resume_text}\"\"\"
"""
        data = await self._chat_json(user_prompt, temperature=0.1, label="extract_facts", json_retries=2)
        return data if isinstance(data, dict) else {"other": [str(data)]}

    async def _truthfulness_check(self, optimized_resume: str, facts: Dict[str, Any]) -> Dict[str, Any]:
        """Ask the model to detect claims that are not supported by the allowlist."""
        user_prompt = f"""Check the optimized resume for claims that are NOT supported by the allowed facts.

Allowed facts:
{facts}

Optimized resume:
\"\"\"{optimized_resume}\"\"\"

Return STRICT JSON:
{{
  "has_violations": true/false,
  "violations": ["..."]
}}
"""
        data = await self._chat_json(user_prompt, temperature=0.0, label="truthfulness_check", json_retries=2)
        return data if isinstance(data, dict) else {"has_violations": False, "violations": []}

    async def _repair_resume(self, optimized_resume: str, facts: Dict[str, Any], violations: List[str]) -> str:
        """
        Repair step: remove/rewrite violating claims while keeping improvements.
        """
        user_prompt = f"""Repair the resume by removing or rephrasing the violating claims.

Violations:
{violations}

Allowed facts:
{facts}

Resume to repair:
\"\"\"{optimized_resume}\"\"\"

Return the repaired resume as plain text (no JSON).
"""
        repaired = await self._chat(user_prompt, temperature=0.1, label="repair_resume_llm")
        return repaired
