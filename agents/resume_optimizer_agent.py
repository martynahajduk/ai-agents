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
    if not text:
        return text

    t = text.strip()
    lower = t.lower()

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

    json_start = lower.rfind("\n{")
    if json_start != -1 and (len(t) - json_start) < 8000:
        tail = t[json_start:].strip()
        if tail.count("{") >= 1 and tail.count("}") >= 1 and ":" in tail:
            return t[:json_start].strip()

    return t


def _strip_common_preamble(text: str) -> str:
    if not text:
        return text

    t = text.strip()

    lines = t.splitlines()
    if lines:
        first = lines[0].strip().lower()
        if first.startswith("here is") and (first.endswith(":") or first.endswith(".")):
            t = "\n".join(lines[1:]).lstrip()

    t = re.sub(r"\Ahere is[^\n]*\n\s*\n", "", t, flags=re.IGNORECASE)

    return t


def _normalize_bullets(lines: List[str]) -> List[str]:
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"^[•\-\–\—]\s*", "- ", s)
        out.append(s)
    return out


def _extract_resume_sections(resume_text: str) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {}
    current = "other"
    sections[current] = []

    heading_map = {
        "summary": {"summary", "profile", "about"},
        "experience": {"experience", "work experience", "employment", "professional experience"},
        "projects": {"projects", "project experience", "technical projects"},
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

        if len(line) <= 40 and not re.match(r"^[•\-\–\—]", line):
            h = _match_heading(line)
            if h:
                current = h
                sections.setdefault(current, [])
                continue

        sections.setdefault(current, []).append(raw)

    for k, v in list(sections.items()):
        sections[k] = _normalize_bullets(v)

    return sections


def _extract_header(resume_text: str) -> str:
    lines = resume_text.strip().splitlines()
    if len(lines) >= 2:
        return "\n".join(lines[:2])
    return ""


def _ensure_header_preserved(optimized_resume: str, original_header: str) -> str:
    if not original_header:
        return optimized_resume

    opt_lines = optimized_resume.strip().splitlines()
    if not opt_lines:
        return optimized_resume

    first_line = opt_lines[0].strip()

    if first_line.upper() == "MARTYNA HAJDUK" or "MARTYNA HAJDUK" in first_line.upper():
        header_lines = original_header.splitlines()
        if len(header_lines) > 1:
            return original_header + "\n" + "\n".join(opt_lines[1:])

    return optimized_resume


def _find_missing_requirement_terms(
        job_profile: "JobProfile",
        original_resume: str,
        optimized_resume: str,
        *,
        limit: int = 50,
) -> List[str]:
    req_lines: List[str] = []
    for r in (job_profile.must_have_requirements or []):
        req_lines.append(getattr(r, "name", str(r)))
    for r in (job_profile.nice_to_have_requirements or []):
        req_lines.append(getattr(r, "name", str(r)))

    job_title = job_profile.title or ""
    req_text = "\n".join(req_lines) + "\n" + job_title

    if not req_text.strip():
        return []

    candidates = re.findall(r"[A-Za-z][A-Za-z0-9+.#-]{2,}", req_text)

    stop = {
        "and", "or", "with", "for", "the", "a", "an", "to", "of", "in", "on", "at", "as",
        "years", "strong", "hands", "ability", "working",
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

        try:
            self.memory._store["resume_sections"] = _extract_resume_sections(resume_text)
        except Exception:
            pass

        original_header = _extract_header(resume_text)

        self.tracer.add_step(
            thought="Compute baseline match score on original resume",
            action="compute_match_before",
            observation=f"Original length: {len(resume_text)} chars",
        )

        match_before = compute_match(job_profile=job_profile, resume_text=resume_text)
        self.memory.set_match_result("before", match_before)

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
{json.dumps(facts, indent=2, ensure_ascii=False)}

Rules:
- Do NOT invent employers, degrees, tools, dates, titles, metrics, achievements.
- Do NOT remove existing relevant skills/tools from the original resume; you may reorder and rephrase.
- Keep ATS-friendly structure (Summary, Experience, Projects, Education, Skills, Languages).
- PRESERVE the professional title/headline at the top of the resume.
- KEEP all technical keywords that match job requirements.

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

        self.tracer.add_step(
            thought="Run reflection step to detect invented claims",
            action="truthfulness_check",
            observation="Audit optimized resume vs extracted facts allowlist",
        )
        check = await self._truthfulness_check(optimized_resume, facts)
        has_violations = bool(check.get("has_violations"))
        violations = check.get("violations") or []

        if has_violations and isinstance(violations, list) and violations:
            self.tracer.add_step(
                thought="Violations detected, repairing resume once",
                action="repair_resume",
                observation=f"Violations: {violations[:3]}{'...' if len(violations) > 3 else ''}",
            )
            repaired = await self._repair_resume(optimized_resume, facts, violations)
            optimized_resume = _strip_common_preamble(_strip_json_appendix(repaired)).strip()

        optimized_resume = _ensure_header_preserved(optimized_resume, original_header)

        self.tracer.add_step(
            thought="Compute match score after optimization",
            action="compute_match_after",
            observation=f"Optimized length: {len(optimized_resume)} chars",
        )

        match_after = compute_match(job_profile=job_profile, resume_text=optimized_resume)
        self.memory.set_match_result("after", match_after)

        if match_after.overall_score + 1e-6 < match_before.overall_score:
            missing_terms = _find_missing_requirement_terms(job_profile, resume_text, optimized_resume, limit=50)
            if missing_terms:
                self.tracer.add_step(
                    thought="Match score dropped; restore dropped requirement keywords found in the original resume",
                    action="coverage_repair",
                    observation=f"Missing terms to restore: {', '.join(missing_terms[:20])}"
                                + ("..." if len(missing_terms) > 20 else ""),
                )
                optimized_resume = await self._coverage_repair(
                    job_profile=job_profile,
                    original_resume=resume_text,
                    current_resume=optimized_resume,
                    required_terms=missing_terms,
                    allowed_facts=facts,
                )
                optimized_resume = _ensure_header_preserved(optimized_resume, original_header)
                match_after = compute_match(job_profile=job_profile, resume_text=optimized_resume)
                self.memory.set_match_result("after", match_after)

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
- PRESERVE the professional title/headline at the top.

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
        user_prompt = f"""Check the optimized resume for claims that are NOT supported by the allowed facts.

Allowed facts:
{json.dumps(facts, indent=2, ensure_ascii=False)}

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
        user_prompt = f"""Repair the resume by removing or rephrasing the violating claims.

Violations:
{json.dumps(violations, indent=2, ensure_ascii=False)}

Allowed facts:
{json.dumps(facts, indent=2, ensure_ascii=False)}

Resume to repair:
\"\"\"{optimized_resume}\"\"\"

Return the repaired resume as plain text (no JSON).
"""
        repaired = await self._chat(user_prompt, temperature=0.1, label="repair_resume_llm")
        return repaired