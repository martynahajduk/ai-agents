# scoring.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple, Union

from models import JobProfile, JobRequirement, MatchDetail, MatchResult


_WORD = re.compile(r"[a-zA-Z0-9+#._-]+")


def _tokens(text: str) -> List[str]:
    # simple tokenizer, good enough for a school project matching algorithm
    return [t.lower() for t in _WORD.findall(text or "")]


def _resume_lines(resume_text: str) -> List[str]:
    # keep lines for "covered_by" snippets
    return [ln.strip() for ln in (resume_text or "").splitlines() if ln.strip()]


def _pick_snippets(lines: List[str], req_tokens: List[str], max_lines: int = 2) -> List[str]:
    """
    Try to grab a couple of lines from the resume that contain some requirement tokens.
    This makes the 'details' output nicer and also explains WHY something matched.
    """
    if not lines or not req_tokens:
        return []

    req_set = set(req_tokens)
    hits = []
    for ln in lines:
        ln_tokens = set(_tokens(ln))
        if ln_tokens & req_set:
            hits.append(ln)
            if len(hits) >= max_lines:
                break
    return hits


def _coverage_score(req_text: str, resume_token_set: set[str]) -> float:
    """
    Token overlap ratio:
      coverage = (# requirement tokens found in resume) / (# requirement tokens)

    It's not perfect, but for assignment it's a valid baseline:
    - deterministic
    - explainable
    - works offline
    """
    req_tokens = _tokens(req_text)
    if not req_tokens:
        return 0.0

    found = sum(1 for t in req_tokens if t in resume_token_set)
    return found / max(1, len(req_tokens))


def _ensure_job_profile(job_profile: Union[JobProfile, Dict[str, Any]]) -> JobProfile:
    """
    Your JobAnalysisAgent returns a dict-like profile (as seen in your output),
    but sometimes you might already have a JobProfile dataclass.
    So we accept both and normalize to JobProfile.
    """
    if isinstance(job_profile, JobProfile):
        return job_profile

    # dict -> JobProfile
    must = []
    nice = []

    for r in job_profile.get("must_have_requirements", []) or []:
        must.append(
            JobRequirement(
                name=r.get("name", ""),
                category=r.get("category", "other"),
                must_have=True,
            )
        )

    for r in job_profile.get("nice_to_have_requirements", []) or []:
        nice.append(
            JobRequirement(
                name=r.get("name", ""),
                category=r.get("category", "other"),
                must_have=False,
            )
        )

    return JobProfile(
        title=job_profile.get("title"),
        company=job_profile.get("company"),
        seniority=job_profile.get("seniority"),
        must_have_requirements=must,
        nice_to_have_requirements=nice,
        raw_posting=job_profile.get("raw_posting", ""),
    )


def compute_match(job_profile: Union[JobProfile, Dict[str, Any]], resume_text: str) -> MatchResult:
    """
    Main scoring function used for BEFORE/AFTER.
    Returns:
      - must_have_coverage (0-100)
      - nice_to_have_coverage (0-100)
      - overall_score (0-100)
      - details: per requirement MatchDetail (with covered_by + coverage_score)

    This matches your models.MatchResult + MatchDetail structure.
    """
    job = _ensure_job_profile(job_profile)

    resume_tokens = set(_tokens(resume_text))
    lines = _resume_lines(resume_text)

    def score_group(reqs: List[JobRequirement]) -> Tuple[float, List[MatchDetail]]:
        if not reqs:
            return 0.0, []

        details: List[MatchDetail] = []
        scores: List[float] = []

        for r in reqs:
            score = _coverage_score(r.name, resume_tokens)
            snippets = _pick_snippets(lines, _tokens(r.name), max_lines=2)

            # if nothing matched, still keep detail entry (good for transparency)
            details.append(
                MatchDetail(
                    requirement=r,
                    covered_by=snippets,
                    coverage_score=float(score),  # 0..1
                )
            )
            scores.append(score)

        avg = sum(scores) / max(1, len(scores))
        return avg * 100.0, details

    must_score, must_details = score_group(job.must_have_requirements)
    nice_score, nice_details = score_group(job.nice_to_have_requirements)

    # simple weighting: must-have matters more (very reasonable)
    overall = 0.7 * must_score + 0.3 * nice_score

    return MatchResult(
        overall_score=float(round(overall, 2)),
        must_have_coverage=float(round(must_score, 2)),
        nice_to_have_coverage=float(round(nice_score, 2)),
        details=must_details + nice_details,
    )
