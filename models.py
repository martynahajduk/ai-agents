from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class JobRequirement:
    """
    A single requirement extracted from a job posting.
    """
    name: str
    category: str = "other"
    must_have: bool = True


@dataclass(frozen=True)
class JobProfile:
    """
    Structured representation of a job posting.
    """
    title: str
    company: str
    seniority: Optional[str] = None
    must_have_requirements: List[JobRequirement] = field(default_factory=list)
    nice_to_have_requirements: List[JobRequirement] = field(default_factory=list)


@dataclass(frozen=True)
class MatchDetail:
    """
    Explains how (and how well) a specific requirement is covered by the resume.
    """
    requirement: JobRequirement
    covered_by: List[str] = field(default_factory=list)
    coverage_score: float = 0.0


@dataclass(frozen=True)
class MatchResult:
    """
    Aggregate match score + per-requirement explanations.
    """
    overall_score: float
    must_have_coverage: float
    nice_to_have_coverage: float
    details: List[MatchDetail] = field(default_factory=list)


@dataclass(frozen=True)
class ResumeProfile:
    """
    Optional structured resume representation.
    Keep it minimal unless your pipeline truly needs more fields.
    """
    raw_text: str


@dataclass(frozen=True)
class OptimizedResumeOutput:
    """
    Final output of the Resume Optimizer agent.
    """
    optimized_resume: str
    explanation: str = ""
