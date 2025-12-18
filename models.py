# models.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class JobRequirement:
    name: str
    category: str  # "hard_skill", "soft_skill", "experience", "education", "other"
    must_have: bool = True


@dataclass
class JobProfile:
    title: str
    company: Optional[str]
    seniority: Optional[str]
    must_have_requirements: List[JobRequirement] = field(default_factory=list)
    nice_to_have_requirements: List[JobRequirement] = field(default_factory=list)
    raw_posting: str = ""


@dataclass
class ResumeProfile:
    name: Optional[str]
    headline: Optional[str]
    skills: List[str]
    experiences: List[str]
    education: List[str]
    raw_resume: str


@dataclass
class MatchDetail:
    requirement: JobRequirement
    covered_by: List[str]
    coverage_score: float  # 0–1


@dataclass
class MatchResult:
    overall_score: float          # 0–100
    must_have_coverage: float     # 0–100
    nice_to_have_coverage: float  # 0–100
    details: List[MatchDetail]


@dataclass
class OptimizedResumeOutput:
    original_resume: str
    optimized_resume: str
    match_result_before: MatchResult
    match_result_after: MatchResult
    explanation: str


@dataclass
class CoverLetterOutput:
    cover_letter: str
    key_points_used: List[str] = field(default_factory=list)
    tone: str = "professional"


@dataclass
class InterviewQuestion:
    question: str
    why_asked: str
    talking_points: List[str] = field(default_factory=list)


@dataclass
class InterviewPrepOutput:
    quick_pitch: str
    questions: List[InterviewQuestion] = field(default_factory=list)
    gaps_to_prepare: List[str] = field(default_factory=list)


@dataclass
class JobApplicationOutput:
    job_profile: JobProfile
    optimized_resume_output: OptimizedResumeOutput
    cover_letter_output: CoverLetterOutput
    interview_prep_output: InterviewPrepOutput
