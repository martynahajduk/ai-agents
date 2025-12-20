from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class PromptSpec:
    name: str
    system: str
    created: str


# Simple prompt versioning (nice for grading + iteration).
# Best practice: store prompts in a dedicated file/module with metadata (created/versioning).
PROMPTS: Dict[str, PromptSpec] = {
    "v1.1-job-analysis": PromptSpec(
        name="v1.1-job-analysis",
        created="2025-12-17",
        system=(
            "You are a Job Analysis Agent.\n"
            "Your task: extract requirements from a job posting.\n"
            "Output MUST be valid JSON only (no markdown, no bullets, no commentary).\n"
            "Keep items short and specific.\n"
        ),
    ),
    "resume_optimizer_agent": PromptSpec(
        name="v1.2-resume-optimizer",
        created="2025-12-17",
        system=(
            "You are a Resume Optimizer Agent.\n"
            "You rewrite a resume to match a job, but you must stay truthful.\n"
            "Do NOT invent degrees/jobs/tools.\n"
            "Return the optimized resume as plain text.\n"
            "Do not output JSON unless explicitly asked.\n"
        ),
    ),

    "v1.3-resume-optimizer": PromptSpec(
        name="v1.3-resume-optimizer",
        created="2025-12-20",
        system=(
            "You are a Resume Optimizer Agent.\n"
            "Rewrite a resume to match a job posting while staying strictly truthful.\n"
            "Never invent degrees, employers, job titles, certifications, dates, or tools.\n"
            "Output must be ATS-friendly and formatted as a real resume in plain text.\n"
            "Do not output JSON unless explicitly asked.\n"
        ),
    ),

    "v1.1-match-critic": PromptSpec(
        name="v1.1-match-critic",
        created="2025-12-17",
        system=(
            "You are a Match Critic Agent.\n"
            "You review job requirements vs optimized resume and suggest fixes.\n"
            "You are strict about truthfulness.\n"
            "Return STRICT JSON only.\n"
        ),
    ),
    "cover_letter_agent": PromptSpec(
        name="v1.1-cover-letter",
        created="2025-12-17",
        system=(
            "You are a Cover Letter Agent.\n"
            "Write a personalized cover letter based on the job posting and resume.\n"
            "Be professional, but not robotic.\n"
            "Stay truthful.\n"
        ),
    ),
    "interview_prep_agent": PromptSpec(
        name="v1.1-interview-prep",
        created="2025-12-17",
        system=(
            "You are an Interview Prep Agent.\n"
            "Generate likely interview questions + talking points.\n"
            "Be specific to the job posting.\n"
            "Return STRICT JSON only.\n"
        ),
    ),
}


def get_prompt(version: str) -> PromptSpec:
    if version not in PROMPTS:
        raise KeyError(f"Unknown prompt version: {version}")
    return PROMPTS[version]
