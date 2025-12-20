import os
import uuid
from typing import Any, Dict

from llm_client import create_llm
from memory import SharedMemory
from scoring import compute_match

from agents.job_analysis_agent import JobAnalysisAgent
from agents.resume_optimizer_agent import ResumeOptimizerAgent
from agents.cover_letter_agent import CoverLetterAgent
from agents.interview_prep_agent import InterviewPrepAgent


class JobApplicationOrchestrator:
    """
    Orchestrates the 4-agent pipeline for job application optimization.

    Pipeline:
    1. Analyze job posting → extract requirements
    2. Compute baseline match score (BEFORE)
    3. Optimize resume → align with requirements
    4. Compute new match score (AFTER)
    5. Generate cover letter (uses optimized resume)
    6. Generate interview prep (uses optimized resume)
    """

    def __init__(self):
        model = os.getenv("OLLAMA_MODEL", "llama3")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.llm = create_llm(provider="ollama", model=model, base_url=base_url)

    async def optimize_application(
            self,
            job_posting: str,
            resume_text: str
    ) -> Dict[str, Any]:
        """
        Args:
            job_posting: Raw job posting text
            resume_text: Original resume text

        Returns:
            Dictionary containing:
            - job_profile: Extracted requirements
            - optimized_resume_output: Before/after comparison
            - cover_letter: Generated cover letter
            - interview_prep: Questions and talking points
            - match_before/after: Scoring details
            - traces: Execution traces from each agent
        """
        trace_id = str(uuid.uuid4())
        memory = SharedMemory(trace_id=trace_id)

        job_agent = JobAnalysisAgent(self.llm, memory, trace_id)
        resume_agent = ResumeOptimizerAgent(self.llm, memory, trace_id)
        cover_agent = CoverLetterAgent(self.llm, memory, trace_id)
        interview_agent = InterviewPrepAgent(self.llm, memory, trace_id)

        # --- Step 1: Job Analysis ---
        job_result = await job_agent.run(job_posting=job_posting)
        job_profile = self._unwrap_result(job_result)
        job_trace = self._unwrap_trace(job_result)

        # --- Step 2: Baseline Scoring ---
        match_before = compute_match(
            job_profile=job_profile,
            resume_text=resume_text
        )
        memory.set_match_result("before", match_before)

        # --- Step 3: Resume Optimization ---
        resume_result = await resume_agent.run(
            job_profile=job_profile,
            resume_text=resume_text
        )
        optimized_output = self._unwrap_result(resume_result)
        resume_trace = self._unwrap_trace(resume_result)

        # Extract optimized resume text
        optimized_resume_text = self._get_optimized_text(optimized_output)

        # --- Step 4: New Scoring (AFTER) ---
        match_after = compute_match(
            job_profile=job_profile,
            resume_text=optimized_resume_text
        )
        memory.set_match_result("after", match_after)

        # Update output object with computed scores
        if hasattr(optimized_output, "match_result_before"):
            optimized_output.match_result_before = match_before
        if hasattr(optimized_output, "match_result_after"):
            optimized_output.match_result_after = match_after

        # --- Step 5: Cover Letter ---
        cover_result = await cover_agent.run(
            job_profile=job_profile,
            resume_text=optimized_resume_text
        )
        cover_letter = self._unwrap_result(cover_result)
        cover_trace = self._unwrap_trace(cover_result)

        # --- Step 6: Interview Prep ---
        interview_result = await interview_agent.run(
            job_profile=job_profile,
            resume_text=optimized_resume_text
        )
        interview_prep = self._unwrap_result(interview_result)
        interview_trace = self._unwrap_trace(interview_result)

        # Return complete results
        return {
            "trace_id": trace_id,
            "job_profile": job_profile,
            "optimized_resume_output": optimized_output,
            "cover_letter": cover_letter,
            "interview_prep": interview_prep,
            "match_before": match_before,
            "match_after": match_after,
            "traces": {
                "job_analysis": job_trace,
                "resume_optimizer": resume_trace,
                "cover_letter": cover_trace,
                "interview_prep": interview_trace,
            },
        }

    @staticmethod
    def _unwrap_result(payload: Any) -> Any:
        """Extract 'result' field from agent output if present."""
        if isinstance(payload, dict) and "result" in payload:
            return payload["result"]
        return payload

    @staticmethod
    def _unwrap_trace(payload: Any) -> Dict[str, Any]:
        """Extract 'trace' field from agent output if present."""
        if isinstance(payload, dict) and "trace" in payload:
            return payload["trace"]
        return {}

    @staticmethod
    def _get_optimized_text(optimized_output: Any) -> str:
        """
        Extract optimized resume text from various possible formats.
        Handles both dataclass attributes and dict keys.
        """
        # Try common attribute names
        for attr in ("optimized_resume", "optimized_resume_text", "resume_text"):
            if hasattr(optimized_output, attr):
                val = getattr(optimized_output, attr)
                if isinstance(val, str):
                    return val

        # Try dict keys
        if isinstance(optimized_output, dict):
            for key in ("optimized_resume", "optimized_resume_text", "resume_text"):
                val = optimized_output.get(key)
                if isinstance(val, str):
                    return val

        # Plain string
        if isinstance(optimized_output, str):
            return optimized_output

        raise ValueError("Could not extract optimized resume text from output")