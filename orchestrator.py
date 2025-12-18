# orchestrator.py
import os
import uuid
from typing import Any, Dict, Optional

from llm_client import create_llm
from memory import SharedMemory

from agents.job_analysis_agent import JobAnalysisAgent
from agents.resume_optimizer_agent import ResumeOptimizerAgent
from agents.cover_letter_agent import CoverLetterAgent
from agents.interview_prep_agent import InterviewPrepAgent

from scoring import compute_match


def _unwrap_agent_result(payload: Any) -> Any:
    """
    Agents sometimes return:
      {"result": <actual_output>, "trace": {...}}
    and sometimes they might return the raw object directly.
    This helper keeps orchestrator flexible and not annoying.
    """
    if isinstance(payload, dict) and "result" in payload:
        return payload["result"]
    return payload


def _unwrap_trace(payload: Any) -> Optional[Dict[str, Any]]:
    if isinstance(payload, dict) and "trace" in payload and isinstance(payload["trace"], dict):
        return payload["trace"]
    return None


def _get_optimized_resume_text(opt_out: Any) -> str:
    """
    Try to find the optimized resume text no matter what shape the agent returns.
    """
    # if the agent returns an object (dataclass), use attribute
    for attr in ("optimized_resume", "resume_text", "optimized_text", "tailored_resume"):
        if hasattr(opt_out, attr) and isinstance(getattr(opt_out, attr), str):
            return getattr(opt_out, attr)

    # if it returns a dict
    if isinstance(opt_out, dict):
        for key in ("optimized_resume", "resume_text", "optimized_text", "tailored_resume"):
            val = opt_out.get(key)
            if isinstance(val, str):
                return val

    # if it returns plain string (rare but hey)
    if isinstance(opt_out, str):
        return opt_out

    raise ValueError("Could not find optimized resume text in ResumeOptimizer output.")


class JobApplicationOrchestrator:
    """
    Orchestrates 4 agents (assignment requires 4):
      - JobAnalysisAgent
      - ResumeOptimizerAgent
      - CoverLetterAgent
      - InterviewPrepAgent

    Only Ollama (no Groq).
    """

    def __init__(self):
        model = os.getenv("OLLAMA_MODEL", "llama3")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

        # using your factory (it supports model/base_url)
        self.llm = create_llm(provider="ollama", model=model, base_url=base_url)

    async def optimize_application(self, job_posting: str, resume_text: str) -> Dict[str, Any]:
        trace_id = str(uuid.uuid4())

        # shared memory = shared state between agents (super useful for coordination)
        memory = SharedMemory(trace_id=trace_id)

        # NOTE: your agents require memory in __init__ (based on your traceback)
        job_agent = JobAnalysisAgent(self.llm, memory)
        resume_agent = ResumeOptimizerAgent(self.llm, memory)
        cover_agent = CoverLetterAgent(self.llm, memory)
        interview_agent = InterviewPrepAgent(self.llm, memory)

        # -------------------------
        # 1) Job analysis
        # -------------------------
        job_out_raw = await job_agent.run(job_posting=job_posting)
        job_trace = _unwrap_trace(job_out_raw)
        job_profile = _unwrap_agent_result(job_out_raw)

        # -------------------------
        # 2) Match BEFORE (resume vs job)
        # -------------------------
        before = compute_match(job_profile=job_profile, resume_text=resume_text)

        # -------------------------
        # 3) Resume optimization
        # -------------------------
        resume_out_raw = await resume_agent.run(job_profile=job_profile, resume_text=resume_text)
        resume_trace = _unwrap_trace(resume_out_raw)
        optimized_resume_output = _unwrap_agent_result(resume_out_raw)

        optimized_resume_text = _get_optimized_resume_text(optimized_resume_output)

        # -------------------------
        # 4) Match AFTER (optimized resume vs job)
        # -------------------------
        after = compute_match(job_profile=job_profile, resume_text=optimized_resume_text)

        # If your OptimizedResumeOutput object has these fields, we fill them in.
        # If not, we still return them in the top-level dict.
        if hasattr(optimized_resume_output, "match_result_before"):
            optimized_resume_output.match_result_before = before
        if hasattr(optimized_resume_output, "match_result_after"):
            optimized_resume_output.match_result_after = after

        # -------------------------
        # 5) Cover letter
        # -------------------------
        cover_out_raw = await cover_agent.run(job_profile=job_profile, resume_text=optimized_resume_text)
        cover_trace = _unwrap_trace(cover_out_raw)
        cover_letter = _unwrap_agent_result(cover_out_raw)

        if hasattr(optimized_resume_output, "cover_letter"):
            optimized_resume_output.cover_letter = cover_letter

        # -------------------------
        # 6) Interview prep
        # -------------------------
        interview_out_raw = await interview_agent.run(job_profile=job_profile, resume_text=optimized_resume_text)
        interview_trace = _unwrap_trace(interview_out_raw)
        interview_prep = _unwrap_agent_result(interview_out_raw)

        if hasattr(optimized_resume_output, "interview_prep"):
            optimized_resume_output.interview_prep = interview_prep

        return {
            "trace_id": trace_id,
            "job_profile": job_profile,
            "optimized_resume_output": optimized_resume_output,
            # traces are optional but super handy for debugging/reporting
            "traces": {
                "job_analysis": job_trace,
                "resume_optimizer": resume_trace,
                "cover_letter": cover_trace,
                "interview_prep": interview_trace,
            },
            # fallback fields (even if optimized_resume_output doesn't have them as attrs)
            "match_before": before,
            "match_after": after,
            "cover_letter": cover_letter,
            "interview_prep": interview_prep,
        }
