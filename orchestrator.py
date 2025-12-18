import os
import uuid
from typing import Any, Dict, Optional, List, Tuple

from llm_client import create_llm
from memory import SharedMemory

from agents.job_analysis_agent import JobAnalysisAgent
from agents.resume_optimizer_agent import ResumeOptimizerAgent
from agents.cover_letter_agent import CoverLetterAgent
from agents.interview_prep_agent import InterviewPrepAgent
from agents.match_critic_agent import MatchCriticAgent

from scoring import compute_match


def _unwrap_agent_result(payload: Any) -> Any:
    if isinstance(payload, dict) and "result" in payload:
        return payload["result"]
    return payload


def _unwrap_trace(payload: Any) -> Optional[Dict[str, Any]]:
    if isinstance(payload, dict) and "trace" in payload and isinstance(payload["trace"], dict):
        return payload["trace"]
    return None


def _get_optimized_resume_text(opt_out: Any) -> str:
    # dataclass/object
    for attr in ("optimized_resume_text", "optimized_resume", "resume_text", "optimized_text", "tailored_resume"):
        if hasattr(opt_out, attr) and isinstance(getattr(opt_out, attr), str):
            return getattr(opt_out, attr)

    # dict
    if isinstance(opt_out, dict):
        for key in ("optimized_resume_text", "optimized_resume", "resume_text", "optimized_text", "tailored_resume"):
            val = opt_out.get(key)
            if isinstance(val, str):
                return val

    # plain string
    if isinstance(opt_out, str):
        return opt_out

    raise ValueError("Could not find optimized resume text in ResumeOptimizer output.")


def _safe_make_agent(agent_cls, llm, memory, trace_id: str):
    """
    Some agents accept trace_id in __init__, some don't.
    We'll try with trace_id first, then fallback without it.
    """
    try:
        return agent_cls(llm, memory, trace_id=trace_id)
    except TypeError as e:
        if "unexpected keyword argument 'trace_id'" in str(e):
            return agent_cls(llm, memory)
        raise


def _missing_requirements(job_profile: Any, match_result: Any, threshold: float = 0.5) -> Tuple[List[str], List[str]]:
    """
    Extract missing must-have and nice-to-have requirements from MatchResult.details.
    threshold: if coverage_score < threshold -> counts as missing.
    """
    missing_must: List[str] = []
    missing_nice: List[str] = []

    details = getattr(match_result, "details", []) or []
    for d in details:
        req = getattr(d, "requirement", None)
        if req is None:
            continue

        name = getattr(req, "name", None)
        if not name:
            continue

        score = getattr(d, "coverage_score", 0.0) or 0.0
        is_must = bool(getattr(req, "must_have", False))

        if score < threshold:
            (missing_must if is_must else missing_nice).append(str(name))

    # dedupe but keep order
    def dedupe(xs: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return dedupe(missing_must), dedupe(missing_nice)


class JobApplicationOrchestrator:
    """
    Orchestrates 4 agents (assignment requires 4):
      - JobAnalysisAgent
      - ResumeOptimizerAgent
      - CoverLetterAgent
      - InterviewPrepAgent

    Plus one "evaluator/reflection" helper agent:
      - MatchCriticAgent (used only when AFTER < BEFORE)

    Only Ollama (no Groq).
    """

    def __init__(self):
        model = os.getenv("OLLAMA_MODEL", "llama3")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.llm = create_llm(provider="ollama", model=model, base_url=base_url)

    async def optimize_application(self, job_posting: str, resume_text: str) -> Dict[str, Any]:
        trace_id = str(uuid.uuid4())
        memory = SharedMemory(trace_id=trace_id)

        # Reflection controls
        enable_reflection = os.getenv("ENABLE_REFLECTION", "0") == "1"
        reflection_max_attempts = int(os.getenv("REFLECTION_MAX_ATTEMPTS", "1"))

        # Agents
        job_agent = _safe_make_agent(JobAnalysisAgent, self.llm, memory, trace_id)
        resume_agent = _safe_make_agent(ResumeOptimizerAgent, self.llm, memory, trace_id)
        cover_agent = _safe_make_agent(CoverLetterAgent, self.llm, memory, trace_id)
        interview_agent = _safe_make_agent(InterviewPrepAgent, self.llm, memory, trace_id)
        critic_agent = _safe_make_agent(MatchCriticAgent, self.llm, memory, trace_id)

        # 1) Job analysis
        job_out_raw = await job_agent.run(job_posting=job_posting)
        job_trace = _unwrap_trace(job_out_raw)
        job_profile = _unwrap_agent_result(job_out_raw)

        # 2) Score BEFORE
        before = compute_match(job_profile=job_profile, resume_text=resume_text)

        # 3) Resume optimization (first pass)
        resume_out_raw = await resume_agent.run(job_profile=job_profile, resume_text=resume_text)
        resume_trace = _unwrap_trace(resume_out_raw)
        optimized_resume_output = _unwrap_agent_result(resume_out_raw)
        optimized_resume_text = _get_optimized_resume_text(optimized_resume_output)

        # 4) Score AFTER (first pass)
        after = compute_match(job_profile=job_profile, resume_text=optimized_resume_text)

        # Keep best candidate so far
        best_resume_text = optimized_resume_text
        best_after = after

        # 4b) Reflection loop (MatchCritic + retry)
        if enable_reflection and best_after.overall_score < before.overall_score:
            for attempt in range(1, reflection_max_attempts + 1):
                # Find what's missing based on scoring details
                missing_must, missing_nice = _missing_requirements(job_profile, best_after, threshold=0.5)

                # Ask critic for truthful fixes
                critic_out_raw = await critic_agent.run(
                    job_profile=job_profile,
                    optimized_resume=best_resume_text,
                    missing_must_have=missing_must,
                    missing_nice_to_have=missing_nice,
                    original_resume=resume_text,
                )
                critic_trace = _unwrap_trace(critic_out_raw)  # optional
                critic_payload = _unwrap_agent_result(critic_out_raw)
                critic_notes = []
                if isinstance(critic_payload, dict):
                    critic_notes = critic_payload.get("critic_notes", []) or []
                if not isinstance(critic_notes, list):
                    critic_notes = []

                # Retry optimizer with critic guidance
                retry_out_raw = await resume_agent.run(
                    job_profile=job_profile,
                    resume_text=resume_text,
                    critic_notes=critic_notes,
                )
                # (we keep the last retry trace as well if you want)
                resume_trace = _unwrap_trace(retry_out_raw) or resume_trace

                retry_out = _unwrap_agent_result(retry_out_raw)
                retry_text = _get_optimized_resume_text(retry_out)
                retry_after = compute_match(job_profile=job_profile, resume_text=retry_text)

                # Keep the best attempt
                if retry_after.overall_score >= best_after.overall_score:
                    best_after = retry_after
                    best_resume_text = retry_text

        # Apply the best version after reflection
        optimized_resume_text = best_resume_text
        after = best_after

        # Attach computed scoring into the output object if supported
        if hasattr(optimized_resume_output, "match_result_before"):
            optimized_resume_output.match_result_before = before
        if hasattr(optimized_resume_output, "match_result_after"):
            optimized_resume_output.match_result_after = after

        # 5) Cover letter (uses best optimized resume)
        cover_out_raw = await cover_agent.run(job_profile=job_profile, resume_text=optimized_resume_text)
        cover_trace = _unwrap_trace(cover_out_raw)
        cover_letter = _unwrap_agent_result(cover_out_raw)

        # 6) Interview prep (uses best optimized resume)
        interview_out_raw = await interview_agent.run(job_profile=job_profile, resume_text=optimized_resume_text)
        interview_trace = _unwrap_trace(interview_out_raw)
        interview_prep = _unwrap_agent_result(interview_out_raw)

        return {
            "trace_id": trace_id,
            "job_profile": job_profile,
            "optimized_resume_output": optimized_resume_output,
            "traces": {
                "job_analysis": job_trace,
                "resume_optimizer": resume_trace,
                "cover_letter": cover_trace,
                "interview_prep": interview_trace,
            },
            "match_before": before,
            "match_after": after,
            "cover_letter": cover_letter,
            "interview_prep": interview_prep,
        }
