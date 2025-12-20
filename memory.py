# memory.py
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Optional, Dict, Any
import uuid

from models import JobProfile, ResumeProfile, MatchResult


class SharedMemory:
    """
    Shared state between agents.

    Agents can:
    - store the extracted JobProfile
    - store intermediate outputs (optimized resume, cover letter, interview prep, etc.)
    - store match scores (before/after)

    I keep it intentionally simple: it's basically a dict with nicer helper methods.
    """

    def __init__(self, trace_id: Optional[str] = None):
        # We want one correlation id across the whole run (nice for traces/logs)
        self.trace_id: str = trace_id or str(uuid.uuid4())
        self._store: Dict[str, Any] = {}

    # -------------------------
    # small generic helpers
    # -------------------------

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def get_trace_id(self) -> str:
        return self.trace_id

    # -------------------------
    # job profile
    # -------------------------

    def set_job_profile(self, profile: JobProfile) -> None:
        self._store["job_profile"] = profile

    def get_job_profile(self) -> Optional[JobProfile]:
        return self._store.get("job_profile")

    # -------------------------
    # resume profile (optional if you use it)
    # -------------------------

    def set_resume_profile(self, profile: Any) -> None:
        self._store["resume_profile"] = profile

    def get_resume_profile(self) -> Optional[Dict[str, Any]]:
        v = self._store.get("resume_profile")
        if v is None:
            return None
        if is_dataclass(v):
            return asdict(v)
        if isinstance(v, dict):
            return v
        return {"raw_text": str(v)}
    # -------------------------
    # match scores (before/after)
    # -------------------------

    def set_match_result(self, key: str, result: MatchResult) -> None:
        # key is usually "before" or "after"
        self._store[f"match_{key}"] = result

    def get_match_result(self, key: str) -> Optional[MatchResult]:
        return self._store.get(f"match_{key}")

    # -------------------------
    # outputs produced by agents
    # -------------------------

    def set_optimized_resume_output(self, output: Any) -> None:
        # ResumeOptimizerAgent expects this method
        self._store["optimized_resume_output"] = output

    def get_optimized_resume_output(self) -> Any:
        return self._store.get("optimized_resume_output")

    def set_cover_letter(self, cover_letter: str) -> None:
        self._store["cover_letter"] = cover_letter

    def get_cover_letter(self) -> Optional[str]:
        return self._store.get("cover_letter")

    def set_interview_prep(self, interview_prep: Any) -> None:
        self._store["interview_prep"] = interview_prep

    def get_interview_prep(self) -> Any:
        return self._store.get("interview_prep")

    # -------------------------
    # debugging snapshot
    # -------------------------

    def debug_snapshot(self) -> Dict[str, Any]:
        """
        Useful for printing memory contents without crashing on dataclasses.
        """
        snapshot: Dict[str, Any] = {"trace_id": self.trace_id}

        for k, v in self._store.items():
            try:
                if is_dataclass(v):
                    snapshot[k] = asdict(v)
                else:
                    snapshot[k] = v
            except Exception:
                snapshot[k] = str(v)

        return snapshot
