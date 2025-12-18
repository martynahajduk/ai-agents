# api.py
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel
from typing import Any, Dict

from orchestrator import JobApplicationOrchestrator

app = FastAPI(
    title="Job Application Optimizer (4 agents)",
    version="0.1.0",
)

orchestrator = JobApplicationOrchestrator()


class OptimizationRequest(BaseModel):
    job_posting: str
    resume: str


@app.post("/optimize")
async def optimize(req: OptimizationRequest) -> Dict[str, Any]:
    return await orchestrator.optimize_application(
        job_posting=req.job_posting,
        resume_text=req.resume,
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}
