from __future__ import annotations

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Any, Dict, List
import json
import uuid
from pathlib import Path
import aiofiles
from dotenv import load_dotenv

from orchestrator import JobApplicationOrchestrator

load_dotenv()

app = FastAPI(
    title="Job Application Optimizer (4 agents)",
    version="0.2.0",
    description="Upload CV and job postings for intelligent optimization",
)


from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Serve static files (CSS, JS, images, etc.)
app.mount("/static", StaticFiles(directory="static"), name="static")

orchestrator = JobApplicationOrchestrator()

# Temp storage for uploaded files
UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


class OptimizationRequest(BaseModel):
    job_posting: str
    resume: str


class BatchProcessRequest(BaseModel):
    job_postings: List[str]
    resume: str


@app.get("/")
async def root():
    """Serve index.html from static folder"""
    return FileResponse("static/index.html", media_type="text/html")


@app.post("/optimize")
async def optimize(req: OptimizationRequest) -> Dict[str, Any]:
    """Optimize job application from JSON request."""
    try:
        result = await orchestrator.optimize_application(
            job_posting=req.job_posting,
            resume_text=req.resume,
        )
        
        # Convert dataclasses to JSON-serializable format
        return json.loads(json.dumps(result, indent=2, default=str))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/optimize/batch")
async def optimize_batch(req: BatchProcessRequest) -> Dict[str, Any]:
    """Process multiple jobs with single CV"""
    results = []
    for job_posting in req.job_postings:
        try:
            result = await orchestrator.optimize_application(
                job_posting=job_posting,
                resume_text=req.resume,
            )
            results.append({
                "success": True,
                "data": result
            })
        except Exception as e:
            results.append({
                "success": False,
                "error": str(e)
            })
    
    return {
        "total": len(req.job_postings),
        "successful": sum(1 for r in results if r["success"]),
        "results": results
    }


@app.post("/upload/cv")
async def upload_cv(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload CV file"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename")
    
    # Validate file type
    allowed = {".txt", ".pdf", ".docx"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"File type {file_ext} not supported. Use: {allowed}"
        )
    
    # Save file
    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"cv_{file_id}{file_ext}"
    
    content = await file.read()
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    
    return {
        "file_id": file_id,
        "filename": file.filename,
        "size": len(content),
        "path": str(file_path)
    }


@app.post("/upload/job")
async def upload_job(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload job posting file"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename")
    
    file_ext = Path(file.filename).suffix.lower()
    if file_ext != ".txt":
        raise HTTPException(status_code=400, detail="Only .txt files supported")
    
    file_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"job_{file_id}.txt"
    
    content = await file.read()
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(content)
    
    return {
        "file_id": file_id,
        "filename": file.filename,
        "size": len(content),
        "path": str(file_path)
    }


@app.post("/process/{cv_file_id}")
async def process_with_cv(
    cv_file_id: str,
    job_file_ids: List[str]
) -> Dict[str, Any]:
    """Process multiple job files with uploaded CV"""
    
    # Load CV
    cv_path = None
    for p in UPLOAD_DIR.glob(f"cv_{cv_file_id}*"):
        cv_path = p
        break
    
    if not cv_path:
        raise HTTPException(status_code=404, detail="CV file not found")
    
    cv_text = cv_path.read_text(encoding="utf-8", errors="ignore")
    
    # Load and process jobs
    results = []
    for job_file_id in job_file_ids:
        job_path = None
        for p in UPLOAD_DIR.glob(f"job_{job_file_id}*"):
            job_path = p
            break
        
        if not job_path:
            results.append({
                "job_id": job_file_id,
                "success": False,
                "error": "Job file not found"
            })
            continue
        
        try:
            job_text = job_path.read_text(encoding="utf-8", errors="ignore")
            result = await orchestrator.optimize_application(
                job_posting=job_text,
                resume_text=cv_text
            )
            results.append({
                "job_id": job_file_id,
                "success": True,
                "data": result
            })
        except Exception as e:
            results.append({
                "job_id": job_file_id,
                "success": False,
                "error": str(e)
            })
    
    return {
        "cv_file_id": cv_file_id,
        "total_jobs": len(job_file_ids),
        "successful": sum(1 for r in results if r["success"]),
        "results": results
    }


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}
