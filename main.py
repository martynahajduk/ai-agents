"""
Batch processing script for job application optimization.

Processes all job postings in job_posting/ directory with a single CV.
Outputs detailed results to outputs/ directory.
"""

import asyncio
import json
from pathlib import Path
from dataclasses import is_dataclass, asdict

from orchestrator import JobApplicationOrchestrator
from dotenv import load_dotenv


load_dotenv()


# --- Utility functions ---

def _read_text(path: Path) -> str:
    """Read text file safely."""
    return path.read_text(encoding="utf-8", errors="ignore")


def _get_field(obj, name: str, default=None):
    """Get field from dict or object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_json(obj):
    """Convert dataclasses to JSON-serializable format."""
    if obj is None:
        return None
    if is_dataclass(obj):
        return _to_json(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# --- Display functions ---

def print_requirements(reqs, title: str):
    """Print list of requirements nicely."""
    print(f"\n--- {title} ---")
    if not reqs:
        print("(none)")
        return

    for i, r in enumerate(reqs, start=1):
        name = _get_field(r, "name", str(r))
        category = _get_field(r, "category", "other")
        print(f"{i}. [{category}] {name}")


def print_match_result(match, title: str):
    """Print match scores and coverage details."""
    print(f"\n=== {title} ===")
    if not match:
        print("(no match result)")
        return

    overall = _get_field(match, "overall_score")
    must = _get_field(match, "must_have_coverage")
    nice = _get_field(match, "nice_to_have_coverage")

    print(f"Overall score: {overall:.1f}")
    print(f"Must-have coverage: {must:.1f}%")
    print(f"Nice-to-have coverage: {nice:.1f}%")


def print_text_block(title: str, text: str, max_chars: int = 1600):
    """Print text block with optional truncation."""
    print(f"\n=== {title} ===")
    if not text:
        print("(empty)")
        return

    if len(text) <= max_chars:
        print(text)
    else:
        print(text[:max_chars])
        print(f"\n... (truncated, {len(text)} total chars)")


def print_interview_prep(interview):
    """Print interview questions and talking points."""
    print("\n=== INTERVIEW PREP ===")

    questions = []
    talking_points = []

    if isinstance(interview, dict):
        questions = interview.get("questions", []) or []
        talking_points = interview.get("talking_points", []) or []
    else:
        questions = _get_field(interview, "questions", []) or []
        talking_points = _get_field(interview, "talking_points", []) or []

    print("\nQuestions:")
    if questions:
        for q in questions:
            print(f"  - {q}")
    else:
        print("  (none)")

    print("\nTalking Points:")
    if talking_points:
        for tp in talking_points:
            print(f"  - {tp}")
    else:
        print("  (none)")


# --- Main processing ---

async def process_job(
        orchestrator: JobApplicationOrchestrator,
        job_file: Path,
        resume_text: str,
        outputs_dir: Path
) -> dict:
    """Process a single job posting."""

    print("\n" + "=" * 80)
    print(f"PROCESSING: {job_file.name}")
    print("=" * 80)

    job_posting = _read_text(job_file)

    # Run optimization pipeline
    result = await orchestrator.optimize_application(
        job_posting=job_posting,
        resume_text=resume_text
    )

    # Extract key components
    trace_id = result.get("trace_id")
    job_profile = result.get("job_profile")
    optimized_output = result.get("optimized_resume_output")
    match_before = result.get("match_before")
    match_after = result.get("match_after")
    cover_letter = result.get("cover_letter")
    interview_prep = result.get("interview_prep")

    # Display results
    print(f"\nTrace ID: {trace_id}")

    print(f"\n=== JOB PROFILE ===")
    print(f"Title: {_get_field(job_profile, 'title')}")
    print(f"Company: {_get_field(job_profile, 'company')}")

    print_requirements(
        _get_field(job_profile, "must_have_requirements", []),
        "Must-have Requirements"
    )
    print_requirements(
        _get_field(job_profile, "nice_to_have_requirements", []),
        "Nice-to-have Requirements"
    )

    print_match_result(match_before, "MATCH BEFORE")
    print_match_result(match_after, "MATCH AFTER")

    # Calculate improvement
    before_score = _get_field(match_before, "overall_score", 0)
    after_score = _get_field(match_after, "overall_score", 0)
    improvement = after_score - before_score

    print(f"\n📊 Improvement: {improvement:+.1f} points")

    # Show optimized resume
    optimized_resume = _get_field(optimized_output, "optimized_resume", "")
    print_text_block("OPTIMIZED RESUME", optimized_resume, max_chars=1200)

    # Show cover letter
    print_text_block("COVER LETTER", cover_letter, max_chars=1500)

    # Show interview prep
    print_interview_prep(interview_prep)

    # Save detailed results
    detailed_data = {
        "job_file": job_file.name,
        "trace_id": trace_id,
        "job_profile": _to_json(job_profile),
        "optimized_resume_output": _to_json(optimized_output),
        "match_before": _to_json(match_before),
        "match_after": _to_json(match_after),
        "cover_letter": _to_json(cover_letter),
        "interview_prep": _to_json(interview_prep),
        "traces": _to_json(result.get("traces", {})),
    }

    detail_path = outputs_dir / f"{job_file.stem}__{trace_id}.json"
    detail_path.write_text(
        json.dumps(detailed_data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Return summary
    return {
        "job_file": job_file.name,
        "trace_id": trace_id,
        "job_title": _get_field(job_profile, "title"),
        "company": _get_field(job_profile, "company"),
        "before_score": before_score,
        "after_score": after_score,
        "improvement": round(improvement, 2),
        "details_file": detail_path.name,
    }


async def main():
    """Main batch processing function."""

    # Setup paths
    base_dir = Path(__file__).resolve().parent
    jobs_dir = base_dir / "job_posting"
    cv_dir = base_dir / "cv"
    outputs_dir = base_dir / "outputs"

    # Find input files
    job_files = sorted(jobs_dir.glob("*.txt"))
    cv_files = sorted(cv_dir.glob("*.txt"))

    if not job_files:
        raise FileNotFoundError(f"No job postings found in: {jobs_dir}")
    if not cv_files:
        raise FileNotFoundError(f"No CV found in: {cv_dir}")

    # Load resume
    resume_text = _read_text(cv_files[0])
    print(f"Using CV: {cv_files[0].name}")
    print(f"Found {len(job_files)} job posting(s)")

    # Create orchestrator
    orchestrator = JobApplicationOrchestrator()

    # Ensure output directory exists
    outputs_dir.mkdir(exist_ok=True)

    # Process each job
    results = []
    for job_file in job_files:
        summary = await process_job(
            orchestrator=orchestrator,
            job_file=job_file,
            resume_text=resume_text,
            outputs_dir=outputs_dir
        )
        results.append(summary)

    # Save batch summary
    batch_path = outputs_dir / "batch_results.json"
    batch_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Print final summary
    print("\n" + "=" * 80)
    print("BATCH SUMMARY")
    print("=" * 80)

    for i, r in enumerate(results, start=1):
        print(
            f"{i}. {r['job_file']}: "
            f"{r['job_title']} @ {r['company']} | "
            f"Score: {r['before_score']:.1f} → {r['after_score']:.1f} "
            f"({r['improvement']:+.1f})"
        )

    print(f"\n✅ Results saved to: {outputs_dir}")
    print(f"   - Batch summary: {batch_path.name}")
    print(f"   - Per-job details: {len(results)} JSON files")


if __name__ == "__main__":
    asyncio.run(main())