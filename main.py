import asyncio
import json
import difflib
from pathlib import Path
from dataclasses import is_dataclass, asdict

from orchestrator import JobApplicationOrchestrator



def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _field(obj, name: str, default=None):
    """Tiny helper: supports dicts + dataclass-ish objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_jsonable(obj):
    """Convert dataclasses / nested stuff to JSON-friendly types."""
    if obj is None:
        return None
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _print_requirements(reqs, title: str):
    print(f"\n--- {title} ---")
    if not reqs:
        print("(none)")
        return
    for i, r in enumerate(reqs, start=1):
        # requirement can be dict or dataclass
        name = _field(r, "name", str(r))
        cat = _field(r, "category", "other")
        print(f"{i}. [{cat}] {name}")


def _print_match_result(match_result, title: str):
    print(f"\n=== {title} ===")
    if match_result is None:
        print("(no match result)")
        return

    overall = _field(match_result, "overall_score")
    must_cov = _field(match_result, "must_have_coverage")
    nice_cov = _field(match_result, "nice_to_have_coverage")

    print(f"Overall score: {overall}")
    print(f"Must-have coverage: {must_cov}")
    print(f"Nice-to-have coverage: {nice_cov}")

    details = _field(match_result, "details", []) or []
    if details:
        print("\n--- Requirement coverage details ---")
        for d in details:
            req = _field(d, "requirement")
            req_name = _field(req, "name", str(req))
            cov = _field(d, "coverage_score", 0.0)
            covered_by = _field(d, "covered_by", []) or []
            # show only first few hits so terminal isn't a novel
            covered_preview = covered_by[:3]
            print(f"- {req_name} | coverage={round(cov, 2)} | evidence={covered_preview}")


def _print_text_block(title: str, text: str, limit: int = 1600):
    print(f"\n=== {title} ===")
    if not text:
        print("(empty)")
        return
    if len(text) <= limit:
        print(text)
        return
    print(text[:limit])
    print("\n... (trimmed)")


def _print_diff(before: str, after: str, title: str = "Resume diff (before -> after)", max_lines: int = 200):
    print(f"\n=== {title} ===")
    if not before or not after:
        print("(diff skipped, missing text)")
        return

    before_lines = before.splitlines()
    after_lines = after.splitlines()

    diff = difflib.unified_diff(
        before_lines,
        after_lines,
        fromfile="resume_before.txt",
        tofile="resume_after.txt",
        lineterm="",
    )

    diff_lines = list(diff)
    if not diff_lines:
        print("(no changes)")
        return

    for line in diff_lines[:max_lines]:
        print(line)
    if len(diff_lines) > max_lines:
        print("\n... (diff trimmed)")


def _print_traces(traces: dict):
    """
    Print traces in a way that's useful but doesn't dump private chain-of-thought.
    We show actions + observations (+ timestamp), so you can still debug the pipeline.
    """
    print("\n=== TRACES (agent steps) ===")
    if not traces:
        print("(no traces)")
        return

    for agent_name, t in traces.items():
        print(f"\n--- {agent_name} ---")
        steps = t.get("steps", []) if isinstance(t, dict) else []
        if not steps:
            print("(no steps)")
            continue

        for s in steps:
            # keep it safe: we print action/observation, not "thought"
            n = s.get("step_number", "?")
            action = s.get("action", "?")
            obs = s.get("observation", "")
            ts = s.get("timestamp", None)
            ts_part = f" @ {ts}" if ts is not None else ""
            print(f"[{n}] {action}{ts_part}")
            if obs:
                print(f"    -> {obs}")


# -------------------------
# main batch runner
# -------------------------

async def main():
    # Important: use script location so it works no matter where you run it from
    base_dir = Path(__file__).resolve().parent
    jobs_dir = base_dir / "job_posting"   # you said: singular folder name
    cv_dir = base_dir / "cv"
    outputs_dir = base_dir / "outputs"

    job_files = sorted(jobs_dir.glob("*.txt"))
    cv_files = sorted(cv_dir.glob("*.txt"))

    if not job_files:
        raise FileNotFoundError(f"No job postings found. Put .txt files into: {jobs_dir}")
    if not cv_files:
        raise FileNotFoundError(f"No CV found. Put at least one .txt file into: {cv_dir}")

    # simple mode: first CV only (enough for the assignment, you can extend later)
    resume_text = _read_text(cv_files[0])
    print(f"Using CV: {cv_files[0].name}")
    print(f"Found job postings: {len(job_files)} files")

    orch = JobApplicationOrchestrator()
    results = []
    outputs_dir.mkdir(exist_ok=True)

    for jf in job_files:
        job_posting = _read_text(jf)

        print("\n" + "=" * 90)
        print(f"RUNNING JOB: {jf.name}")
        print("=" * 90)

        result = await orch.optimize_application(job_posting=job_posting, resume_text=resume_text)

        trace_id = result.get("trace_id")
        profile = result.get("job_profile")
        out = result.get("optimized_resume_output")
        traces = result.get("traces") or {}

        # --- 1) job profile
        print("\n=== TRACE ID ===")
        print(trace_id)

        print("\n=== JOB PROFILE ===")
        print(f"Title:   {_field(profile, 'title')}")
        print(f"Company: {_field(profile, 'company')}")
        _print_requirements(_field(profile, "must_have_requirements", []), "Must-have requirements")
        _print_requirements(_field(profile, "nice_to_have_requirements", []), "Nice-to-have requirements")

        # --- 2) match before/after + explanation
        before = _field(out, "match_result_before")
        after = _field(out, "match_result_after")
        explanation = _field(out, "explanation", "")

        _print_match_result(before, "MATCH BEFORE")
        _print_match_result(after, "MATCH AFTER")
        _print_text_block("EXPLANATION", explanation, limit=1200)

        # --- 3) resume + diff
        optimized_resume = _field(out, "optimized_resume", "")
        _print_text_block("OPTIMIZED RESUME", optimized_resume, limit=1800)
        _print_diff(resume_text, optimized_resume, max_lines=220)

        # --- 4) cover letter + interview prep
        cover_letter = _field(out, "cover_letter", "")
        _print_text_block("COVER LETTER", cover_letter, limit=2200)

        interview = _field(out, "interview_prep")
        questions = _field(interview, "questions", []) or []
        talking_points = _field(interview, "talking_points", []) or []

        print("\n=== INTERVIEW PREP ===")
        print("\nQuestions:")
        for q in questions:
            print("-", q)
        print("\nTalking points:")
        for p in talking_points:
            print("-", p)

        # --- 5) traces
        _print_traces(traces)

        # --- save per-job detailed output (super useful for your report)
        detailed = {
            "job_file": jf.name,
            "trace_id": trace_id,
            "job_profile": _to_jsonable(profile),
            "optimized_resume_output": _to_jsonable(out),
            "traces": _to_jsonable(traces),
        }
        detailed_path = outputs_dir / f"{jf.stem}__{trace_id}.json"
        detailed_path.write_text(json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8")

        # --- summary row for batch results
        summary = {
            "job_file": jf.name,
            "trace_id": trace_id,
            "job_title": _field(profile, "title"),
            "company": _field(profile, "company"),
            "before_score": _field(before, "overall_score"),
            "after_score": _field(after, "overall_score"),
            "improvement": round((_field(after, "overall_score", 0) or 0) - (_field(before, "overall_score", 0) or 0), 2),
            "details_file": str(detailed_path.name),
        }

        print("\n--- SUMMARY (this job) ---")
        print(summary)

        results.append(summary)

    # --- write batch results (this is your easy “deliverables evidence”)
    batch_path = outputs_dir / "batch_results.json"
    batch_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 90)
    print("FINAL RESULTS (all job postings)")
    print("=" * 90)
    for i, r in enumerate(results, start=1):
        print(
            f"{i}. {r['job_file']} | {r['job_title']} @ {r['company']} "
            f"| before={r['before_score']} after={r['after_score']} Δ={r['improvement']} "
            f"| trace={r['trace_id']} | saved={r['details_file']}"
        )

    print(f"\n✅ Saved batch: {batch_path}")
    print(f"✅ Saved per-job details in: {outputs_dir}")


if __name__ == "__main__":
    asyncio.run(main())
