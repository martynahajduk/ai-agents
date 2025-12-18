import asyncio
import json
import difflib
from pathlib import Path
from dataclasses import is_dataclass, asdict

from orchestrator import JobApplicationOrchestrator
from dotenv import load_dotenv
load_dotenv()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _field(obj, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_jsonable(obj):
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
            n = s.get("step_number", "?")
            action = s.get("action", "?")
            obs = s.get("observation", "")
            ts = s.get("timestamp", None)
            ts_part = f" @ {ts}" if ts is not None else ""
            print(f"[{n}] {action}{ts_part}")
            if obs:
                print(f"    -> {obs}")


def _computed_explanation(before, after) -> str:
    if before is None or after is None:
        return ""
    b_overall = _field(before, "overall_score")
    a_overall = _field(after, "overall_score")
    b_must = _field(before, "must_have_coverage")
    a_must = _field(after, "must_have_coverage")
    b_nice = _field(before, "nice_to_have_coverage")
    a_nice = _field(after, "nice_to_have_coverage")

    try:
        delta = (a_overall or 0) - (b_overall or 0)
        return (
            f"Match score changed from {b_overall} to {a_overall} ({delta:+.2f}). "
            f"Must-have coverage: {b_must} → {a_must}. "
            f"Nice-to-have coverage: {b_nice} → {a_nice}."
        )
    except Exception:
        return ""


async def main():
    base_dir = Path(__file__).resolve().parent
    jobs_dir = base_dir / "job_posting"
    cv_dir = base_dir / "cv"
    outputs_dir = base_dir / "outputs"

    job_files = sorted(jobs_dir.glob("*.txt"))
    cv_files = sorted(cv_dir.glob("*.txt"))

    if not job_files:
        raise FileNotFoundError(f"No job postings found in: {jobs_dir}")
    if not cv_files:
        raise FileNotFoundError(f"No CV found in: {cv_dir}")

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

        print("\n=== TRACE ID ===")
        print(trace_id)

        print("\n=== JOB PROFILE ===")
        print(f"Title:   {_field(profile, 'title')}")
        print(f"Company: {_field(profile, 'company')}")
        _print_requirements(_field(profile, "must_have_requirements", []), "Must-have requirements")
        _print_requirements(_field(profile, "nice_to_have_requirements", []), "Nice-to-have requirements")

        before = result.get("match_before") or _field(out, "match_result_before")
        after = result.get("match_after") or _field(out, "match_result_after")

        _print_match_result(before, "MATCH BEFORE")
        _print_match_result(after, "MATCH AFTER")

        explanation = _computed_explanation(before, after) or _field(out, "explanation", "")
        _print_text_block("EXPLANATION", explanation, limit=1200)

        # ✅ FIX: your output field is optimized_resume_text
        optimized_resume = _field(out, "optimized_resume_text") or _field(out, "optimized_resume", "")
        _print_text_block("OPTIMIZED RESUME", optimized_resume, limit=1800)
        _print_diff(resume_text, optimized_resume, max_lines=220)

        cover_letter = result.get("cover_letter") or _field(out, "cover_letter", "")
        _print_text_block("COVER LETTER", cover_letter, limit=2200)

        interview = result.get("interview_prep") or _field(out, "interview_prep")
        questions = []
        talking_points = []

        if isinstance(interview, dict):
            questions = interview.get("questions", []) or []
            talking_points = interview.get("talking_points", []) or []
        else:
            questions = _field(interview, "questions", []) or []
            talking_points = _field(interview, "talking_points", []) or []

        print("\n=== INTERVIEW PREP ===")
        print("\nQuestions:")
        if questions:
            for q in questions:
                print("-", q)
        else:
            print("(empty)")

        print("\nTalking points:")
        if talking_points:
            for p in talking_points:
                print("-", p)
        else:
            print("(empty)")

        _print_traces(traces)

        detailed = {
            "job_file": jf.name,
            "trace_id": trace_id,
            "job_profile": _to_jsonable(profile),
            "optimized_resume_output": _to_jsonable(out),
            "match_before": _to_jsonable(before),
            "match_after": _to_jsonable(after),
            "cover_letter": _to_jsonable(cover_letter),
            "interview_prep": _to_jsonable(interview),
            "traces": _to_jsonable(traces),
            "explanation": explanation,
        }
        detailed_path = outputs_dir / f"{jf.stem}__{trace_id}.json"
        detailed_path.write_text(json.dumps(detailed, indent=2, ensure_ascii=False), encoding="utf-8")

        before_score = _field(before, "overall_score")
        after_score = _field(after, "overall_score")
        improvement = round((after_score or 0) - (before_score or 0), 2)

        summary = {
            "job_file": jf.name,
            "trace_id": trace_id,
            "job_title": _field(profile, "title"),
            "company": _field(profile, "company"),
            "before_score": before_score,
            "after_score": after_score,
            "improvement": improvement,
            "details_file": str(detailed_path.name),
        }

        print("\n--- SUMMARY (this job) ---")
        print(summary)

        results.append(summary)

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

    print(f"\nSaved batch: {batch_path}")
    print(f"Saved per-job details in: {outputs_dir}")


if __name__ == "__main__":
    asyncio.run(main())
