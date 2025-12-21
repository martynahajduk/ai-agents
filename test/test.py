import pytest
from fastapi.testclient import TestClient

import api
from scoring import compute_match
from agents.job_analysis_agent import JobAnalysisAgent
from agents.resume_optimizer_agent import ResumeOptimizerAgent
from memory import SharedMemory
from orchestrator import JobApplicationOrchestrator
from models import JobProfile, JobRequirement


class TestAllAgentProject:
    #unit
    def test_unit_compute_match_scores_and_evidence(self):
        job_profile = {
            "title": "Analytics Engineer",
            "company": "Lighthouse",
            "must_have_requirements": [
                {"name": "SQL", "category": "hard_skill", "must_have": True},
                {"name": "Power BI", "category": "hard_skill", "must_have": True},
            ],
            "nice_to_have_requirements": [
                {"name": "Python", "category": "hard_skill", "must_have": False},
            ],
        }

        resume = "\n".join(
            [
                "MARTYNA HAJDUK",
                "martyna.hajduk@example.com",
                "",
                "- Built dashboards in Power BI",
                "- Wrote advanced SQL queries",
                "- Automated ETL checks with Python",
            ]
        )

        result = compute_match(job_profile, resume)

        assert result.must_have_coverage == 100.0
        assert result.nice_to_have_coverage == 100.0
        assert result.overall_score == 100.0
        assert any(d.covered_by for d in result.details)

    #unit
    def test_unit_compute_match_partial_weighting(self):
        job_profile = {
            "title": "Analytics Engineer",
            "company": "Lighthouse",
            "must_have_requirements": [
                {"name": "SQL", "category": "hard_skill", "must_have": True},
                {"name": "Power BI", "category": "hard_skill", "must_have": True},
            ],
            "nice_to_have_requirements": [
                {"name": "Python", "category": "hard_skill", "must_have": False},
            ],
        }

        resume = "\n".join(
            [
                "MARTYNA HAJDUK",
                "martyna.hajduk@example.com",
                "",
                "- Built dashboards in Power BI",
                "- Wrote advanced SQL queries",
            ]
        )

        result = compute_match(job_profile, resume)

        assert result.must_have_coverage == 100.0
        assert result.nice_to_have_coverage == 0.0
        assert result.overall_score == 70.0
        assert len(result.details) == 3

    #integration
    @pytest.mark.asyncio
    async def test_integration_job_analysis_schema_repair(self, dummy_llm_factory):
        llm = dummy_llm_factory(
            chat_json=[
                {
                    "title": "Analytics Engineer",
                    "company": "Lighthouse",
                    "seniority": None,
                    "must_have": "SQL",
                    "nice_to_have": [],
                },
                {
                    "title": "Analytics Engineer",
                    "company": "Lighthouse",
                    "seniority": None,
                    "must_have": [{"name": "SQL", "category": "hard_skill"}],
                    "nice_to_have": [{"name": "Python", "category": "hard_skill"}],
                },
            ]
        )

        mem = SharedMemory(trace_id="t-integration")
        agent = JobAnalysisAgent(llm=llm, memory=mem, trace_id="t-integration")

        out = await agent.run(job_posting="We need SQL and Python.")
        profile = out["result"]
        trace = out["trace"]

        assert profile.title == "Analytics Engineer"
        assert profile.must_have_requirements[0].name == "SQL"
        assert any(step["action"] == "schema_repair" for step in trace["steps"])

    #integration
    @pytest.mark.asyncio
    async def test_integration_resume_optimizer_preserves_header(self, dummy_llm_factory):
        original_resume = "\n".join(
            [
                "MARTYNA HAJDUK",
                "martyna.hajduk@example.com",
                "",
                "SUMMARY",
                "- SQL",
                "- Power BI",
            ]
        )

        job_profile = JobProfile(
            title="Analytics Engineer",
            company="Lighthouse",
            seniority=None,
            must_have_requirements=[
                JobRequirement(name="SQL", category="hard_skill", must_have=True),
                JobRequirement(name="Power BI", category="hard_skill", must_have=True),
            ],
            nice_to_have_requirements=[JobRequirement(name="Python", category="hard_skill", must_have=False)],
        )

        llm = dummy_llm_factory(
            chat_json=[
                {
                    "identity": {"name": "Martyna Hajduk"},
                    "education": [],
                    "experience": [],
                    "projects": [],
                    "skills": ["SQL", "Power BI"],
                    "tools": [],
                    "languages": [],
                    "certifications": [],
                    "other": [],
                },
                {"has_violations": False, "violations": []},
            ],
            chat=[
                "MARTYNA HAJDUK\n\nSUMMARY\n- SQL\n- Power BI\n- Python\n"
            ],
        )

        mem = SharedMemory(trace_id="t-ro-1")
        agent = ResumeOptimizerAgent(llm=llm, memory=mem, trace_id="t-ro-1")

        out = await agent.run(job_profile=job_profile, resume_text=original_resume)
        optimized = out["result"].optimized_resume

        lines = optimized.splitlines()
        assert lines[0].strip() == "MARTYNA HAJDUK"
        assert lines[1].strip() == "martyna.hajduk@example.com"


    #eval
    @pytest.mark.asyncio
    async def test_eval_golden_pipeline_does_not_decrease_score(self, dummy_llm_factory):
        resume = "\n".join(
            [
                "MARTYNA HAJDUK",
                "martyna.hajduk@example.com",
                "",
                "- SQL reporting",
                "- Power BI dashboards",
            ]
        )

        llm = dummy_llm_factory(
            chat=[
                "MARTYNA HAJDUK\nmartyna.hajduk@example.com\n\nSUMMARY\nSQL + Power BI + Python\n\nEXPERIENCE\n- ...\n",
                "Dear Lighthouse team,\nI have strong SQL and Power BI experience...\n",
            ],
            chat_json=[
                {
                    "title": "Analytics Engineer",
                    "company": "Lighthouse",
                    "seniority": None,
                    "must_have": [{"name": "SQL", "category": "hard_skill"}, {"name": "Power BI", "category": "hard_skill"}],
                    "nice_to_have": [{"name": "Python", "category": "hard_skill"}],
                },
                {
                    "identity": {"name": "Martyna Hajduk"},
                    "education": [],
                    "experience": [],
                    "projects": [],
                    "skills": ["SQL", "Power BI"],
                    "tools": [],
                    "languages": [],
                    "certifications": [],
                    "other": [],
                },
                {"has_violations": False, "violations": []},
                {"questions": ["Tell me about SQL"], "talking_points": ["Power BI dashboards"]},
            ],
        )

        orch = JobApplicationOrchestrator.__new__(JobApplicationOrchestrator)
        orch.llm = llm

        res = await orch.optimize_application(job_posting="Need SQL, Power BI, Python", resume_text=resume)

        assert res["match_after"].overall_score >= res["match_before"].overall_score
        assert "optimized_resume_output" in res
        assert "cover_letter" in res
        assert "interview_prep" in res

    #eval
    @pytest.mark.asyncio
    async def test_eval_truthfulness_violation_triggers_repair(self, dummy_llm_factory):
        original_resume = "\n".join(
            [
                "MARTYNA HAJDUK",
                "martyna.hajduk@example.com",
                "",
                "EXPERIENCE",
                "- Built dashboards in Power BI",
                "- Wrote SQL queries",
            ]
        )

        job_profile = JobProfile(
            title="Analytics Engineer",
            company="Lighthouse",
            seniority=None,
            must_have_requirements=[JobRequirement(name="SQL", category="hard_skill", must_have=True)],
            nice_to_have_requirements=[],
        )

        llm = dummy_llm_factory(
            chat_json=[
                {
                    "identity": {"name": "Martyna Hajduk"},
                    "education": [],
                    "experience": [],
                    "projects": [],
                    "skills": ["SQL", "Power BI"],
                    "tools": [],
                    "languages": [],
                    "certifications": [],
                    "other": [],
                },
                {"has_violations": True, "violations": ["Invented metric: increased revenue by 300%"]},
            ],
            chat=[
                "MARTYNA HAJDUK\n\nSUMMARY\nIncreased revenue by 300%\nEXPERIENCE\n- SQL\n",
                "MARTYNA HAJDUK\n\nSUMMARY\nData-driven analytics\nEXPERIENCE\n- SQL\n",
            ],
        )

        mem = SharedMemory(trace_id="t-eval-1")
        agent = ResumeOptimizerAgent(llm=llm, memory=mem, trace_id="t-eval-1")

        out = await agent.run(job_profile=job_profile, resume_text=original_resume)
        optimized = out["result"].optimized_resume
        trace = out["trace"]

        assert "300%" not in optimized
        assert any(step["action"] == "repair_resume" for step in trace["steps"])
