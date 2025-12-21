# Multi-Agent Job Application Optimizer

A multi-agent AI system that optimizes job applications by analyzing postings, tailoring resumes, generating cover letters, and preparing interview materials.

**Author:** Martyna Hajduk, Alec Tuffin

**Course:** Data & AI 6

---
## Project Overview

This system uses 4 collaborative AI agents to help job candidates optimize their applications:

1. **Job Analysis Agent** - Extracts and structures requirements from job postings
2. **Resume Optimizer Agent** - Tailors resumes to match requirements (while maintaining truthfulness!)
3. **Cover Letter Agent** - Generates personalized cover letters
4. **Interview Prep Agent** - Creates likely interview questions and talking points

### Key Features

* Batch processing of multiple job applications  
* Before/after comparison with detailed match scores  
* Truthfulness verification - no invented experience  
* Full execution tracing for debugging and analysis  
* REST API + web interface  
* Uses Ollama for local, free LLM processing

---

## Architecture

### System Flow

```
Job Posting + Resume
        ↓
┌─────────────────────────────────────────┐
│   JobApplicationOrchestrator            │
├─────────────────────────────────────────┤
│                                          │
│   Step 1: Job Analysis Agent            │
│   ├─ Extract requirements                │
│   └─ Categorize: must-have/nice-to-have │
│                                          │
│   Step 2: Baseline Scoring               │
│   └─ Compute initial match score        │
│                                          │
│   Step 3: Resume Optimizer Agent        │
│   ├─ Extract factual allowlist          │
│   ├─ Optimize resume for job            │
│   ├─ Truthfulness check                 │
│   └─ Repair if needed                   │
│                                          │
│   Step 4: Updated Scoring                │
│   └─ Compute new match score            │
│                                          │
│   Step 5: Cover Letter Agent            │
│   └─ Generate personalized letter       │
│                                          │
│   Step 6: Interview Prep Agent          │
│   ├─ Generate questions                 │
│   └─ Create talking points              │
│                                          │
└─────────────────────────────────────────┘
        ↓
Complete Application Package 
```

### Multi-Agent Workflow

```
┌──────────────────┐
│ Job Analysis     │ → Analyzes posting
│ Agent            │ → Extracts structured requirements
└────────┬─────────┘
         │
         ├─────────────────────────────────┐
         ↓                                 ↓
┌──────────────────┐              ┌──────────────┐
│ Resume Optimizer │              │   Scoring    │
│ Agent            │ ←───────────→│   Engine     │
└────────┬─────────┘              └──────────────┘
         │
         ├────────────────────┬────────────────┐
         ↓                    ↓                ↓
┌──────────────┐    ┌──────────────┐  ┌──────────────┐
│ Cover Letter │    │  Interview   │  │   Tracing    │
│    Agent     │    │  Prep Agent  │  │   System     │
└──────────────┘    └──────────────┘  └──────────────┘
```

---

## Installation

### Prerequisites

- Python 3.11+
- Ollama (running locally)

### Step 1: Clone the repository

### Step 2: Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```


---

## Usage

### Option 1: Batch Processing (CLI)

#### Step 1
Place your files in the appropriate directories (if you want to run it in batch):

```bash
# Your resume
cp your_resume.txt cv/cv.txt

# Job postings
cp job1.txt job_posting/
cp job2.txt job_posting/
```
#### Step 2
Process all job postings at once:

```bash
python main.py
```

**Output:**
- Console summary with scores
- Detailed JSON files in `outputs/` directory
- `batch_results.json` with overall summary

**Example output:**
```
Using CV: cv_martyna_hajduk.txt
Found 5 job posting(s)

================================================================================
PROCESSING: job1.txt
================================================================================

Trace ID: 1d104fc8-a32e-4ee6-ab2f-ac2f90f066d2

=== JOB PROFILE ===
Title: Analytics Engineer
Company: Lighthouse

--- Must-have Requirements ---
1. [experience] Experience in Business Intelligence, Data Engineering, or Analytics
2. [hard_skill] Advanced proficiency in SQL and experience working with large-scale datasets
3. [hard_skill] Hands-on experience with BI/visualization tools (Looker, Retool, Tableau, Power BI, or similar)
4. [hard_skill] Familiarity with ETL tools and pipeline orchestration (Airflow, dbt, Fivetran)

--- Nice-to-have Requirements ---
1. [experience] Experience with Python
2. [experience] Experience with BigQuery, Tinybird, or Google Cloud Platform (GCP)
3. [education] Knowledge of customer onboarding/support/account management processes

=== MATCH BEFORE ===
Overall score: 27.1
Must-have coverage: 36.7%
Nice-to-have coverage: 4.8%

=== MATCH AFTER ===
Overall score: 33.5
Must-have coverage: 45.2%
Nice-to-have coverage: 8.1%

📊 Improvement: +6.4 points

=== OPTIMIZED RESUME ===
MARTYNA HAJDUK
POWER BI DEVELOPER

SUMMARY
Motivated and detail-oriented Applied Computer Science student with hands-on experience in
Business Intelligence and data analytics. Skilled in developing Power BI dashboards, working with
SQL-based data warehouses, and applying analytical techniques to deliver actionable insights.

EDUCATION
Karel de Grote University of Applied Sciences and Arts
Bachelor's in Applied Computer Science (English Program)
Antwerp, Belgium
Sep 2023 - Jun 2026

PROFESSIONAL EXPERIENCE
Power BI Developer | Gosselin Group, Antwerp, Belgium | Sep 2025 - Present
Develop and maintain dashboards and reports in Power BI to support data-driven decision-making,
collaborate with the BI team on testing and documentation, and gain hands-on experience in data
warehousing, SQL analysis, and business intelligence workflows.

Logistics & Administrative Assistant | Gosselin Group, Antwerp, Belgium | Jul 2025 - Present
Assist in coordinating transport planning and trip logistics, maintain accurate transport and CRM
records, and support internal communication and documentation to ensure smooth daily operations.

TECHNICAL SKILLS
Programming Languages: Java, JavaScript, Python, C, SQL
Data Analysis & Machine Learning: Pandas, Scikit-learn, Apache Spark, Power BI Desktop
Databases: PostgreSQL, MongoDB, Neo4j
... (truncated, 1245 total chars)

=== COVER LETTER ===
Dear Hiring Manager at Lighthouse,

I am excited to apply for the Analytics Engineer position at Lighthouse, where I can leverage 
my skills in Business Intelligence and data analytics to drive insights-driven decision-making. 
As a motivated and detail-oriented Applied Computer Science student with hands-on experience 
in Power BI development, I am confident that my expertise will be a valuable asset to your team.

In my current role as Power BI Developer at Gosselin Group, I have developed and maintained 
dashboards and reports in Power BI to support data-driven decision-making. This experience has 
given me a strong foundation in working with SQL-based data warehouses, applying analytical 
techniques, and collaborating with teams on testing and documentation. Additionally, my work 
as Logistics & Administrative Assistant has honed my skills in coordination, record-keeping, 
and internal communication.

I am particularly drawn to Lighthouse's commitment to using data-driven insights to drive 
business decisions. As someone who is passionate about analytics and eager to learn, I believe 
that this role would be an excellent opportunity for me to grow professionally while contributing 
to the company's success.

Thank you for considering my application. I would welcome the opportunity to discuss how my 
skills and experience align with Lighthouse's needs.

Sincerely,
MARTYNA HAJDUK

=== INTERVIEW PREP ===

Questions:
  - Can you walk us through your experience with Power BI and how you've applied it in previous roles?
  - How do you approach data visualization and storytelling when working with large-scale datasets?
  - What ETL tools have you used in the past, and how did you orchestrate pipelines for data processing?
  - In what ways have you utilized SQL to analyze and manipulate large datasets?
  - Can you describe a time when you had to troubleshoot an issue with a BI/visualization tool? How did you resolve it?
  - How do you stay up-to-date with the latest trends and tools in Business Intelligence and Data Engineering?
  - Have you worked with any cloud-based platforms or BigQuery? If so, can you share some insights on your experience?
  - Can you give an example of a project where you had to collaborate with stakeholders to develop a data-driven solution?

Talking Points:
  - Emphasize hands-on experience with Power BI and ability to develop dashboards and reports
  - Highlight proficiency in SQL and working with large-scale datasets
  - Mention familiarity with ETL tools, such as Airflow or dbt, for pipeline orchestration
  - Showcase analytical skills by discussing data visualization and storytelling approaches
  - Share a specific example of troubleshooting an issue with a BI/visualization tool
  - Demonstrate knowledge of the latest trends and tools in Business Intelligence and Data Engineering
  - If applicable, discuss experience working with cloud-based platforms or BigQuery
  - Emphasize ability to collaborate with stakeholders to develop data-driven solutions

================================================================================
PROCESSING: job2.txt
================================================================================

[... similar output for remaining jobs ...]

================================================================================
BATCH SUMMARY
================================================================================
1. job1.txt: Analytics Engineer @ Lighthouse | Score: 27.1 → 33.5 (+6.4)
2. job2.txt: Data Analyst @ TechCorp | Score: 42.3 → 48.7 (+6.4)
3. job3.txt: BI Developer @ DataInsights | Score: 51.2 → 56.8 (+5.6)
4. job4.txt: Junior Data Engineer @ StartupXYZ | Score: 38.9 → 44.1 (+5.2)
5. job5.txt: Analytics Specialist @ FinanceGroup | Score: 29.4 → 35.7 (+6.3)

Results saved to: /path/to/outputs
   - Batch summary: batch_results.json
   - Per-job details: 5 JSON files
```


### Option 2: Web Interface - API Server

Start the FastAPI server:
```bash
uvicorn api:app --reload --port 8000
```

The web app will be available running on the http://127.0.0.1:8000.

![img.png](static/img.png)

You can add your CV and multiple job postings at the same time.

**Example output:**
add

---

## Project Structure

```
ai-agents/
├── agents/                          # Agent implementations
│   ├── __init__.py
│   ├── base.py                      # BaseAgent with tracing
│   ├── job_analysis_agent.py        # Job Analysis Agent
│   ├── resume_optimizer_agent.py    # Resume Optimizer Agent
│   ├── cover_letter_agent.py        # Cover Letter Agent
│   └── interview_prep_agent.py      # Interview Prep Agent
│
├── cv/                              # Resume files
│   └── cv.txt                       # Your resume
│
├── job_posting/                     # Job posting files
│   ├── job1.txt
│   ├── job2.txt
│   └── ...
│
├── outputs/                         # Generated results
│   ├── job1__<trace-id>.json        # Detailed results per job
│   └── batch_results.json           # Summary of all jobs
│
├── static/                          # Web interface
│   └── index.html
│
├── test/                            # Tests
│   ├── testconf.py
│   ├── test.py
│   └── test.http
│
├── api.py                           # FastAPI application
├── llm_client.py                    # LLM provider abstraction
├── logger.py                        # Structured logging
├── main.py                          # CLI batch processing
├── memory.py                        # Shared memory for agents
├── models.py                        # Pydantic data models
├── orchestrator.py                  # Main orchestration logic
├── prompts.py                       # LLM prompts
├── scoring.py                       # Match scoring algorithm
├── tracing.py                       # Execution tracing
├── requirements.txt                 # Python dependencies
├── .env                             # Configuration
└── README.md                        # This file
```

---

## Agent Details

### 1. Job Analysis Agent (`agents/job_analysis_agent.py`)

**Purpose:** Extracts structured information from job postings.

**Process:**
1. Reads job posting text
2. Uses LLM to extract:
   - Job title
   - Company name
   - Seniority level
   - Must-have requirements
   - Nice-to-have requirements
3. Categorizes requirements by type:
   - `experience` - work experience requirements
   - `hard_skill` - technical skills
   - `soft_skill` - interpersonal skills
   - `education` - degrees, certifications

**Output:**
```python
JobProfile(
    title="Analytics Engineer",
    company="Lighthouse",
    seniority="2-4 years",
    must_have_requirements=[
        Requirement(
            name="Advanced SQL proficiency",
            category="hard_skill",
            must_have=True
        ),
        ...
    ],
    nice_to_have_requirements=[...]
)
```

**Tracing:** Logs all extraction steps for debugging.

---

### 2. Resume Optimizer Agent (`agents/resume_optimizer_agent.py`)

**Purpose:** Optimizes resume to match job requirements while maintaining truthfulness.

**Multi-Step Process:**

**Step 1: Extract Facts Allowlist**
- Parses original resume
- Extracts factual claims (dates, companies, schools, skills)
- Creates truthfulness baseline

```python
facts_allowlist = [
    "Power BI Developer at Gosselin Group",
    "Karel de Grote University Sep 2023 - Jun 2026",
    "Developed dashboards in Power BI",
    ...
]
```

**Step 2: Optimize Resume**
- LLM rewrites resume to highlight relevant experience
- Guided by job requirements
- Constrained by facts allowlist

**Step 3: Truthfulness Check**
- Validates optimized resume against allowlist
- Flags any invented claims:
  - Fake job titles
  - Incorrect dates
  - Skills not in original
  - Made-up achievements

**Step 4: Repair (if needed)**
- If violations detected, re-runs optimization
- Removes or corrects false claims

**Step 5: Coverage Repair**
- Checks if important keywords were dropped
- Restores them if match score decreased

**Output:**
```python
OptimizedResumeOutput(
    optimized_resume="XYZ\n...",
    explanation="Emphasized Power BI experience...",
    match_result_before=MatchResult(...),
    match_result_after=MatchResult(...)
)
```

**Key Innovation:** The truthfulness verification ensures ethical optimization - AI agent won't invent non-existing facts!

---

### 3. Cover Letter Agent (`agents/cover_letter_agent.py`)

**Purpose:** Generates personalized cover letters.

**Process:**
1. Analyzes job profile requirements
2. Reviews optimized resume for relevant experience
3. Structures letter:
   - Opening: Express interest and fit
   - Body: Highlight 2-3 key qualifications
   - Closing: Call to action

**Output:**
```
Dear Hiring Manager at Lighthouse,

I am excited to apply for the Analytics Engineer position at Lighthouse, 
where I can leverage my skills in Business Intelligence and data analytics 
to drive insights-driven decision-making.

In my current role as Power BI Developer at Gosselin Group, I have developed 
and maintained dashboards and reports...

[2-3 more paragraphs]

Sincerely,
XYZ
```

**Customization:** Each letter is unique and tailored to the specific job.

---

### 4. Interview Prep Agent (`agents/interview_prep_agent.py`)

**Purpose:** Prepares candidates for interviews.

**Process:**
1. Predicts likely questions based on job requirements
2. Identifies candidate's strengths from resume
3. Generates 8-12 questions
4. Creates 6-10 talking points

**Output:**
```python
InterviewPrep(
    questions=[
        "Can you walk us through your experience with Power BI?",
        "How do you approach data visualization?",
        "Describe a time you optimized a dashboard for performance.",
        ...
    ],
    talking_points=[
        "Emphasize hands-on Power BI development experience",
        "Highlight SQL proficiency with real examples",
        "Discuss collaboration with BI team",
        ...
    ]
)
```

---

## Configuration

### Environment Variables

Your `.env` file:

```env
# LLM Provider Configuration

# Ollama (Local LLM)
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3
LLM_TEMPERATURE=0.2

# Application Settings

# Logging
LOG_PATH=outputs/run_logs.jsonl
LOG_LEVEL=INFO

# Resume Optimization Settings
ENABLE_REFLECTION=1           # Enable truthfulness checking
REFLECTION_MAX_ATTEMPTS=1     # Max repair attempts
```

### What You Need

**Only Ollama is required:**
1. Download from https://ollama.com/download
2. Install and start: `ollama serve`
3. Pull the model: `ollama pull llama3`
4. Verify: `curl http://localhost:11434`

---

## Example Results

### Job 1: Analytics Engineer at Lighthouse

**Match Scores:**
```
Before Optimization:
├─ Overall Score: 27.1
├─ Must-have Coverage: 36.7%
└─ Nice-to-have Coverage: 4.8%

After Optimization:
├─ Overall Score: 33.5
├─ Must-have Coverage: 45.2%
└─ Nice-to-have Coverage: 8.1%

Improvement: +6.4 points
```

**Optimized Resume Highlights:**
```
MARTYNA HAJDUK
POWER BI DEVELOPER | JUNIOR DATA & BI ANALYST

SUMMARY
Motivated Applied Computer Science student with hands-on experience 
in Business Intelligence and data analytics. Skilled in developing 
Power BI dashboards, working with SQL-based data warehouses, and 
applying analytical techniques.

EXPERIENCE
Power BI Developer | Gosselin Group
- Developed and maintained dashboards and reports in Power BI
- Collaborated with BI team on testing and documentation
- Gained hands-on experience in data warehousing and SQL analysis
```

**Generated Cover Letter (excerpt):**
```
Dear Hiring Manager at Lighthouse,

I am excited to apply for the Analytics Engineer position at Lighthouse, 
where I can leverage my skills in Business Intelligence and data analytics 
to drive insights-driven decision-making.

In my current role as Power BI Developer at Gosselin Group, I have developed 
and maintained dashboards and reports in Power BI to support data-driven 
decision-making. This experience has given me a strong foundation in working 
with SQL-based data warehouses and applying analytical techniques...
```

**Interview Questions Generated:**
1. Can you walk us through your experience with Power BI?
2. How do you approach data visualization and storytelling?
3. What ETL tools have you used in the past?
4. Describe a time you had to troubleshoot a BI tool issue
5. How do you stay up-to-date with BI trends?

### Detailed Output Files

Each job generates a JSON file in `outputs/`:

```json
{
  "job_file": "job1.txt",
  "trace_id": "1d104fc8-a32e-4ee6-ab2f-ac2f90f066d2",
  "job_profile": {...},
  "match_before": {...},
  "optimized_resume_output": {...},
  "match_after": {...},
  "cover_letter": "...",
  "interview_prep": {...},
  "traces": {
    "job_analysis": {
      "agent": "job_analysis",
      "total_steps": 2,
      "steps": [...]
    },
    "resume_optimizer": {
      "agent": "resume_optimizer",
      "total_steps": 7,
      "steps": [
        {
          "step_number": 1,
          "thought": "Compute baseline match score",
          "action": "compute_match_before",
          "observation": "Original length: 1312 chars"
        },
        ...
      ]
    }
  }
}
```

---

## Key Classes

### Base Agent (`agents/base.py`)
`BaseAgent` is the common base for all agents. It handles retries when the LLM fails (waits 0.4 -> 0.8 -> 1.6 seconds), timeouts, error handling, and step-by-step tracing (ReAct-style). Thanks to this, every agent only needs to implement its own `run()` logic, and all LLM calling + recovery is reused.

---

### Shared Memory (`memory.py`)
`SharedMemory` is a shared notebook for agents. Instead of agents calling each other directly, they write/read data here. It is separated per `trace_id` so runs don’t mix. Typical flow: Job Analysis writes `job_profile` -> Resume Optimizer reads it and writes optimized resume/results -> Cover Letter and Interview Prep read what they need.

---

### Orchestrator (`orchestrator.py`)
The `Orchestrator` is the workflow manager. It runs agents in the right order and handles dependencies: Job Analysis -> baseline score -> resume optimization -> updated score -> cover letter -> interview prep. It creates memory for each run, initializes agents, stops on errors, and returns one final output with results + traces.

---

### Scoring Engine (`scoring.py`)
This module scores the resume match using a fast, repeatable method: it checks keyword/token overlap and gives a small bonus for partial matches. It also extracts evidence snippets from the resume. Final score is weighted: must-haves 70%, nice-to-haves 30%. It does not use an LLM so results stay consistent and explainable.

---

### Tracing System (`tracing.py`)
Tracing is the “recording” of what the agents did. Each step is saved (action + result + time + `trace_id`) so you can debug, understand why something happened, and audit the process later.

---

### Logger (`logger.py`)
The logger writes structured logs (JSON). This makes it easy to search by `trace_id`, filter by severity, and analyze runs in tools like ELK/Datadog. Useful for debugging and monitoring.

---

### LLM Client (`llm_client.py`)
The LLM client is a wrapper around different providers (like Ollama or OpenAI). Agents call one interface for text and JSON, so switching models/providers doesn’t require changing agent code. It keeps consistent error/timeout behavior.

---

### Models (`models.py`)
This file defines the data structures (Pydantic) used across the system. Pydantic validates data and makes JSON output reliable. Important models include `JobProfile`, `JobRequirement`, `MatchResult`, `OptimizedResumeOutput`, and `InterviewPrep`.

---

## Testing

The project includes comprehensive unit, integration, and evaluation tests to ensure reliability and correctness.
Tests use `DummyLLM` (from `conftest.py`) instead of real Ollama, because then tests run in seconds instead of minutes, same inputs always produce same outputs, works offline, no Ollama needed
and can simulate errors, edge cases, malformed responses.


### Tests

#### 1. Unit Tests

**`test_unit_compute_match_scores_and_evidence`** - Tests scoring algorithm with perfect match (100% coverage) and verifies evidence snippets are extracted correctly.

**`test_unit_compute_match_partial_weighting`** - Tests weighted scoring (70% must-have, 30% nice-to-have) with partial match where nice-to-have requirements are missing.

#### 2. Integration Tests

**`test_integration_job_analysis_schema_repair`** - Tests Job Analysis Agent's automatic error recovery when LLM returns broken JSON schema by requesting repair.

**`test_integration_resume_optimizer_preserves_header`** - Tests Resume Optimizer's ability to preserve name and contact info at the top during optimization.

#### 3. Evaluation Tests

**`test_eval_golden_pipeline_does_not_decrease_score`** - Critical test ensuring optimization never makes score worse by running full pipeline and verifying match_after ≥ match_before.

**`test_eval_truthfulness_violation_triggers_repair`** - Tests ethical constraint by verifying that invented facts (like "increased revenue by 300%") are detected and removed through repair process.


### Running Tests

#### Run all tests:
```bash
cd test
pytest -q
pytest test.py -v
```

#### Run specific test:
```bash
pytest test.py::TestAllAgentProject::test_unit_compute_match_scores_and_evidence -v
```

#### Run with coverage report:
```bash
pytest test.py --cov=agents --cov=scoring --cov=orchestrator --cov-report=html
```
