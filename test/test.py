# import asyncio
# from orchestrator import JobApplicationOrchestrator
#
# if __name__ == "__main__":
#     orch = JobApplicationOrchestrator()
#
#     job_posting = """About the job
# Who are we?
#
# Amaris Consulting is an independent technology consulting firm providing guidance and solutions to businesses. With more than 1,000 clients across the globe, we have been rolling out solutions in major projects for over a decade – this is made possible by an international team of 7,600 people spread across 5 continents and more than 60 countries. Our solutions focus on four different Business Lines: Information System & Digital, Telecom, Life Sciences and Engineering. We’re focused on building and nurturing a top talent community where all our team members can achieve their full potential. Amaris is your steppingstone to cross rivers of change, meet challenges and achieve all your projects with success.
#
# At Amaris, we strive to provide our candidates with the best possible recruitment experience. We like to get to know our candidates, challenge them, and be able to give them proper feedback as quickly as possible. Here's what our recruitment process looks like:
#
# Brief Call: Our process typically begins with a brief virtual/phone conversation to get to know you! The objective? Learn about you, understand your motivations, and make sure we have the right job for you!
#
# Interviews (the average number of interviews is 3 - the number may vary depending on the level of seniority required for the position). During the interviews, you will meet people from our team: your line manager of course, but also other people related to your future role. We will talk in depth about you, your experience, and skills, but also about the position and what will be expected of you. Of course, you will also get to know Amaris: our culture, our roots, our teams, and your career opportunities!
#
# Case study: Depending on the position, we may ask you to take a test. This could be a role play, a technical assessment, a problem-solving scenario, etc.
#
# We look forward to meeting you!
#
# Job Description
#
# Are you a skilled BI Engineer ready for your next challenge? Amaris Consulting is seeking a motivated individual with a strong background in Business Intelligence to join our Data & AI Center of Excellence in Brussels.
#
# Your Responsibilities:
# - Design and develop interactive dashboards and reports using BI tools (e.g., Tableau, Power BI).
# - Create and optimize ETL pipelines to consolidate data from various sources into a centralized data warehouse.
# - Work with data architects and engineers to design data models that facilitate efficient reporting and analysis.
# - Monitor and enhance BI solutions to ensure optimal performance and data accuracy.
# - Collaborate with business teams to understand their requirements and translate them into technical specifications.
#
# Your Profile:
# - Master's degree in Computer Science, Information Systems, or a related field.
# - Proficiency in SQL and experience with BI tools such as Tableau or Power BI.
# - Solid understanding of ETL processes and data warehousing concepts.
# - Excellent analytical, problem-solving, and communication skills.
# - Familiarity with modern data visualization best practices and dashboard design.
# - Experience with cloud platforms (AWS, Azure, or GCP).
# - Strong communication and presentation skills.
# """
#
#     resume = """MARTYNA HAJDUK
# POWER BI DEVELOPER | JUNIOR DATA & BI ANALYST
# Antwerp, Belgium
# +32 490 36 87 99
# hajdukmartyna@interia.pl
# LinkedIn: /in/martyna-hajduk-719771331
# GitHub: /martynahajduk
#
# SUMMARY
# Motivated and detail-oriented Applied Computer Science student with hands-on experience in Business Intelligence and data analytics. Skilled in developing Power BI dashboards, working with SQL-based data warehouses, and applying analytical techniques to deliver actionable insights.
#
# EDUCATION
# Bachelor’s in Applied Computer Science (English Program)
# Karel de Grote University of Applied Sciences and Arts, Antwerp, Belgium
# Sep 2023 - Jun 2026
#
# PROFESSIONAL EXPERIENCE
# Power BI Developer – Gosselin Group, Antwerp, Belgium (Sep 2025 - Present)
# Develop and maintain dashboards and reports in Power BI to support data-driven decision-making, collaborate with the BI team on testing and documentation.
#
# TECHNICAL SKILLS
# Programming Languages: Java, JavaScript, Python, C, SQL
# Data Visualization: Power BI Desktop, Matplotlib
# Data: ETL basics, data modeling, warehousing concepts
# Cloud: Azure (basic)
# """
#
#     result = asyncio.run(orch.optimize_application(job_posting=job_posting, resume_text=resume))
#
#     print("=== Trace ID ===")
#     print(result["trace_id"])
#
#     print("\n=== Job profile ===")
#     print(result["job_profile"])
#
#     out = result["optimized_resume_output"]
#
#     print("\n=== Match BEFORE / AFTER ===")
#     before = out.match_result_before
#     after = out.match_result_after
#     print("Before:", before.overall_score, before.must_have_coverage, before.nice_to_have_coverage)
#     print("After:", after.overall_score, after.must_have_coverage, after.nice_to_have_coverage)
#
#     print("\n=== Explanation ===")
#     print(out.explanation)
#
#     print("\n=== Optimized resume (first ~700 chars) ===")
#     print(out.optimized_resume[:700])
#     if len(out.optimized_resume) > 700:
#         print("...")
#
#     print("\n=== Cover letter ===")
#     print(out.cover_letter)
#
#     print("\n=== Interview prep ===")
#     print("\nQuestions:")
#     for q in (out.interview_prep.questions or []):
#         print("-", q)
#
#     print("\nTalking points:")
#     for p in (out.interview_prep.talking_points or []):
#         print("-", p)
#
#     print("\n=== First trace steps (job_analysis) ===")
#     print(result["traces"]["job_analysis"]["steps"][:2])
