"""
Unit tests for CandidateParser.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
from app.parser.candidate import CandidateParser
from app.models.candidate import Candidate

VALID_CANDIDATE_DATA = {
    "candidate_id": "CAND_0000001",
    "profile": {
        "anonymized_name": "John Doe",
        "headline": "Senior AI Engineer",
        "summary": "AI systems builder.",
        "location": "Pune",
        "country": "India",
        "years_of_experience": 6.5,
        "current_title": "AI Engineer",
        "current_company": "TechCorp",
        "current_company_size": "51-200",
        "current_industry": "AI Platform"
    },
    "career_history": [
        {
            "company": "TechCorp",
            "title": "AI Engineer",
            "start_date": "2020-01-01",
            "end_date": "2024-01-01",
            "duration_months": 48,
            "is_current": True,
            "industry": "AI Platform",
            "company_size": "51-200",
            "description": "Built neural rankers and hybrid search systems."
        }
    ],
    "education": [],
    "skills": [
        {"name": "Python", "proficiency": "expert", "endorsements": 15, "duration_months": 48}
    ],
    "certifications": [],
    "languages": [],
    "redrob_signals": {
        "profile_completeness_score": 85.0,
        "signup_date": "2020-01-01",
        "last_active_date": "2024-01-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 12,
        "applications_submitted_30d": 4,
        "recruiter_response_rate": 0.85,
        "avg_response_time_hours": 2.5,
        "skill_assessment_scores": {},
        "connection_count": 120,
        "endorsements_received": 15,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 25.0, "max": 35.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 75.0,
        "search_appearance_30d": 45,
        "saved_by_recruiters_30d": 5,
        "interview_completion_rate": 0.9,
        "offer_acceptance_rate": 0.8,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True
    }
}


def test_candidate_parser_success_and_failures(tmp_path: Path) -> None:
    line1 = json.dumps(VALID_CANDIDATE_DATA)
    line2 = "{invalid_json}"
    
    bad_data = VALID_CANDIDATE_DATA.copy()
    bad_data["candidate_id"] = "CAND_BAD"  # invalid regex CAND_[0-9]{7}
    line3 = json.dumps(bad_data)

    test_file = tmp_path / "candidates.jsonl"
    test_file.write_text(f"{line1}\n{line2}\n{line3}\n", encoding="utf-8")

    parser = CandidateParser()
    candidates = list(parser.parse_stream(test_file))

    assert len(candidates) == 1
    assert candidates[0].candidate_id == "CAND_0000001"
    assert parser.total_records == 3
    assert parser.successful_records == 1
    assert parser.failed_records == 2
