"""
Unit tests for the IntegrityFilter.
"""

from __future__ import annotations

from datetime import date, timedelta
import pytest
from app.integrity.filter import IntegrityFilter
from app.models.candidate import Candidate
from app.config.scoring_config import get_scoring_config

from tests.test_candidate_parser import VALID_CANDIDATE_DATA
import copy

VALID_CAND_DICT = copy.deepcopy(VALID_CANDIDATE_DATA)
VALID_CAND_DICT["profile"]["years_of_experience"] = 5.0
VALID_CAND_DICT["skills"] = [
    {"name": "Python", "proficiency": "expert", "endorsements": 15, "duration_months": 48}
]
VALID_CAND_DICT["redrob_signals"]["skill_assessment_scores"] = {"Python": 90.0}
VALID_CAND_DICT["redrob_signals"]["last_active_date"] = "2026-06-25"
VALID_CAND_DICT["redrob_signals"]["signup_date"] = "2019-12-01"
VALID_CAND_DICT["redrob_signals"]["notice_period_days"] = 15
VALID_CAND_DICT["redrob_signals"]["willing_to_relocate"] = True
VALID_CAND_DICT["redrob_signals"]["interview_completion_rate"] = 0.9
VALID_CAND_DICT["redrob_signals"]["open_to_work_flag"] = True
VALID_CAND_DICT["redrob_signals"]["recruiter_response_rate"] = 0.95


def test_valid_candidate_passes() -> None:
    candidate = Candidate.model_validate(VALID_CAND_DICT)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert is_valid
    assert len(reasons) == 0


def test_honeypot_future_date_fails() -> None:
    data = dict(VALID_CAND_DICT)
    # Put start date in the future (after ref date 2026-07-01)
    data["career_history"] = [
        {
            "company": "Future Corp",
            "title": "AI Architect",
            "start_date": "2027-01-01",
            "end_date": None,
            "duration_months": 6,
            "is_current": True,
            "industry": "AI Platform",
            "company_size": "51-200",
            "description": "Will build ranking algorithms."
        }
    ]
    candidate = Candidate.model_validate(data)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert not is_valid
    assert any("in the future" in r for r in reasons)


def test_timeline_discrepancy_fails() -> None:
    data = dict(VALID_CAND_DICT)
    # Stated duration is 48 months, but date range is 6 months (2020-01-01 to 2020-07-01)
    data["career_history"] = [
        {
            "company": "TechCorp",
            "title": "AI Engineer",
            "start_date": "2020-01-01",
            "end_date": "2020-07-01",
            "duration_months": 48,  # Major discrepancy
            "is_current": False,
            "industry": "AI Platform",
            "company_size": "51-200",
            "description": "Short gig."
        }
    ]
    candidate = Candidate.model_validate(data)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert not is_valid
    assert any("duration discrepancy" in r for r in reasons)


def test_invalid_experience_ratio_fails() -> None:
    data = dict(VALID_CAND_DICT)
    # Stated profile experience is 1 year (12 months), but career history has 48 months
    data["profile"] = dict(data["profile"])
    data["profile"]["years_of_experience"] = 1.0
    candidate = Candidate.model_validate(data)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert not is_valid
    assert any("exceeds profile experience" in r for r in reasons)


def test_expert_short_duration_fails() -> None:
    data = dict(VALID_CAND_DICT)
    # Expert skill with duration 1 month (min required is 3 months)
    data["skills"] = [
        {"name": "Python", "proficiency": "expert", "endorsements": 15, "duration_months": 1}
    ]
    candidate = Candidate.model_validate(data)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert not is_valid
    assert any("claimed as EXPERT but has only 1 months duration" in r for r in reasons)


def test_assessment_contradiction_fails() -> None:
    data = dict(VALID_CAND_DICT)
    # Skill is EXPERT, endorsements = 15, but score is 5.0% (ceiling is 15.0%)
    data["redrob_signals"] = dict(data["redrob_signals"])
    data["redrob_signals"]["skill_assessment_scores"] = {"Python": 5.0}
    candidate = Candidate.model_validate(data)
    filter_eng = IntegrityFilter(reference_date=date(2026, 7, 1))
    is_valid, reasons = filter_eng.validate(candidate)
    assert not is_valid
    assert any("contradictory low assessment score" in r for r in reasons)
