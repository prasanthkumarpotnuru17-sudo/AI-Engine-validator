"""
Unit tests for the ScoringEngine and its multipliers.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock
import numpy as np
import pytest
from app.scoring.engine import ScoringEngine
from app.scoring.multipliers import (
    calculate_consistency_multiplier,
    calculate_jd_disqualifier_multiplier,
    calculate_geographic_multiplier,
    calculate_behavioral_multiplier,
)
from app.models.candidate import Candidate, ProcessedCandidate, CandidateEmbeddings, SkillTier, NormalizedSkill
from app.parser.jd.models import JobDescription, RequirementCluster
from app.config.scoring_config import get_scoring_config

from tests.test_candidate_parser import VALID_CANDIDATE_DATA
import copy

VALID_CAND_DICT = copy.deepcopy(VALID_CANDIDATE_DATA)
VALID_CAND_DICT["profile"]["years_of_experience"] = 7.0
VALID_CAND_DICT["profile"]["location"] = "Pune preferred"
VALID_CAND_DICT["career_history"][0]["description"] = "Shipped production code. Shipped python vector search engine."
VALID_CAND_DICT["skills"] = [
    {"name": "Python", "proficiency": "expert", "endorsements": 15, "duration_months": 48}
]
VALID_CAND_DICT["redrob_signals"]["skill_assessment_scores"] = {"Python": 90.0}
VALID_CAND_DICT["redrob_signals"]["last_active_date"] = "2026-06-25"
VALID_CAND_DICT["redrob_signals"]["signup_date"] = "2019-12-01"
VALID_CAND_DICT["redrob_signals"]["notice_period_days"] = 15
VALID_CAND_DICT["redrob_signals"]["willing_to_relocate"] = True
VALID_CAND_DICT["redrob_signals"]["interview_completion_rate"] = 1.0
VALID_CAND_DICT["redrob_signals"]["open_to_work_flag"] = True
VALID_CAND_DICT["redrob_signals"]["recruiter_response_rate"] = 1.0


def test_calculate_multipliers() -> None:
    candidate = Candidate.model_validate(VALID_CAND_DICT)
    config = get_scoring_config()
    ref_date = date(2026, 7, 1)

    # 1. Consistency
    consistency = calculate_consistency_multiplier(candidate, config)
    assert consistency == 1.0  # Python is expert and is mentioned in description

    # 2. JD Disqualifier
    disq_mult, disq_list = calculate_jd_disqualifier_multiplier(candidate, config, ref_date)
    assert disq_mult == 1.0
    assert "none_triggered" in disq_list

    # 3. Geographic
    geo_mult, geo_status = calculate_geographic_multiplier(candidate, config)
    assert geo_mult == 1.0
    assert geo_status == "preferred_hub"

    # 4. Behavioral
    behavior = calculate_behavioral_multiplier(candidate, config, ref_date)
    assert behavior > 1.0  # open_to_work = True, response = 1.0, notice = 15, active = 6 days stale, interview = 1.0


def test_scoring_components() -> None:
    candidate = Candidate.model_validate(VALID_CAND_DICT)
    config = get_scoring_config()
    engine = ScoringEngine(config, reference_date=date(2026, 7, 1))

    # Mock JobDescription
    jd = MagicMock(spec=JobDescription)
    cluster = RequirementCluster(
        cluster_id="c1",
        name="Vector search",
        tier="required",
        description_text="Shipped python vector search engine.",
        source_section="Things you absolutely need",
        embedding=[1.0] + [0.0] * 383
    )
    jd.requirement_clusters = [cluster]

    # Processed candidate with mock embeddings
    processed = ProcessedCandidate(
        candidate=candidate,
        normalized_skills=[
            NormalizedSkill(
                original_name="Python",
                normalized_name="python",
                canonical_name="python",
                tier=SkillTier.TIER_C,
                confidence=1.0
            )
        ],
        embeddings=CandidateEmbeddings(
            candidate_id=candidate.candidate_id,
            career_history_embeddings=[[1.0] + [0.0] * 383]  # collinear with cluster
        )
    )

    trace = engine.score_candidate(processed, jd)

    # Verify scores are loaded correctly
    assert trace.career_evidence_score == 1.0  # Cosine similarity is exactly 1.0
    assert trace.skill_corroboration_score > 0.0  # Python is matched
    assert trace.production_experience_score > 0.5  # "shipped production" keyword matching
    assert trace.experience_fit_score > 0.5  # ideal total years and ML years matches
    assert trace.final_score > 0.0
