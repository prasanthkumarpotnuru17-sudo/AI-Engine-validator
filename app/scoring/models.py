"""
ScoreTrace Pydantic model for documenting the detailed computation path for candidate scoring.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClusterMatch(BaseModel):
    """Stores semantic similarity match details for a single JD requirement cluster."""
    cluster_id: str
    cluster_name: str
    similarity: float


class ScoreTrace(BaseModel):
    """
    Detailed audit log and calculation trace for a scored candidate.
    Captures exact component scores, weights, multipliers, and matched evidence.
    """
    candidate_id: str
    final_score: float
    base_fit_score: float
    
    # Component scores
    career_evidence_score: float
    skill_corroboration_score: float
    production_experience_score: float
    experience_fit_score: float
    
    # Component weights
    career_evidence_weight: float
    skill_corroboration_weight: float
    production_experience_weight: float
    experience_fit_weight: float
    
    # Multipliers
    consistency_multiplier: float
    jd_disqualifier_multiplier: float
    geographic_multiplier: float
    behavioral_multiplier: float
    
    # Context signals used for explainability
    triggered_disqualifiers: list[str] = Field(default_factory=list)
    matched_clusters: list[ClusterMatch] = Field(default_factory=list)
    geographic_status: str
    notice_period_days: int
    open_to_work: bool
    confidence: float
