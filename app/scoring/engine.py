"""
Scoring Engine for executing the fit calculation and multipliers.
"""

from __future__ import annotations

import logging
from datetime import date
from app.config.scoring_config import ScoringConfig, get_scoring_config
from app.models.candidate import ProcessedCandidate, NormalizedSkill, Candidate
from app.parser.jd.models import JobDescription
from app.scoring.models import ScoreTrace, ClusterMatch
from app.scoring.multipliers import (
    calculate_consistency_multiplier,
    calculate_jd_disqualifier_multiplier,
    calculate_geographic_multiplier,
    calculate_behavioral_multiplier,
)
from app.embeddings.engine import EmbeddingEngine
from app.utils.text import contains_any

logger = logging.getLogger(__name__)

REQUIRED_CANONICAL = {"embeddings_retrieval", "vector_hybrid_search", "ranking_evaluation", "python"}
PREFERRED_CANONICAL = {"llm_fine_tuning", "learning_to_rank", "distributed_systems", "open_source", "hr_tech_marketplace"}


class ScoringEngine:
    """
    Computes fit and behavioral scores for candidates.
    Produces a detailed ScoreTrace auditing the math.
    """

    def __init__(
        self,
        config: ScoringConfig | None = None,
        reference_date: date | None = None
    ) -> None:
        self.config = config or get_scoring_config()
        self.reference_date = reference_date or date(2026, 7, 1)

    def score_candidate(
        self,
        processed: ProcessedCandidate,
        jd: JobDescription
    ) -> ScoreTrace:
        """
        Calculate base fit, apply multipliers, and generate a ScoreTrace for a candidate.
        """
        candidate = processed.candidate
        normalized_skills = processed.normalized_skills
        history_embeddings = processed.embeddings.career_history_embeddings

        # 1. Career Evidence Score (CES)
        career_evidence_score, matched_clusters = self._calculate_career_evidence(
            history_embeddings, jd
        )

        # 2. Skill Corroboration Score
        skill_corroboration_score = self._calculate_skill_corroboration(normalized_skills)

        # 3. Production Experience Score (PES)
        production_experience_score = self._calculate_production_experience(processed)

        # 4. Experience Fit Score
        experience_fit_score = self._calculate_experience_fit(candidate)

        # 5. Base Fit Score (weighted sum of components)
        w = self.config.base_fit_weights
        base_fit_score = (
            w.career_evidence * career_evidence_score
            + w.skill_corroboration * skill_corroboration_score
            + w.production_experience * production_experience_score
            + w.experience_fit * experience_fit_score
        )

        # 6. Apply Multipliers
        consistency_multiplier = calculate_consistency_multiplier(candidate, self.config)
        
        jd_disqualifier_multiplier, triggered_disq = calculate_jd_disqualifier_multiplier(
            candidate, self.config, self.reference_date
        )
        
        geographic_multiplier, geo_status = calculate_geographic_multiplier(candidate, self.config)
        
        behavioral_multiplier = calculate_behavioral_multiplier(
            candidate, self.config, self.reference_date
        )

        # Final Score: Base Fit scaled by multipliers (scaled 0-100)
        final_score_raw = (
            base_fit_score
            * consistency_multiplier
            * jd_disqualifier_multiplier
            * geographic_multiplier
            * behavioral_multiplier
        )
        final_score = min(100.0, max(0.0, final_score_raw * 100.0))

        # Confidence: can represent average similarity or taxonomy validation confidence
        confidence = float(consistency_multiplier)

        return ScoreTrace(
            candidate_id=candidate.candidate_id,
            final_score=final_score,
            base_fit_score=base_fit_score * 100.0,
            
            career_evidence_score=career_evidence_score,
            skill_corroboration_score=skill_corroboration_score,
            production_experience_score=production_experience_score,
            experience_fit_score=experience_fit_score,
            
            career_evidence_weight=w.career_evidence,
            skill_corroboration_weight=w.skill_corroboration,
            production_experience_weight=w.production_experience,
            experience_fit_weight=w.experience_fit,
            
            consistency_multiplier=consistency_multiplier,
            jd_disqualifier_multiplier=jd_disqualifier_multiplier,
            geographic_multiplier=geographic_multiplier,
            behavioral_multiplier=behavioral_multiplier,
            
            triggered_disqualifiers=triggered_disq,
            matched_clusters=matched_clusters,
            geographic_status=geo_status,
            notice_period_days=candidate.redrob_signals.notice_period_days,
            open_to_work=candidate.redrob_signals.open_to_work_flag,
            confidence=confidence
        )

    def _calculate_career_evidence(
        self,
        history_embeddings: list[list[float]],
        jd: JobDescription
    ) -> tuple[float, list[ClusterMatch]]:
        """CES: Average max similarity of career history entries against JD clusters."""
        if not history_embeddings or not jd.requirement_clusters:
            return 0.0, []

        matched_clusters: list[ClusterMatch] = []
        similarities: list[float] = []

        import numpy as np
        history_arr = np.asarray(history_embeddings, dtype=np.float32)

        for cluster in jd.requirement_clusters:
            if cluster.embedding is None:
                # If embedding is missing, default similarity to 0.0
                similarities.append(0.0)
                continue

            # Compute similarity against all role description vectors
            sims = EmbeddingEngine.cosine_similarity_batch(cluster.embedding, history_arr)
            max_sim = float(sims.max()) if len(sims) > 0 else 0.0
            
            similarities.append(max_sim)
            matched_clusters.append(
                ClusterMatch(
                    cluster_id=cluster.cluster_id,
                    cluster_name=cluster.name,
                    similarity=max_sim
                )
            )

        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
        return max(0.0, min(1.0, avg_similarity)), matched_clusters

    def _calculate_skill_corroboration(
        self,
        normalized_skills: list[NormalizedSkill]
    ) -> float:
        """Skill Corroboration: Matched required (70%) and preferred (30%) canonical skills."""
        if not normalized_skills:
            return 0.0

        candidate_canonicals = {s.canonical_name for s in normalized_skills if s.canonical_name is not None}

        # Count matches
        req_matches = len(candidate_canonicals.intersection(REQUIRED_CANONICAL))
        pref_matches = len(candidate_canonicals.intersection(PREFERRED_CANONICAL))

        req_score = req_matches / len(REQUIRED_CANONICAL)
        pref_score = pref_matches / len(PREFERRED_CANONICAL)

        score = 0.7 * req_score + 0.3 * pref_score
        return score

    def _calculate_production_experience(
        self,
        processed: ProcessedCandidate
    ) -> float:
        """PES: Assesses shipping history at product firms vs service/academic environments."""
        candidate = processed.candidate
        history = candidate.career_history

        # Check consulting firm exclusions
        firm_keywords = self.config.consulting_firms.firms
        all_consulting = True
        for entry in history:
            comp = entry.company.lower()
            is_consulting = any(firm in comp for firm in firm_keywords)
            if not is_consulting:
                all_consulting = False
                break
        if all_consulting:
            return 0.1  # services firm only penalty

        # Check academic research environments
        descriptions_combined = " ".join(entry.description.lower() for entry in history)
        has_research = contains_any(descriptions_combined, self.config.jd_disqualifiers.research_keywords)
        has_production = contains_any(descriptions_combined, self.config.production_keywords)
        if has_research and not has_production:
            return 0.1  # research only penalty

        # Score positive production indicators
        score_shift = 0.0
        for entry in history:
            desc = entry.description.lower()
            # +0.1 for each role demonstrating production code/deployment up to max +0.4
            if contains_any(desc, self.config.production_keywords):
                score_shift += 0.15

        # Base experience is 0.5, adjusted by role code quality indicator shift
        score = 0.5 + score_shift
        return min(1.0, max(0.0, score))

    def _calculate_experience_fit(self, candidate: Candidate) -> float:
        """Experience Fit: Profile experience (60%) and ML experience duration (40%)."""
        profile_exp = candidate.profile.years_of_experience
        history = candidate.career_history

        # 1. Stated Years of Experience Score (ideal 6-8, wide 5-9)
        if 6.0 <= profile_exp <= 8.0:
            total_exp_score = 1.0
        elif 5.0 <= profile_exp <= 9.0:
            total_exp_score = 0.8
        elif profile_exp < 5.0:
            total_exp_score = 0.8 * (profile_exp / 5.0)
        else:
            # Linear decay beyond 9 years
            total_exp_score = max(0.0, 1.0 - (profile_exp - 9.0) * 0.1) * 0.8

        # 2. Applied ML Experience Score (target 4-5 years)
        ml_months = 0
        for entry in history:
            desc_combined = (entry.title + " " + entry.description).lower()
            if contains_any(desc_combined, self.config.ai_ml_keywords):
                ml_months += entry.duration_months

        ml_years = ml_months / 12.0
        if ml_years >= 4.0:
            ml_exp_score = 1.0
        else:
            ml_exp_score = ml_years / 4.0

        # Weighted combination
        score = 0.6 * total_exp_score + 0.4 * ml_exp_score
        return score
