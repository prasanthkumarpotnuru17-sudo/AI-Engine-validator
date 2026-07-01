"""
Reasoning Generator for creating deterministic, hallucination-free explanations from ScoreTrace.
"""

from __future__ import annotations

import logging
from app.models.candidate import Candidate
from app.scoring.models import ScoreTrace

logger = logging.getLogger(__name__)


class ReasoningGenerator:
    """
    Generates natural language reasoning grounded strictly in ScoreTrace metrics.
    Ensures absolute alignment between ranking scores and the written narrative.
    """

    def generate(self, trace: ScoreTrace, candidate: Candidate) -> str:
        """
        Produce a compact, grounded summary explaining strengths and concerns
        for the candidate based solely on their ScoreTrace.
        """
        strengths: list[str] = []
        concerns: list[str] = []

        # 1. Career evidence strengths
        if trace.career_evidence_score >= 0.70:
            strengths.append("highly aligned career history demonstrating experience building matching retrieval/ranking systems")
        elif trace.career_evidence_score >= 0.50:
            strengths.append("moderate alignment with the core JD requirement clusters")
        else:
            concerns.append("career history shows limited evidence of building similar IR or search systems")

        # 2. Skill corroboration strengths
        if trace.skill_corroboration_score >= 0.80:
            strengths.append("excellent matches against required and preferred canonical skills (Python, vector databases, ranking evaluation)")
        elif trace.skill_corroboration_score >= 0.50:
            strengths.append("possesses a majority of the required core skills")
        else:
            concerns.append("lacks several required or preferred skills for the role")

        # 3. Production experience
        if trace.production_experience_score >= 0.70:
            strengths.append("solid record of shipping production code in product environments")
        elif trace.production_experience_score <= 0.30:
            concerns.append("career shows a bias toward pure academic research or services/consulting environments")

        # 4. Experience Fit
        if trace.experience_fit_score >= 0.80:
            strengths.append(f"years of experience ({candidate.profile.years_of_experience:.1f} yrs) and ML duration align well with target profiles")
        elif trace.experience_fit_score < 0.40:
            concerns.append(f"years of experience ({candidate.profile.years_of_experience:.1f} yrs) deviates significantly from the target 5-9 years band")

        # 5. Multipliers & Exclusions
        if trace.triggered_disqualifiers and "none_triggered" not in trace.triggered_disqualifiers:
            for disq in trace.triggered_disqualifiers:
                clean_disq = disq.replace("_", " ")
                concerns.append(f"matches explicit exclusion criteria: {clean_disq}")

        # 6. Consistency concerns
        if trace.consistency_multiplier < 0.90:
            concerns.append("self-reported advanced skill claims are not corroborated by career history details")

        # 7. Logistics concerns (Notice & Geo)
        if trace.geographic_status == "preferred_hub":
            strengths.append("located in a preferred hub (Pune/Noida)")
        elif trace.geographic_status == "welcomed_city":
            strengths.append(f"located in a welcomed hub ({candidate.profile.location})")
        elif trace.geographic_status in ("outside_india_not_relocatable", "outside_india_relocatable"):
            concerns.append("located outside India without visa sponsorship available")
        else:
            concerns.append("located outside preferred hub cities")

        if trace.notice_period_days > 30:
            concerns.append(f"notice period of {trace.notice_period_days} days is longer than the preferred 30-day window")

        # Assemble explanation text
        explanation_parts = []
        if strengths:
            explanation_parts.append("Strengths: " + "; ".join(strengths) + ".")
        if concerns:
            explanation_parts.append("Concerns: " + "; ".join(concerns) + ".")

        if not explanation_parts:
            return f"Candidate {candidate.candidate_id} matches standard profile requirements with average scores."

        full_explanation = " ".join(explanation_parts)
        # Cap the length of explanation to keep CSV sizes reasonable
        if len(full_explanation) > 300:
            full_explanation = full_explanation[:297] + "..."
            
        return full_explanation
