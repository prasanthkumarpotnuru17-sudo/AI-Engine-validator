"""
Integrity Filter for detecting and rejecting impossible or contradictory candidate profiles.
"""

from __future__ import annotations

import logging
from datetime import date
from app.config.scoring_config import ScoringConfig, get_scoring_config
from app.models.candidate import Candidate, SkillProficiency
from app.utils.dates import duration_discrepancy_months
from app.utils.text import normalize_for_matching

logger = logging.getLogger(__name__)


class IntegrityFilter:
    """
    Validates candidate profiles before scoring to catch synthetic anomalies,
    impossible timelines, or assessment contradictions.
    """

    def __init__(
        self,
        config: ScoringConfig | None = None,
        reference_date: date | None = None
    ) -> None:
        self.config = config or get_scoring_config()
        self.thresholds = self.config.integrity
        # Default to a fixed reference date for reproducible testing, otherwise today
        self.reference_date = reference_date or date(2026, 7, 1)

    def validate(self, candidate: Candidate) -> tuple[bool, list[str]]:
        """
        Runs all integrity checks on a candidate.
        Returns (is_valid, list of failure reasons).
        """
        reasons: list[str] = []

        # 1. Honeypot & Future Date Detection
        self._check_future_dates(candidate, reasons)

        # 2. Timeline overlaps or invalid education dates
        self._check_education_dates(candidate, reasons)

        # 3. Stated vs Computed Duration Discrepancies
        self._check_duration_discrepancies(candidate, reasons)

        # 4. Total Experience vs Stated Profile Experience
        self._check_experience_ratios(candidate, reasons)

        # 5. Expert Skill Duration plausibility
        self._check_expert_durations(candidate, reasons)

        # 6. Skill Assessment Contradictions
        self._check_assessment_contradictions(candidate, reasons)

        is_valid = len(reasons) == 0
        if not is_valid:
            logger.warning(
                "Candidate %s rejected by Integrity Filter: %s",
                candidate.candidate_id,
                "; ".join(reasons)
            )

        return is_valid, reasons

    def _check_future_dates(self, candidate: Candidate, reasons: list[str]) -> None:
        # Check career history dates
        for idx, entry in enumerate(candidate.career_history):
            if entry.start_date > self.reference_date:
                reasons.append(
                    f"Career entry {idx} start_date ({entry.start_date}) is in the future"
                )
            if entry.end_date and entry.end_date > self.reference_date:
                reasons.append(
                    f"Career entry {idx} end_date ({entry.end_date}) is in the future"
                )

        # Check redrob signup/active dates
        signals = candidate.redrob_signals
        if signals.signup_date > self.reference_date:
            reasons.append(f"Signup date ({signals.signup_date}) is in the future")
        if signals.last_active_date > self.reference_date:
            reasons.append(f"Last active date ({signals.last_active_date}) is in the future")

    def _check_education_dates(self, candidate: Candidate, reasons: list[str]) -> None:
        for idx, edu in enumerate(candidate.education):
            if edu.start_year > edu.end_year:
                reasons.append(
                    f"Education entry {idx} start_year ({edu.start_year}) exceeds end_year ({edu.end_year})"
                )
            if edu.end_year > self.reference_date.year + 10:
                reasons.append(
                    f"Education entry {idx} end_year ({edu.end_year}) is suspiciously far in the future"
                )

    def _check_duration_discrepancies(self, candidate: Candidate, reasons: list[str]) -> None:
        for idx, entry in enumerate(candidate.career_history):
            discrepancy = duration_discrepancy_months(
                start_date=entry.start_date,
                end_date=entry.end_date,
                stated_duration_months=entry.duration_months,
                reference_date=self.reference_date
            )
            if discrepancy > self.thresholds.duration_tolerance_months:
                reasons.append(
                    f"Career entry {idx} duration discrepancy: stated {entry.duration_months} months, "
                    f"implied range delta is {discrepancy} months off (tolerance: {self.thresholds.duration_tolerance_months})"
                )

    def _check_experience_ratios(self, candidate: Candidate, reasons: list[str]) -> None:
        profile_exp = candidate.profile.years_of_experience
        if profile_exp <= 0.0:
            return  # Handled by validators or division by zero check

        stated_months_total = profile_exp * 12
        summed_role_months = sum(entry.duration_months for entry in candidate.career_history)

        ratio = summed_role_months / stated_months_total
        if ratio > self.thresholds.max_career_sum_to_experience_ratio:
            reasons.append(
                f"Sum of role durations ({summed_role_months} months) exceeds profile experience "
                f"({profile_exp} years) by a ratio of {ratio:.2f} (max: {self.thresholds.max_career_sum_to_experience_ratio})"
            )

    def _check_expert_durations(self, candidate: Candidate, reasons: list[str]) -> None:
        for skill in candidate.skills:
            if skill.proficiency == SkillProficiency.EXPERT:
                duration = skill.duration_months or 0
                if duration <= self.thresholds.expert_min_plausible_duration_months:
                    reasons.append(
                        f"Skill '{skill.name}' claimed as EXPERT but has only {duration} months duration "
                        f"(min required: {self.thresholds.expert_min_plausible_duration_months} months)"
                    )

    def _check_assessment_contradictions(self, candidate: Candidate, reasons: list[str]) -> None:
        assessments = candidate.redrob_signals.skill_assessment_scores
        if not assessments:
            return

        # Pre-normalize assessment dictionary keys for mapping
        norm_assessments = {normalize_for_matching(k): v for k, v in assessments.items()}

        for skill in candidate.skills:
            if skill.proficiency in (SkillProficiency.EXPERT, SkillProficiency.ADVANCED):
                norm_name = normalize_for_matching(skill.name)
                if norm_name in norm_assessments:
                    score = norm_assessments[norm_name]
                    endorsements = skill.endorsements
                    
                    if (
                        score <= self.thresholds.assessment_contradiction_score_ceiling
                        and endorsements >= self.thresholds.assessment_contradiction_endorsement_floor
                    ):
                        reasons.append(
                            f"Skill '{skill.name}' is claimed as {skill.proficiency.upper()} with "
                            f"{endorsements} endorsements, but has a contradictory low assessment score of "
                            f"{score}% (threshold ceiling: {self.thresholds.assessment_contradiction_score_ceiling}%)"
                        )
