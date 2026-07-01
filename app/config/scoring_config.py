"""
Scoring configuration: every weight, multiplier range, and rule constant
used by the ranking engine lives here as data, not as magic numbers
scattered through scoring code.

This module is the single source of truth for "why is the weight X" —
each constant carries a comment tracing it back to the specific JD
language that justified it during the design phase. If a value here
changes, the scoring logic that consumes it should not need to change.

IMPORTANT: nothing in this file should be treated as unchangeable. If
implementation reveals that a range or threshold needs adjusting, that
is a calibration change, not an architecture change — flag it and
justify it here, don't silently redefine it inline in scoring code.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class BaseFitWeights(BaseModel):
    """
    Weights for the four components of the Base Fit Score.

    Traced to the JD:
      - career_evidence (0.35): highest weight. The JD's closing section
        to hackathon participants states explicitly that ranking should
        be based on what a candidate's career history shows they built,
        not on keyword presence in a skills list.
      - skill_corroboration (0.25): two of the JD's four "absolutely
        need" requirements (evaluation frameworks, Python) are most
        cleanly captured as taxonomy-cluster matches.
      - production_experience (0.25): the JD repeats the
        production-vs-research distinction three times independently
        (required skills framing, explicit disqualifiers, and the
        "ship a working ranker in a week" expectation).
      - experience_fit (0.15): lowest weight because the JD explicitly
        de-emphasizes raw years ("this is a range, not a requirement").
    """

    career_evidence: float = Field(default=0.35, ge=0.0, le=1.0)
    skill_corroboration: float = Field(default=0.25, ge=0.0, le=1.0)
    production_experience: float = Field(default=0.25, ge=0.0, le=1.0)
    experience_fit: float = Field(default=0.15, ge=0.0, le=1.0)

    def validate_sum(self) -> None:
        """Weights must sum to 1.0 within floating-point tolerance."""
        total = (
            self.career_evidence
            + self.skill_corroboration
            + self.production_experience
            + self.experience_fit
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"BaseFitWeights must sum to 1.0, got {total}")


class ConsistencyMultiplierConfig(BaseModel):
    """
    Range for the Consistency Multiplier.

    Deliberately does not floor to 0.0: low consistency signals
    unverifiable or contradictory claims, which is grounds for steep
    discounting, but is not by itself proof of a fraudulent profile
    (that is the Integrity Filter's job — see integrity_config.py).
    Collapsing "unverifiable" into "fraudulent" would make the
    Consistency signal indistinguishable from a hard exclusion, which
    the design phase explicitly rejected.
    """

    floor: float = Field(default=0.5, ge=0.0, le=1.0)
    ceiling: float = Field(default=1.0, ge=0.0, le=1.0)


class JDDisqualifierMultipliers(BaseModel):
    """
    Multiplier applied when a candidate matches one of the JD's
    explicitly stated exclusions. Values are severe but non-zero by
    design: a hard zero is indistinguishable from an Integrity Filter
    exclusion (impossible profile) and would erase the distinction
    between "bad fit" and "fraudulent profile" that the design phase
    treated as essential.

    Each field is traced to a direct JD statement.
    """

    # "If you've spent your career in pure research environments...
    #  we will not move forward." — stated twice, unambiguous.
    pure_research_only: float = Field(default=0.08, ge=0.0, le=1.0)

    # "People who have only worked at consulting firms... in their
    #  entire career" with no product-company experience.
    consulting_only_career: float = Field(default=0.12, ge=0.0, le=1.0)

    # "People whose primary expertise is computer vision, speech, or
    #  robotics without significant NLP/IR exposure."
    wrong_domain_primary: float = Field(default=0.10, ge=0.0, le=1.0)

    # "AI experience consists primarily of recent (<12 months) projects
    #  using LangChain to call OpenAI" without prior production ML.
    recent_only_llm_wrapper: float = Field(default=0.25, ge=0.0, le=1.0)

    # "Senior engineer who hasn't written production code in the last
    #  18 months because you've moved into architecture/tech lead."
    architecture_drift: float = Field(default=0.45, ge=0.0, le=1.0)

    # "Career trajectory shows optimizing for title changes by
    #  switching companies every 1.5 years."
    title_chaser: float = Field(default=0.55, ge=0.0, le=1.0)

    # No disqualifier triggered.
    none_triggered: float = Field(default=1.0, ge=0.0, le=1.0)

    # Configurable rule thresholds and keywords to avoid hardcoding
    title_chaser_duration_threshold_months: int = Field(default=18, ge=0)
    recent_only_llm_wrapper_months: int = Field(default=12, ge=0)
    architecture_drift_months: int = Field(default=18, ge=0)
    research_keywords: tuple[str, ...] = Field(
        default=(
            "researcher", "academic", "thesis", "professor", "university lab",
            "research assistant", "academic lab", "research-only", "pure research"
        )
    )
    wrong_domain_keywords: tuple[str, ...] = Field(
        default=("computer vision", "opencv", "speech", "robotics", "ros", "cv", "image processing", "autonomous")
    )


class GeographicMultipliers(BaseModel):
    """
    Traced to the JD's "On location, comp, and logistics" section.

    Preferred hub cities score highest; explicitly-welcomed secondary
    cities score slightly lower; the rest of India lower still;
    outside India depends entirely on stated relocation willingness,
    since the JD states there is no visa sponsorship.
    """

    preferred_hub: float = Field(default=1.0, ge=0.0, le=1.0)  # Pune / Noida
    welcomed_city: float = Field(default=0.9, ge=0.0, le=1.0)  # Hyderabad, Mumbai, Delhi NCR
    other_india: float = Field(default=0.7, ge=0.0, le=1.0)
    outside_india_relocatable: float = Field(default=0.5, ge=0.0, le=1.0)
    outside_india_not_relocatable: float = Field(default=0.3, ge=0.0, le=1.0)

    preferred_cities: tuple[str, ...] = ("pune", "noida")
    welcomed_cities: tuple[str, ...] = ("hyderabad", "mumbai", "delhi", "delhi ncr", "gurugram", "gurgaon", "noida")


class BehavioralMultiplierConfig(BaseModel):
    """
    Range and decay parameters for the Behavioral (Redrob) Multiplier.

    Range extends slightly above 1.0 (not just up to 1.0) so that an
    exceptionally responsive, active, currently-open-to-work candidate
    can be preferred over an equally-fit but less reachable one — the
    JD states reachability matters ("so we can actually talk to them"),
    so it should be able to move the needle in both directions.
    """

    floor: float = Field(default=0.5, ge=0.0, le=2.0)
    ceiling: float = Field(default=1.1, ge=0.0, le=2.0)

    # Days since last_active_date after which staleness decay begins.
    activity_decay_start_days: int = Field(default=30, ge=0)
    # Days since last_active_date beyond which the candidate is treated
    # as effectively unreachable for the purposes of this multiplier.
    activity_decay_floor_days: int = Field(default=90, ge=0)

    # Notice period beyond which the JD's "higher bar" soft penalty applies.
    notice_period_soft_threshold_days: int = Field(default=30, ge=0)


class IntegrityThresholds(BaseModel):
    """
    Thresholds for the Integrity Filter (Phase 6). Kept here rather
    than in a separate config file since these are simple numeric
    tolerances, not a rules engine of their own.
    """

    # Allowed slack between (end_date - start_date) and duration_months,
    # to tolerate legitimate rounding in synthetic/real-world data.
    duration_tolerance_months: int = Field(default=2, ge=0)

    # Max plausible ratio of (sum of career_history durations) to
    # (years_of_experience * 12) before flagging as impossible.
    max_career_sum_to_experience_ratio: float = Field(default=1.15, ge=1.0)

    # Skill flagged as "expertise-duration impossible" if proficiency
    # is "expert" and duration_months is at or below this value.
    expert_min_plausible_duration_months: int = Field(default=3, ge=0)

    # Skill flagged as "assessment-contradiction" if proficiency is
    # "expert" or "advanced" but assessment score is at or below this
    # value, while endorsements are at or above the endorsement floor.
    assessment_contradiction_score_ceiling: float = Field(default=15.0, ge=0.0, le=100.0)
    assessment_contradiction_endorsement_floor: int = Field(default=10, ge=0)


class ConsultingFirms(BaseModel):
    """
    Named consulting/IT-services firms from the JD's explicit exclusion
    list. Matching is case-insensitive substring matching against
    `career_history[].company`, applied during Production Experience
    scoring and the consulting_only_career disqualifier check.

    The JD names these explicitly, so we use the literal list rather
    than an inferred "is this a services company" classifier — keeping
    this rule-based and traceable rather than a source of unexplainable
    model judgment.
    """

    firms: tuple[str, ...] = (
        "tcs",
        "tata consultancy",
        "infosys",
        "wipro",
        "accenture",
        "cognizant",
        "capgemini",
    )


class ScoringConfig(BaseModel):
    """Top-level container aggregating all scoring configuration."""

    base_fit_weights: BaseFitWeights = Field(default_factory=BaseFitWeights)
    consistency: ConsistencyMultiplierConfig = Field(default_factory=ConsistencyMultiplierConfig)
    jd_disqualifiers: JDDisqualifierMultipliers = Field(default_factory=JDDisqualifierMultipliers)
    geographic: GeographicMultipliers = Field(default_factory=GeographicMultipliers)
    behavioral: BehavioralMultiplierConfig = Field(default_factory=BehavioralMultiplierConfig)
    integrity: IntegrityThresholds = Field(default_factory=IntegrityThresholds)
    consulting_firms: ConsultingFirms = Field(default_factory=ConsultingFirms)

    # System keywords configuration
    production_keywords: tuple[str, ...] = Field(
        default=(
            "production", "deploy", "launched", "shipped", "scale", "users", "kubernetes",
            "docker", "optimized", "cloud", "aws", "gcp", "azure", "ci/cd", "pipeline",
            "backend", "service", "system"
        )
    )
    ai_ml_keywords: tuple[str, ...] = Field(
        default=(
            "machine learning", "ml", "ai", "deep learning", "nlp", "retrieval", "search",
            "ranking", "llm", "embeddings", "vector", "neural", "natural language",
            "information retrieval"
        )
    )

    def __init__(self, **data):
        super().__init__(**data)
        self.base_fit_weights.validate_sum()


def get_scoring_config() -> ScoringConfig:
    """
    Return the default scoring configuration.

    A function (rather than a bare module-level constant) so tests can
    call it fresh without worrying about shared mutable state, and so a
    future config-file loader (e.g. reading a YAML override for a new
    JD version) has an obvious seam to plug into without changing every
    call site.
    """
    return ScoringConfig()
