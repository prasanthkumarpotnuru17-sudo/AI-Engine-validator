"""
Domain models for a single candidate profile.

These models are a direct, strict translation of
`candidate_schema.json` into Pydantic. They live in `app/models/`
rather than inside `app/parser/` deliberately: the candidate schema is
consumed by nearly every module (scoring, integrity, taxonomy,
reasoning), and nesting a shared domain type inside the module that
happens to load it first would create an import dependency in the
wrong direction (scoring importing from parser to get a type it has
nothing to do with parsing).

Validation happens once, at load time (Phase 3, `app/parser/`), by
constructing these models from raw JSON. Everything downstream works
with validated, typed objects — no module past the parser should ever
touch a raw dict keyed by string field names.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class CompanySize(str, Enum):
    S_1_10 = "1-10"
    S_11_50 = "11-50"
    S_51_200 = "51-200"
    S_201_500 = "201-500"
    S_501_1000 = "501-1000"
    S_1001_5000 = "1001-5000"
    S_5001_10000 = "5001-10000"
    S_10001_PLUS = "10001+"


class SkillProficiency(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class EducationTier(str, Enum):
    TIER_1 = "tier_1"
    TIER_2 = "tier_2"
    TIER_3 = "tier_3"
    TIER_4 = "tier_4"
    UNKNOWN = "unknown"


class LanguageProficiency(str, Enum):
    BASIC = "basic"
    CONVERSATIONAL = "conversational"
    PROFESSIONAL = "professional"
    NATIVE = "native"


class WorkMode(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    FLEXIBLE = "flexible"


class Profile(BaseModel):
    anonymized_name: str
    headline: str
    summary: str
    location: str
    country: str
    years_of_experience: float = Field(ge=0, le=50)
    current_title: str
    current_company: str
    current_company_size: CompanySize
    current_industry: str


class CareerHistoryEntry(BaseModel):
    company: str
    title: str
    start_date: date
    end_date: date | None = None
    duration_months: int = Field(ge=0)
    is_current: bool
    industry: str
    company_size: CompanySize
    description: str


class Education(BaseModel):
    institution: str
    degree: str
    field_of_study: str
    start_year: int = Field(ge=1970, le=2030)
    end_year: int = Field(ge=1970, le=2035)
    grade: str | None = None
    tier: EducationTier = EducationTier.UNKNOWN


class Skill(BaseModel):
    name: str
    proficiency: SkillProficiency
    endorsements: int = Field(ge=0)
    duration_months: int | None = Field(default=None, ge=0)


class Certification(BaseModel):
    name: str
    issuer: str
    year: int


class Language(BaseModel):
    language: str
    proficiency: LanguageProficiency


class SalaryRange(BaseModel):
    min: float = Field(ge=0)
    max: float = Field(ge=0)


class RedrobSignals(BaseModel):
    profile_completeness_score: float = Field(ge=0, le=100)
    signup_date: date
    last_active_date: date
    open_to_work_flag: bool
    profile_views_received_30d: int = Field(ge=0)
    applications_submitted_30d: int = Field(ge=0)
    recruiter_response_rate: float = Field(ge=0, le=1)
    avg_response_time_hours: float = Field(ge=0)
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    connection_count: int = Field(ge=0)
    endorsements_received: int = Field(ge=0)
    notice_period_days: int = Field(ge=0, le=180)
    expected_salary_range_inr_lpa: SalaryRange
    preferred_work_mode: WorkMode
    willing_to_relocate: bool
    github_activity_score: float = Field(ge=-1, le=100)
    search_appearance_30d: int = Field(ge=0)
    saved_by_recruiters_30d: int = Field(ge=0)
    interview_completion_rate: float = Field(ge=0, le=1)
    offer_acceptance_rate: float = Field(ge=-1, le=1)
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool


class Candidate(BaseModel):
    """
    Root model for a single candidate profile, matching
    `candidate_schema.json` field-for-field.

    Deliberately does NOT include any derived/computed fields (scores,
    taxonomy tags, embeddings). Those live in separate result objects
    produced by later pipeline stages (`ScoreTrace`, etc. — see
    `app/scoring/` and `app/ranking/` in later phases), so this model
    stays a pure, stable representation of "what the input data says,"
    independent of how we choose to score it.
    """

    candidate_id: str = Field(pattern=r"^CAND_[0-9]{7}$")
    profile: Profile
    career_history: list[CareerHistoryEntry] = Field(min_length=1, max_length=10)
    education: list[Education] = Field(default_factory=list, max_length=5)
    skills: list[Skill] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    redrob_signals: RedrobSignals

    @field_validator("career_history")
    @classmethod
    def _at_most_one_current_role(
        cls, value: list[CareerHistoryEntry]
    ) -> list[CareerHistoryEntry]:
        """
        Structural sanity check, not a scoring rule: more than one
        `is_current=True` entry is a schema-level oddity worth catching
        at parse time with a clear error rather than letting it
        silently confuse downstream duration math. Actual "is this
        plausible" judgment (e.g. overlapping date ranges) belongs to
        the Integrity Filter in Phase 6, which has access to the full
        candidate and can produce a structured, explainable flag
        instead of a hard parse failure.
        """
        current_count = sum(1 for entry in value if entry.is_current)
        if current_count > 1:
            raise ValueError(
                f"expected at most one is_current=True career_history entry, got {current_count}"
            )
        return value


class SkillTier(str, Enum):
    """Tiers A-E classifying skill relevance to the JD requirements."""
    TIER_A = "Tier A"  # Core Required AI/ML/IR
    TIER_B = "Tier B"  # Preferred AI/ML
    TIER_C = "Tier C"  # Languages & Systems Engineering
    TIER_D = "Tier D"  # Domain (HR-tech, marketplaces)
    TIER_E = "Tier E"  # Other / Unknown / Unclassified


class NormalizedSkill(BaseModel):
    """
    Candidate skill processed by the Skill Taxonomy Engine.
    Maps an arbitrary user skill to a canonical taxonomy concept and tier.
    """
    original_name: str
    normalized_name: str
    canonical_name: str | None = None
    tier: SkillTier
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class CandidateEmbeddings(BaseModel):
    """
    Holds computed vectors for a single candidate profile.
    Embeddings are mapped by position to the career_history list.
    """
    candidate_id: str
    career_history_embeddings: list[list[float]] = Field(default_factory=list)


class ProcessedCandidate(BaseModel):
    """
    Aggregates the raw Candidate model and its parsed/computed
    semantic structures (taxonomy normalization and vectors),
    making it fully ready for the downstream Scoring Engine.
    """
    candidate: Candidate
    normalized_skills: list[NormalizedSkill] = Field(default_factory=list)
    embeddings: CandidateEmbeddings

