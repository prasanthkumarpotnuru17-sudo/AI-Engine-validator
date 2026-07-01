"""
Domain models for the Job Description Analyzer.

Mirrors the pattern set by `app/models/candidate.py`: these are pure
data representations, no parsing or extraction logic lives on them.
Everything here is produced by `analyzer.py` and consumed downstream
by `app/taxonomy`, `app/scoring`, and (once it exists) `app/embeddings`.

Kept inside `app/parser/jd/` rather than `app/models/` deliberately:
`Candidate` is a direct schema mirror used almost everywhere, whereas
`JobDescription` is a single artifact produced once per run and mostly
consumed by scoring. Co-locating it with the analyzer that builds it
keeps the "parsing a JD" concern in one place; if a second consumer
outside `app/parser` and `app/scoring` needs it later, promoting it to
`app/models` is a one-line import change, not a redesign.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class HeadingLevel(int, Enum):
    """Markdown heading depth, 1 = '#', 2 = '##', etc."""

    H1 = 1
    H2 = 2
    H3 = 3


class Section(BaseModel):
    """
    One heading-delimited block of the job description, preserved
    largely as-is. Kept on the final `JobDescription` object (not just
    consumed internally) so later phases — especially the Reasoning
    Generator — can cite "the JD's 'Things we explicitly do NOT want'
    section said X" with an actual source pointer instead of a vague
    paraphrase.
    """

    heading: str
    level: int
    raw_text: str
    paragraphs: list[str] = Field(default_factory=list)


class RequirementItem(BaseModel):
    """
    A single extracted requirement, disqualifier, or behavioral
    statement. `name` is a short human-readable label (pulled from a
    bolded lead phrase when present, e.g. "Title-chasers"); `text` is
    the full cleaned sentence/paragraph it came from — this is what
    gets embedded later and what the Reasoning Generator quotes from.
    """

    name: str
    text: str
    source_section: str


class ExperienceRequirement(BaseModel):
    """
    Structured experience-band information. Deliberately keeps both
    the stated band and the "ideal" band separate — the JD is explicit
    that these are different things (a wide, permissive stated range
    vs. a narrower target profile), and collapsing them would lose
    exactly the nuance the scoring design (Experience Fit Score) relies
    on.
    """

    min_years: float | None = None
    max_years: float | None = None
    ideal_min_years: float | None = None
    ideal_max_years: float | None = None
    ideal_applied_ml_min_years: float | None = None
    ideal_applied_ml_max_years: float | None = None
    raw_statement: str = ""
    is_hard_requirement: bool = False


class GeographicPreference(BaseModel):
    """Structured location/relocation preferences extracted from the JD."""

    preferred_cities: list[str] = Field(default_factory=list)
    welcomed_cities: list[str] = Field(default_factory=list)
    visa_sponsorship_available: bool = False
    relocation_note: str = ""


class NoticePeriodPreference(BaseModel):
    soft_threshold_days: int | None = None
    buyout_cap_days: int | None = None
    note: str = ""


class RequirementCluster(BaseModel):
    """
    A single semantic unit ready for embedding by Phase 5.

    This is the seam between the JD Analyzer and the Embedding Engine:
    the analyzer's job stops at producing good `description_text` here;
    it does NOT compute or store any vector. `embedding` stays `None`
    until Phase 5 populates it, so the shape of this object doesn't
    change when embeddings get added — Phase 5 fills in a field that
    already exists rather than requiring a new model version.
    """

    cluster_id: str
    name: str
    tier: str  # "required" | "preferred" | "ideal_profile"
    description_text: str
    source_section: str
    embedding: list[float] | None = None


class RawRequirements(BaseModel):
    """
    Intermediate representation produced by the Requirement Extractor,
    consumed by the Requirement Cluster Builder. Exists as its own
    model (rather than extractor writing straight into
    `JobDescription`) so the extractor and cluster builder are two
    independently testable stages with a typed contract between them —
    you can unit test "did extraction find the right paragraphs"
    without the cluster-building step being involved at all.
    """

    required_skills: list[RequirementItem] = Field(default_factory=list)
    preferred_skills: list[RequirementItem] = Field(default_factory=list)
    behavioral_requirements: list[RequirementItem] = Field(default_factory=list)
    negative_signals: list[RequirementItem] = Field(default_factory=list)
    ideal_profile_statements: list[RequirementItem] = Field(default_factory=list)
    experience: ExperienceRequirement = Field(default_factory=ExperienceRequirement)
    geographic_preference: GeographicPreference = Field(default_factory=GeographicPreference)
    notice_period_preference: NoticePeriodPreference = Field(default_factory=NoticePeriodPreference)
    title: str = ""
    company: str = ""
    location_raw: str = ""
    employment_type: str = ""


class JobDescription(BaseModel):
    """
    Final structured representation of the job description — the
    single object every later phase (taxonomy, scoring, reasoning)
    reads from. Nothing downstream should ever re-parse
    `data/job_description.md` directly; this is the contract.
    """

    title: str
    company: str
    location_raw: str
    employment_type: str
    raw_text: str
    sections: list[Section] = Field(default_factory=list)

    experience: ExperienceRequirement
    required_skills: list[RequirementItem] = Field(default_factory=list)
    preferred_skills: list[RequirementItem] = Field(default_factory=list)
    behavioral_requirements: list[RequirementItem] = Field(default_factory=list)
    negative_signals: list[RequirementItem] = Field(default_factory=list)
    ideal_profile_statements: list[RequirementItem] = Field(default_factory=list)
    geographic_preference: GeographicPreference
    notice_period_preference: NoticePeriodPreference

    requirement_clusters: list[RequirementCluster] = Field(default_factory=list)

    def clusters_pending_embedding(self) -> list[RequirementCluster]:
        """
        Convenience accessor for Phase 5: the clusters that still need
        an embedding computed. Once the Embedding Engine exists, its
        job is to call this, embed `description_text` for each, and
        write the result back into `cluster.embedding` — no other field
        on this object needs to change.
        """
        return [c for c in self.requirement_clusters if c.embedding is None]
