"""
Job Description Analyzer package.

Public API: `JobDescriptionAnalyzer.analyze(path) -> JobDescription`.
Everything else in this package (reader, section parser, extractor,
cluster builder) is an internal collaborator — later phases should
import `JobDescriptionAnalyzer` and `JobDescription` from here, not
reach into the submodules directly.
"""

from app.parser.jd.analyzer import JobDescriptionAnalyzer
from app.parser.jd.models import (
    ExperienceRequirement,
    GeographicPreference,
    JobDescription,
    NoticePeriodPreference,
    RequirementCluster,
    RequirementItem,
    Section,
)

__all__ = [
    "JobDescriptionAnalyzer",
    "JobDescription",
    "ExperienceRequirement",
    "GeographicPreference",
    "NoticePeriodPreference",
    "RequirementCluster",
    "RequirementItem",
    "Section",
]
