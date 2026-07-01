"""
Job Description Analyzer: orchestrates the four collaborators
(MarkdownReader, SectionParser, RequirementExtractor,
RequirementClusterBuilder) into a single `JobDescription`.

This is the Dependency Inversion piece of the design: `JobDescriptionAnalyzer`
depends on the four `*Protocol` interfaces defined alongside each
component, not on their concrete classes. Default wiring uses the real
implementations, but a test can inject fakes/mocks for any of the four
stages independently — e.g. testing "does the analyzer assemble
`JobDescription` correctly" with a hand-built `RawRequirements` fixture
and a fake extractor, without touching regex parsing at all.
"""

from __future__ import annotations

from pathlib import Path

from app.config.logging_config import get_logger
from app.parser.jd.cluster_builder import ClusterBuilderProtocol, RequirementClusterBuilder
from app.parser.jd.markdown_reader import MarkdownReader, MarkdownReaderProtocol
from app.parser.jd.models import JobDescription
from app.parser.jd.requirement_extractor import RequirementExtractor, RequirementExtractorProtocol
from app.parser.jd.section_parser import SectionParser, SectionParserProtocol

logger = get_logger(__name__)


class JobDescriptionAnalyzer:
    """
    Facade over the JD-parsing pipeline:

        raw text -> sections -> raw requirements -> clusters -> JobDescription

    Each stage's output is a typed model (`Section`, `RawRequirements`,
    `RequirementCluster`), so the pipeline can be unit tested stage by
    stage as well as end to end.
    """

    def __init__(
        self,
        reader: MarkdownReaderProtocol | None = None,
        section_parser: SectionParserProtocol | None = None,
        requirement_extractor: RequirementExtractorProtocol | None = None,
        cluster_builder: ClusterBuilderProtocol | None = None,
    ) -> None:
        self._reader = reader or MarkdownReader()
        self._section_parser = section_parser or SectionParser()
        self._requirement_extractor = requirement_extractor or RequirementExtractor()
        self._cluster_builder = cluster_builder or RequirementClusterBuilder()

    def analyze(self, path: Path) -> JobDescription:
        """
        Read, parse, extract, and cluster the job description at
        `path`, returning the fully structured `JobDescription`.
        """
        raw_text = self._reader.read_and_clean(path)
        sections = self._section_parser.parse(raw_text)
        raw_requirements = self._requirement_extractor.extract(sections)
        clusters = self._cluster_builder.build(raw_requirements)

        job_description = JobDescription(
            title=raw_requirements.title,
            company=raw_requirements.company,
            location_raw=raw_requirements.location_raw,
            employment_type=raw_requirements.employment_type,
            raw_text=raw_text,
            sections=sections,
            experience=raw_requirements.experience,
            required_skills=raw_requirements.required_skills,
            preferred_skills=raw_requirements.preferred_skills,
            behavioral_requirements=raw_requirements.behavioral_requirements,
            negative_signals=raw_requirements.negative_signals,
            ideal_profile_statements=raw_requirements.ideal_profile_statements,
            geographic_preference=raw_requirements.geographic_preference,
            notice_period_preference=raw_requirements.notice_period_preference,
            requirement_clusters=clusters,
        )

        logger.info(
            "Job description analysis complete: %r at %r — %d requirement clusters ready for embedding",
            job_description.title,
            job_description.company,
            len(job_description.requirement_clusters),
        )
        return job_description
