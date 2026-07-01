"""
Unit tests for the Job Description Analyzer (Phase 2).

Covers each collaborator independently (SectionParser,
RequirementExtractor, RequirementClusterBuilder) using small,
hand-written markdown fixtures, plus one end-to-end test against the
real `data/job_description.md` to catch regressions against the
actual hackathon JD specifically.

Note on execution: this project's dependencies (pydantic,
pydantic-settings) require network access to install and were not
available in the authoring sandbox, so these tests are written against
the implementation but have not been executed here. The pure-string
parsing logic (heading splitting, paragraph splitting, bold-label
extraction, year-range regex, disqualifier trigger matching) was
validated separately with dependency-free reimplementations against
the real JD text — see the Phase 2 explanation for what was checked.
Run `pytest tests/test_jd_analyzer.py -v` after `pip install -r
requirements.txt` to execute for real.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.parser.jd.analyzer import JobDescriptionAnalyzer
from app.parser.jd.cluster_builder import RequirementClusterBuilder
from app.parser.jd.markdown_reader import MarkdownReader
from app.parser.jd.models import RawRequirements, RequirementItem
from app.parser.jd.requirement_extractor import RequirementExtractor
from app.parser.jd.section_parser import PREAMBLE_HEADING, SectionParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_JD_PATH = PROJECT_ROOT / "data" / "job_description.md"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

MINI_JD = """\
Job Description: Test Role

**Company:** TestCo

**Location:** Testville

**Employment Type:** Full-time

**Experience Required:** 3–6 years

# Intro

Some scene-setting prose with no structured requirements.

## Things you absolutely need

Production experience with **widgets**.

Strong **testing** discipline.

## Things we'd like you to have but won't reject you for

Familiarity with gadgets.

## Things we explicitly do NOT want

This is commentary that should be skipped.

**Job hoppers.** If you change jobs every year, this isn't for you.

# On location, comp, and logistics

**Location:** Pune preferred. We don't sponsor work visas.

**Notice period:** sub-30-day preferred. We can buy out up to 30 days.

# How to read between the lines

The ideal candidate is roughly:

4-5 years total experience, of which 2-3 are in applied testing roles.

Has shipped at least one production widget system.

We are aware this is a narrow profile in a 100K candidate pool.
"""


@pytest.fixture
def mini_jd_path(tmp_path: Path) -> Path:
    path = tmp_path / "job_description.md"
    path.write_text(MINI_JD, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# MarkdownReader
# ---------------------------------------------------------------------------

class TestMarkdownReader:
    def test_reads_and_normalizes_line_endings(self, tmp_path: Path) -> None:
        path = tmp_path / "jd.md"
        path.write_bytes(b"Line one\r\nLine two\r\n\r\n\r\n\r\nLine three\n")
        text = MarkdownReader().read_and_clean(path)
        assert "\r" not in text
        assert "\n\n\n" not in text  # collapsed to at most a double newline

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            MarkdownReader().read_and_clean(tmp_path / "does_not_exist.md")

    def test_strips_trailing_whitespace_per_line(self, tmp_path: Path) -> None:
        path = tmp_path / "jd.md"
        path.write_text("Heading   \nBody text\n", encoding="utf-8")
        text = MarkdownReader().read_and_clean(path)
        assert "Heading   \n" not in text
        assert "Heading\n" in text


# ---------------------------------------------------------------------------
# SectionParser
# ---------------------------------------------------------------------------

class TestSectionParser:
    def test_preamble_captured_before_first_heading(self) -> None:
        sections = SectionParser().parse(MINI_JD)
        assert sections[0].heading == PREAMBLE_HEADING
        assert "Company" in sections[0].raw_text

    def test_headings_split_regardless_of_nesting(self) -> None:
        sections = SectionParser().parse(MINI_JD)
        headings = [s.heading for s in sections]
        assert "Things you absolutely need" in headings
        assert "Things we'd like you to have but won't reject you for" in headings
        # H2 sections should be flat entries, not nested inside the H1
        # "Intro" section content.
        skills_section = next(s for s in sections if s.heading == "Things you absolutely need")
        assert skills_section.level == 2

    def test_paragraphs_split_on_blank_lines(self) -> None:
        sections = SectionParser().parse(MINI_JD)
        skills_section = next(s for s in sections if s.heading == "Things you absolutely need")
        assert len(skills_section.paragraphs) == 2

    def test_empty_text_produces_no_sections(self) -> None:
        assert SectionParser().parse("") == []


# ---------------------------------------------------------------------------
# RequirementExtractor
# ---------------------------------------------------------------------------

class TestRequirementExtractor:
    @pytest.fixture
    def raw(self) -> RawRequirements:
        sections = SectionParser().parse(MINI_JD)
        return RequirementExtractor().extract(sections)

    def test_preamble_metadata_extracted(self, raw: RawRequirements) -> None:
        assert raw.company == "TestCo"
        assert "Testville" in raw.location_raw
        assert raw.employment_type == "Full-time"
        assert raw.title == "Test Role"

    def test_experience_band_parsed(self, raw: RawRequirements) -> None:
        assert raw.experience.min_years == 3
        assert raw.experience.max_years == 6

    def test_required_and_preferred_skills_counts(self, raw: RawRequirements) -> None:
        assert len(raw.required_skills) == 2
        assert len(raw.preferred_skills) == 1

    def test_negative_signals_skip_intro_paragraph(self, raw: RawRequirements) -> None:
        # Only the bold-lead "Job hoppers." item should survive, not the
        # "This is commentary..." intro paragraph.
        names = [item.name for item in raw.negative_signals]
        assert "Job hoppers" in names
        assert not any("commentary" in n.lower() for n in names)

    def test_bold_label_used_as_name(self, raw: RawRequirements) -> None:
        job_hoppers = next(item for item in raw.negative_signals if item.name == "Job hoppers")
        assert "change jobs every year" in job_hoppers.text

    def test_geographic_extraction(self, raw: RawRequirements) -> None:
        assert "pune" in raw.geographic_preference.preferred_cities
        assert raw.geographic_preference.visa_sponsorship_available is False

    def test_notice_period_extraction(self, raw: RawRequirements) -> None:
        assert raw.notice_period_preference.soft_threshold_days == 30
        assert raw.notice_period_preference.buyout_cap_days == 30

    def test_ideal_profile_numeric_extraction(self, raw: RawRequirements) -> None:
        assert raw.experience.ideal_min_years == 4
        assert raw.experience.ideal_max_years == 5
        assert raw.experience.ideal_applied_ml_min_years == 2
        assert raw.experience.ideal_applied_ml_max_years == 3

    def test_ideal_profile_statements_exclude_numeric_and_meta_sentences(
        self, raw: RawRequirements
    ) -> None:
        texts = [item.text.lower() for item in raw.ideal_profile_statements]
        assert not any("4-5 years total experience" in t for t in texts)
        assert not any("100k candidate pool" in t for t in texts)
        assert any("shipped at least one production widget" in t for t in texts)


# ---------------------------------------------------------------------------
# RequirementClusterBuilder
# ---------------------------------------------------------------------------

class TestRequirementClusterBuilder:
    def test_builds_clusters_with_correct_tiers(self) -> None:
        raw = RawRequirements(
            required_skills=[RequirementItem(name="Widgets", text="Widget text", source_section="s")],
            preferred_skills=[RequirementItem(name="Gadgets", text="Gadget text", source_section="s")],
            ideal_profile_statements=[
                RequirementItem(name="Shipped X", text="Shipped X text", source_section="s")
            ],
        )
        clusters = RequirementClusterBuilder().build(raw)
        tiers = {c.tier for c in clusters}
        assert tiers == {"required", "preferred", "ideal_profile"}
        assert len(clusters) == 3

    def test_cluster_ids_are_unique_even_with_duplicate_names(self) -> None:
        raw = RawRequirements(
            required_skills=[
                RequirementItem(name="Python", text="text one", source_section="s"),
                RequirementItem(name="Python", text="text two", source_section="s"),
            ],
        )
        clusters = RequirementClusterBuilder().build(raw)
        ids = [c.cluster_id for c in clusters]
        assert len(ids) == len(set(ids))

    def test_embedding_is_none_until_phase_5(self) -> None:
        raw = RawRequirements(
            required_skills=[RequirementItem(name="Python", text="text", source_section="s")]
        )
        clusters = RequirementClusterBuilder().build(raw)
        assert all(c.embedding is None for c in clusters)


# ---------------------------------------------------------------------------
# JobDescriptionAnalyzer (end-to-end)
# ---------------------------------------------------------------------------

class TestJobDescriptionAnalyzerMiniFixture:
    def test_end_to_end_on_mini_jd(self, mini_jd_path: Path) -> None:
        jd = JobDescriptionAnalyzer().analyze(mini_jd_path)
        assert jd.title == "Test Role"
        assert jd.company == "TestCo"
        assert jd.experience.min_years == 3
        assert jd.experience.max_years == 6
        assert len(jd.required_skills) == 2
        assert len(jd.preferred_skills) == 1
        assert len(jd.requirement_clusters) == (
            len(jd.required_skills) + len(jd.preferred_skills) + len(jd.ideal_profile_statements)
        )
        assert jd.clusters_pending_embedding() == jd.requirement_clusters


@pytest.mark.skipif(not REAL_JD_PATH.exists(), reason="data/job_description.md not present")
class TestJobDescriptionAnalyzerRealJD:
    """
    Regression test against the actual hackathon JD. These numbers are
    a snapshot of the real document as of Phase 2 implementation — if
    this test starts failing after `data/job_description.md` is
    updated, that's expected and the assertions should be revisited,
    not silently loosened.
    """

    @pytest.fixture(scope="class")
    def jd(self):
        return JobDescriptionAnalyzer().analyze(REAL_JD_PATH)

    def test_title_and_company(self, jd) -> None:
        assert "Senior AI Engineer" in jd.title
        assert "Redrob" in jd.company

    def test_experience_band(self, jd) -> None:
        assert jd.experience.min_years == 5
        assert jd.experience.max_years == 9
        assert jd.experience.ideal_min_years == 6
        assert jd.experience.ideal_max_years == 8
        assert jd.experience.ideal_applied_ml_min_years == 4
        assert jd.experience.ideal_applied_ml_max_years == 5

    def test_required_skills_count(self, jd) -> None:
        # embeddings-retrieval, vector DB/hybrid search, Python, eval frameworks
        assert len(jd.required_skills) == 4

    def test_preferred_skills_count(self, jd) -> None:
        # LLM fine-tuning, LTR, HR-tech domain, distributed systems, OSS
        assert len(jd.preferred_skills) == 5

    def test_negative_signals_include_both_sources(self, jd) -> None:
        names = {item.name for item in jd.negative_signals}
        # from "What we mean by 5-9 years" disqualifiers
        assert "pure_research_only" in names
        assert "recent_only_llm_wrapper" in names
        assert "architecture_drift" in names
        # from "Things we explicitly do NOT want"
        assert "Title-chasers" in names
        assert "Framework enthusiasts" in names

    def test_geographic_preference(self, jd) -> None:
        assert "pune" in jd.geographic_preference.preferred_cities
        assert "noida" in jd.geographic_preference.preferred_cities
        assert "hyderabad" in jd.geographic_preference.welcomed_cities
        assert jd.geographic_preference.visa_sponsorship_available is False

    def test_notice_period(self, jd) -> None:
        assert jd.notice_period_preference.soft_threshold_days == 30
        assert jd.notice_period_preference.buyout_cap_days == 30

    def test_requirement_clusters_ready_for_embedding(self, jd) -> None:
        assert len(jd.requirement_clusters) > 0
        assert all(c.embedding is None for c in jd.requirement_clusters)
        assert len(jd.clusters_pending_embedding()) == len(jd.requirement_clusters)
