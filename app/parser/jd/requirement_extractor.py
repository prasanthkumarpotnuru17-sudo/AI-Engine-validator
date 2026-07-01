"""
Requirement Extractor: turns classified sections into structured
requirement data.

Two-stage design within this single class, mirroring how a human
would actually read the JD:
  1. Classify each section by heading (via `section_keywords`).
  2. Apply a category-specific extraction routine to that section's
     paragraphs.

Each category-specific routine is a small, independently testable
method — this is the Single Responsibility slice: "classify a
section" and "extract required-skill items" and "extract the
experience band" are different concerns that happen to be orchestrated
together, not one monolithic regex soup.
"""

from __future__ import annotations

import re
from typing import Protocol

from app.config.logging_config import get_logger
from app.config.scoring_config import get_scoring_config
from app.parser.jd.models import (
    ExperienceRequirement,
    GeographicPreference,
    NoticePeriodPreference,
    RawRequirements,
    RequirementItem,
    Section,
)
from app.parser.jd.section_keywords import classify_heading
from app.parser.jd.section_parser import PREAMBLE_HEADING
from app.utils.text import normalize

logger = get_logger(__name__)

_BOLD_LABEL_RE = re.compile(r"^\*\*([^*]+?)\*\*\.?\s*(.*)$", re.DOTALL)
_BOLD_ANY_RE = re.compile(r"\*\*([^*]+?)\*\*")
_METADATA_LINE_RE = re.compile(r"^\*\*([^:*]+):\*\*\s*(.+)$")
_YEAR_RANGE_RE = re.compile(r"(\d+)\s*(?:[–-]|[^0-9a-zA-Z\s])\s*(\d+)\s*years")
_MD_STRIP_RE = re.compile(r"\*\*|\*|__|_")


def _strip_markdown(text: str) -> str:
    """Remove bold/italic markers for a clean, embeddable/citable string."""
    return _MD_STRIP_RE.sub("", text).strip()


def _short_name(text: str, max_words: int = 6) -> str:
    """Fallback name for items with no bold lead phrase: first N words."""
    words = _strip_markdown(text).split()
    name = " ".join(words[:max_words])
    return name + ("…" if len(words) > max_words else "")


def _paragraph_name_and_text(paragraph: str) -> tuple[str, str]:
    """
    If a paragraph starts with a bold lead phrase ("**Title-chasers.**
    If your career..."), use that phrase as the item name. Otherwise
    fall back to a truncated first-words name. Either way, `text` is
    the full paragraph with markdown stripped.
    """
    match = _BOLD_LABEL_RE.match(paragraph.strip())
    clean_text = _strip_markdown(paragraph)
    if match:
        name = match.group(1).strip().rstrip(".")
        return name, clean_text
    return _short_name(paragraph), clean_text


class RequirementExtractorProtocol(Protocol):
    def extract(self, sections: list[Section]) -> RawRequirements: ...


class RequirementExtractor:
    """
    Extracts required/preferred skills, experience band, behavioral
    requirements, negative signals, geographic preference, notice
    period preference, and ideal-candidate statements from classified
    sections.
    """

    def __init__(self) -> None:
        # Reuse the same city lists the scoring engine already uses
        # (`scoring_config.GeographicMultipliers`) rather than
        # maintaining a second copy here — one source of truth for
        # "which cities count as preferred/welcomed."
        self._geo_config = get_scoring_config().geographic

    def extract(self, sections: list[Section]) -> RawRequirements:
        raw = RawRequirements()

        for section in sections:
            if section.heading == PREAMBLE_HEADING:
                self._extract_preamble(section, raw)
                continue

            category = classify_heading(normalize(section.heading))
            if category == "required_skills":
                raw.required_skills.extend(self._items_from_paragraphs(section))
            elif category == "preferred_skills":
                raw.preferred_skills.extend(self._items_from_paragraphs(section))
            elif category == "negative_signals":
                # This section always opens with an editorializing intro
                # paragraph ("This is the section most JDs skip...")
                # before the actual bold-lead disqualifier items. Only
                # bold-lead paragraphs are genuine exclusion rules; the
                # intro is commentary, not a rule to extract.
                raw.negative_signals.extend(
                    self._items_from_paragraphs(section, require_bold_label=True)
                )
            elif category == "experience_band":
                self._extract_experience_band(section, raw)
            elif category == "behavioral":
                raw.behavioral_requirements.extend(self._items_from_paragraphs(section))
            elif category == "geographic":
                self._extract_geographic(section, raw)
            elif category == "ideal_profile":
                self._extract_ideal_profile(section, raw)
            else:
                logger.debug("Section %r not classified — skipped for extraction", section.heading)

        # Fallback to parse experience numbers from preamble statement if not already parsed
        if raw.experience.raw_statement and (raw.experience.min_years is None or raw.experience.max_years is None):
            match = _YEAR_RANGE_RE.search(raw.experience.raw_statement)
            if match:
                if raw.experience.min_years is None:
                    raw.experience.min_years = float(match.group(1))
                if raw.experience.max_years is None:
                    raw.experience.max_years = float(match.group(2))

        self._log_summary(raw)
        return raw

    # -- category extractors ------------------------------------------------

    def _extract_preamble(self, section: Section, raw: RawRequirements) -> None:
        for paragraph in section.paragraphs:
            for line in paragraph.splitlines():
                line = line.strip()
                meta_match = _METADATA_LINE_RE.match(line)
                if meta_match:
                    label, value = normalize(meta_match.group(1)), meta_match.group(2).strip()
                    if "company" in label:
                        raw.company = value
                    elif "location" in label:
                        raw.location_raw = value
                    elif "employment" in label:
                        raw.employment_type = value
                    elif "experience" in label:
                        raw.experience.raw_statement = value
                elif not raw.title and line:
                    raw.title = line.replace("Job Description:", "").strip()

    def _items_from_paragraphs(
        self, section: Section, *, require_bold_label: bool = False
    ) -> list[RequirementItem]:
        items: list[RequirementItem] = []
        for paragraph in section.paragraphs:
            if require_bold_label and not _BOLD_LABEL_RE.match(paragraph.strip()):
                continue
            name, text = _paragraph_name_and_text(paragraph)
            if not text:
                continue
            items.append(RequirementItem(name=name, text=text, source_section=section.heading))
        return items

    def _extract_experience_band(self, section: Section, raw: RawRequirements) -> None:
        full_text = " ".join(section.paragraphs)
        match = _YEAR_RANGE_RE.search(full_text) or _YEAR_RANGE_RE.search(raw.experience.raw_statement)
        if match:
            raw.experience.min_years = float(match.group(1))
            raw.experience.max_years = float(match.group(2))

        # "This is a range, not a requirement" -> explicitly soft.
        raw.experience.is_hard_requirement = not bool(
            re.search(r"range,\s*not\s*a\s*requirement", full_text, re.IGNORECASE)
        )

        # Each "If ..." paragraph in this section is a stated disqualifier.
        # Named to match `scoring_config.JDDisqualifierMultipliers` field
        # names where the trigger is recognizable, so the trace from JD
        # text to config constant is explicit rather than implied.
        trigger_names = [
            (("pure research", "academic labs"), "pure_research_only"),
            (("langchain", "call openai"), "recent_only_llm_wrapper"),
            (("architecture", "tech lead"), "architecture_drift"),
        ]
        for paragraph in section.paragraphs:
            if not paragraph.strip().lower().startswith("if "):
                continue
            clean_text = _strip_markdown(paragraph)
            lowered = clean_text.lower()
            name = next(
                (canonical for keywords, canonical in trigger_names if any(k in lowered for k in keywords)),
                _short_name(paragraph),
            )
            raw.negative_signals.append(
                RequirementItem(name=name, text=clean_text, source_section=section.heading)
            )

    def _extract_geographic(self, section: Section, raw: RawRequirements) -> None:
        full_text = " ".join(section.paragraphs)
        normalized_text = normalize(full_text)

        raw.geographic_preference.preferred_cities = [
            city for city in self._geo_config.preferred_cities if city in normalized_text
        ]
        raw.geographic_preference.welcomed_cities = [
            city for city in self._geo_config.welcomed_cities if city in normalized_text
        ]
        raw.geographic_preference.visa_sponsorship_available = not bool(
            re.search(r"don'?t sponsor work visas|no visa sponsorship", full_text, re.IGNORECASE)
        )
        raw.geographic_preference.relocation_note = _strip_markdown(full_text)[:500]

        notice_match = re.search(r"sub-?(\d+)-?day", full_text, re.IGNORECASE)
        buyout_match = re.search(r"buy out up to (\d+) days?", full_text, re.IGNORECASE)
        raw.notice_period_preference = NoticePeriodPreference(
            soft_threshold_days=int(notice_match.group(1)) if notice_match else None,
            buyout_cap_days=int(buyout_match.group(1)) if buyout_match else None,
            note=_strip_markdown(full_text)[:300],
        )

    def _extract_ideal_profile(self, section: Section, raw: RawRequirements) -> None:
        full_text = " ".join(section.paragraphs)

        total_match = _YEAR_RANGE_RE.search(full_text)
        if total_match:
            raw.experience.ideal_min_years = float(total_match.group(1))
            raw.experience.ideal_max_years = float(total_match.group(2))

        applied_match = re.search(r"of which\s*(\d+)\s*(?:[–-]|[^0-9a-zA-Z\s])\s*(\d+)\s*are in applied", full_text, re.IGNORECASE)
        if applied_match:
            raw.experience.ideal_applied_ml_min_years = float(applied_match.group(1))
            raw.experience.ideal_applied_ml_max_years = float(applied_match.group(2))

        for paragraph in section.paragraphs:
            clean_text = _strip_markdown(paragraph)
            # Skip the sentence we already parsed numerically above and
            # the closing meta-commentary about pool size expectations —
            # neither is a matchable candidate-evidence statement.
            if _YEAR_RANGE_RE.search(paragraph) or "100k candidate pool" in clean_text.lower():
                continue
            if not clean_text or clean_text.lower().startswith("the "):
                continue
            raw.ideal_profile_statements.append(
                RequirementItem(
                    name=_short_name(paragraph),
                    text=clean_text,
                    source_section=section.heading,
                )
            )

    def _log_summary(self, raw: RawRequirements) -> None:
        logger.info(
            "Extraction summary — required: %d, preferred: %d, negative: %d, "
            "behavioral: %d, ideal_profile: %d, experience: %s-%s (ideal %s-%s)",
            len(raw.required_skills),
            len(raw.preferred_skills),
            len(raw.negative_signals),
            len(raw.behavioral_requirements),
            len(raw.ideal_profile_statements),
            raw.experience.min_years,
            raw.experience.max_years,
            raw.experience.ideal_min_years,
            raw.experience.ideal_max_years,
        )
