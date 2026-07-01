"""
Section Parser: splits cleaned markdown text into logical sections.

Splits sequentially on any markdown heading line (`#`, `##`, `###`,
...), regardless of nesting level. This is a deliberate simplification
over building a true heading tree: the Requirement Extractor
classifies sections by heading *text* (keyword matching), not by
position in a hierarchy, so a flat list of (heading, level, content)
is exactly the shape it needs — nesting information is preserved in
`level` for anything that wants it later, but nothing currently does.

This also makes the parser robust to the JD's own stated volatility
("the JD changes every six months"): if a future JD version moves a
subsection to a different nesting depth, or promotes an H2 to an H1,
flat sequential splitting still produces a section with the same
heading text and content — the extractor's keyword classification
doesn't care about level.
"""

from __future__ import annotations

import re
from typing import Protocol

from app.config.logging_config import get_logger
from app.parser.jd.models import Section

logger = get_logger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$", re.MULTILINE)

PREAMBLE_HEADING = "__preamble__"


class SectionParserProtocol(Protocol):
    def parse(self, text: str) -> list[Section]: ...


def _split_paragraphs(raw_text: str) -> list[str]:
    """Blank-line-delimited paragraphs, cleaned of surrounding whitespace."""
    blocks = re.split(r"\n\s*\n", raw_text.strip())
    return [b.strip() for b in blocks if b.strip()]


class SectionParser:
    """
    Splits text into a flat list of `Section` objects. Text before the
    first heading becomes a `__preamble__` section (level 0) — this is
    where the JD's title and bold `**Label:** value` metadata lines
    live, and the Requirement Extractor handles it as a special case
    rather than trying to force it into the same paragraph-classification
    logic as prose sections.
    """

    def parse(self, text: str) -> list[Section]:
        matches = list(_HEADING_RE.finditer(text))
        sections: list[Section] = []

        preamble_end = matches[0].start() if matches else len(text)
        preamble_text = text[:preamble_end].strip()
        if preamble_text:
            sections.append(
                Section(
                    heading=PREAMBLE_HEADING,
                    level=0,
                    raw_text=preamble_text,
                    paragraphs=_split_paragraphs(preamble_text),
                )
            )

        for i, match in enumerate(matches):
            level = len(match.group(1))
            heading = match.group(2).strip()
            content_start = match.end()
            content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            raw_content = text[content_start:content_end].strip()

            sections.append(
                Section(
                    heading=heading,
                    level=level,
                    raw_text=raw_content,
                    paragraphs=_split_paragraphs(raw_content),
                )
            )

        if not sections:
            logger.warning("No sections found — job description may be malformed or empty")
        else:
            logger.info("Parsed %d sections from job description", len(sections))

        return sections
