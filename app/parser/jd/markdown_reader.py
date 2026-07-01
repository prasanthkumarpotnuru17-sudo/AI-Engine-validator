"""
Markdown Reader: reads and cleans `job_description.md`.

Single responsibility: get a clean, normalized text string off disk.
No parsing of structure happens here — that's the Section Parser's
job. This keeps "file I/O and text hygiene" separable from "document
structure understanding," so a future switch from local files to,
say, a string passed in from the backend doesn't touch section-parsing
code at all.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from app.config.logging_config import get_logger

logger = get_logger(__name__)

_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class MarkdownReaderProtocol(Protocol):
    """
    Narrow interface the analyzer depends on (Dependency Inversion):
    it only needs "give me clean text for this path," not any of the
    implementation details of how that happens. Lets tests substitute
    a fake reader that returns a fixed string without touching disk.
    """

    def read_and_clean(self, path: Path) -> str: ...


class MarkdownReader:
    """
    Reads a markdown file and applies minimal, structure-preserving
    cleanup:
      - normalizes line endings (CRLF/CR -> LF)
      - strips HTML comments (editorial notes that sometimes end up
        in hand-written JD documents)
      - strips trailing whitespace per line
      - collapses 3+ consecutive blank lines to exactly 2
        (paragraph-boundary noise, not content)

    Deliberately does NOT strip markdown syntax (bold markers,
    headings) — the Section Parser and Requirement Extractor need
    those markers intact to do their jobs. "Cleaning" here means
    removing incidental noise, not normalizing away structure.
    """

    def read_and_clean(self, path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Job description file not found: {path}")

        raw_bytes = path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            logger.warning("Job description file is not valid UTF-8; decoding with errors='replace'")
            text = raw_bytes.decode("utf-8", errors="replace")

        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _HTML_COMMENT_RE.sub("", text)
        text = _TRAILING_WS_RE.sub("\n", text)
        text = _MULTI_BLANK_RE.sub("\n\n", text)
        text = text.strip() + "\n"

        if len(text.strip()) < 200:
            logger.warning(
                "Job description at %s is suspiciously short (%d chars) after cleaning",
                path,
                len(text.strip()),
            )

        logger.info("Read and cleaned job description: %s (%d chars)", path, len(text))
        return text
