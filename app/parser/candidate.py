"""
Candidate parser for streaming and validating candidate profiles.

Handles memory-efficient streaming of .jsonl files, parsing raw records,
and validating them against the Candidate Pydantic model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Generator

from pydantic import ValidationError

from app.models.candidate import Candidate

logger = logging.getLogger(__name__)


class CandidateParser:
    """
    Parser for candidate profiles in JSONLines format.
    Streams files line-by-line to stay memory-efficient for large datasets (e.g. 100k+ records).
    """

    def __init__(self) -> None:
        self.total_records = 0
        self.successful_records = 0
        self.failed_records = 0

    def parse_stream(self, file_path: Path) -> Generator[Candidate, None, None]:
        """
        Streams and validates Candidates from a .jsonl file.
        Yields fully validated Candidate models. Malformed lines or records that
        fail Pydantic schema validation are logged and skipped.
        """
        self.total_records = 0
        self.successful_records = 0
        self.failed_records = 0

        logger.info("Starting candidate streaming from %s", file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Candidates file not found at: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                self.total_records += 1
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    self.failed_records += 1
                    logger.warning(
                        "Line %d is not valid JSON. Error: %s. Content: %.100s",
                        line_idx,
                        e,
                        line,
                    )
                    continue

                try:
                    candidate = Candidate.model_validate(data)
                    self.successful_records += 1
                    yield candidate
                except ValidationError as e:
                    self.failed_records += 1
                    cand_id = data.get("candidate_id", "UNKNOWN_ID") if isinstance(data, dict) else "UNKNOWN_ID"
                    logger.warning(
                        "Validation failed for candidate %s at line %d. Validation error: %s",
                        cand_id,
                        line_idx,
                        e,
                    )
                    continue

        logger.info(
            "Finished streaming candidates. Total processed lines: %d, Success: %d, Failed/Skipped: %d",
            self.total_records,
            self.successful_records,
            self.failed_records,
        )
