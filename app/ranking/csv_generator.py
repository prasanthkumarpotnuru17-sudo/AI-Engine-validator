"""
CSV Generator for writing the final ranking submission.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from app.models.candidate import ProcessedCandidate
from app.scoring.models import ScoreTrace

logger = logging.getLogger(__name__)


class CSVGenerator:
    """Writes the final candidate ranking results to a submission CSV."""

    def write_csv(
        self,
        ranked_results: list[tuple[ProcessedCandidate, ScoreTrace, str]],
        output_path: Path
    ) -> None:
        """
        Write ranked candidates to CSV.
        Headers: candidate_id, rank, score, reasoning
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info("Writing submission CSV to %s...", output_path)
        
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])
            
            for idx, (processed, trace, reasoning) in enumerate(ranked_results, start=1):
                writer.writerow([
                    processed.candidate.candidate_id,
                    idx,
                    f"{trace.final_score:.6f}",
                    reasoning
                ])
                
        logger.info("Submission CSV successfully written: %d rows", len(ranked_results))
