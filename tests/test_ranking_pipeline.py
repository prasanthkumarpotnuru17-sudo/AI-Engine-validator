"""
Integration and end-to-end tests for the RankingPipeline and CSVGenerator.
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from datetime import date
import pytest
from app.config.settings import Settings
from app.ranking.pipeline import RankingPipeline
from app.ranking.csv_generator import CSVGenerator
from tests.test_candidate_parser import VALID_CANDIDATE_DATA

MINI_JD = """Job Description: Test ML Role

**Company:** TestCo
**Location:** Pune
**Employment Type:** Full-time
**Experience Required:** 3-6 years

## Things you absolutely need
Production experience with **widgets**.
Strong **testing** discipline.
Programming experience in **Python**.
"""


def test_ranking_pipeline_e2e(tmp_path: Path) -> None:
    # 1. Write dummy candidates JSONL file
    candidates_file = tmp_path / "candidates.jsonl"
    with open(candidates_file, "w", encoding="utf-8") as f:
        # Write one valid candidate
        f.write(json.dumps(VALID_CANDIDATE_DATA) + "\n")
        # Write one candidate with some invalid fields to test filter rejection
        invalid_cand = dict(VALID_CANDIDATE_DATA)
        invalid_cand["candidate_id"] = "CAND_0000002"
        # Make it rejected due to future signup
        invalid_cand["redrob_signals"] = dict(invalid_cand["redrob_signals"])
        invalid_cand["redrob_signals"]["signup_date"] = "2029-01-01"
        f.write(json.dumps(invalid_cand) + "\n")

    # 2. Write dummy JD file
    jd_file = tmp_path / "job_description.md"
    jd_file.write_text(MINI_JD, encoding="utf-8")

    # 3. Instantiate pipeline using mock embedding cache directory
    settings = Settings(
        cache_dir=tmp_path / "cache",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # Ensure cache directory is created
    settings.cache_dir.mkdir(parents=True, exist_ok=True)

    pipeline = RankingPipeline(settings=settings, reference_date=date(2026, 7, 1))
    
    # 4. Run the pipeline
    top_results, all_traces, metrics = pipeline.run(
        candidates_path=candidates_file,
        jd_path=jd_file,
        top_n=100
    )

    # 5. Assertions
    # Candidate 2 was rejected, only 1 candidate was scored
    assert metrics["total_processed"] == 2
    assert metrics["rejected_count"] == 1
    assert metrics["scored_count"] == 1
    assert len(top_results) == 1
    assert len(all_traces) == 1

    processed, trace, reasoning = top_results[0]
    assert processed.candidate.candidate_id == "CAND_0000001"
    assert trace.final_score > 0.0
    assert len(reasoning) > 0

    # 6. Test CSV writing
    out_csv = tmp_path / "submission.csv"
    csv_gen = CSVGenerator()
    csv_gen.write_csv(top_results, out_csv)

    # Verify CSV headers and content
    assert out_csv.exists()
    with open(out_csv, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert len(reader) == 2  # Header + 1 data row
        assert reader[0] == ["candidate_id", "rank", "score", "reasoning"]
        assert reader[1][0] == "CAND_0000001"
        assert reader[1][1] == "1"
        assert float(reader[1][2]) == pytest.approx(trace.final_score, abs=1e-2)
        assert reader[1][3] == reasoning
