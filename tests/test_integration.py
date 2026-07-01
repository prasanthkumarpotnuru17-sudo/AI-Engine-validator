"""
End-to-end integration test for the Candidate Processing Layer.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
from main import main
from tests.test_jd_analyzer import MINI_JD
from tests.test_candidate_parser import VALID_CANDIDATE_DATA


def test_pipeline_integration(tmp_path: Path) -> None:
    # 1. Create dummy candidates.jsonl
    candidates_file = tmp_path / "candidates.jsonl"
    candidates_file.write_text(json.dumps(VALID_CANDIDATE_DATA) + "\n", encoding="utf-8")

    # 2. Create dummy job_description.md
    jd_file = tmp_path / "job_description.md"
    jd_file.write_text(MINI_JD, encoding="utf-8")

    # 3. Output file path
    out_file = tmp_path / "submission.csv"

    # 4. Run main entrypoint
    argv = [
        "--candidates", str(candidates_file),
        "--jd", str(jd_file),
        "--out", str(out_file),
        "--log-level", "DEBUG"
    ]
    
    exit_code = main(argv)
    assert exit_code == 0
    assert out_file.exists()
