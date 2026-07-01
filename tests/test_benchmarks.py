"""
Runtime and memory benchmarks to verify computing constraints (under 5 minutes, under 16GB RAM).
"""

from __future__ import annotations

import time
import json
from pathlib import Path
from datetime import date
import pytest
from app.config.settings import Settings
from app.ranking.pipeline import RankingPipeline, get_peak_memory_mb
from tests.test_candidate_parser import VALID_CANDIDATE_DATA

BENCHMARK_JD = """Job Description: Benchmark AI Engineer

**Company:** BenchmarkCo
**Location:** Pune
**Employment Type:** Full-time
**Experience Required:** 5-9 years

## Things you absolutely need
Production experience with **widgets** and scalable code.
Strong **testing** and continuous integration.
Deep experience with **Python** programming.
"""


def test_runtime_and_memory_benchmark(tmp_path: Path) -> None:
    # 1. Generate a candidates dataset with 50 candidates to simulate processing load
    candidates_file = tmp_path / "benchmark_candidates.jsonl"
    with open(candidates_file, "w", encoding="utf-8") as f:
        for i in range(50):
            cand = dict(VALID_CANDIDATE_DATA)
            cand["candidate_id"] = f"CAND_{i:07d}"
            # Mutate names/companies slightly to prevent absolute duplicate caching checks
            cand["profile"] = dict(cand["profile"])
            cand["profile"]["anonymized_name"] = f"Candidate Name {i}"
            f.write(json.dumps(cand) + "\n")

    # 2. Write JD file
    jd_file = tmp_path / "benchmark_jd.md"
    jd_file.write_text(BENCHMARK_JD, encoding="utf-8")

    # 3. Pipeline settings with temporary cache directory
    settings = Settings(
        cache_dir=tmp_path / "cache",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    settings.cache_dir.mkdir(parents=True, exist_ok=True)

    # 4. Measure initial memory and warm up pipeline model load
    pipeline = RankingPipeline(settings=settings, reference_date=date(2026, 7, 1))
    _ = pipeline.embedding_engine.model  # Trigger lazy loading outside the timer
    mem_before = get_peak_memory_mb()
    start_time = time.perf_counter()

    # 5. Run pipeline
    top_results, _, metrics = pipeline.run(
        candidates_path=candidates_file,
        jd_path=jd_file,
        top_n=100
    )

    elapsed = time.perf_counter() - start_time
    mem_after = get_peak_memory_mb()

    # 6. Performance asserts
    assert len(top_results) == 50
    assert elapsed < 30.0, f"Benchmark took too long: {elapsed:.2f} seconds"
    assert mem_after < 16384.0, f"Benchmark exceeded memory limit: {mem_after:.2f} MB"

    print(f"\nBenchmark completed successfully:")
    print(f"  Processed 50 candidates in {elapsed:.2f} seconds (average {(elapsed/50)*1000:.1f}ms per candidate).")
    print(f"  Peak memory working set: {mem_after:.2f} MB (change from start: {mem_after - mem_before:.2f} MB).")
