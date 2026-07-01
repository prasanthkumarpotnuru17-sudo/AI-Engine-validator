"""
Entry point for the AI Ranking Engine.

    python main.py --candidates ./data/candidates.jsonl \
                    --jd ./data/job_description.txt \
                    --out ./outputs/submission.csv

This is intentionally a thin CLI wrapper. It owns argument parsing,
settings resolution, and logging setup; it does not own any ranking
logic itself. As each phase of the pipeline (`app/parser`,
`app/taxonomy`, `app/scoring`, `app/ranking`, ...) is implemented, its
entry point gets wired in here — the goal is that this file's shape
barely changes between now and the finished project, since the
single-command-reproducibility requirement from the submission spec
means this exact CLI contract cannot shift once the module wiring
starts.

Current status: Phase 1 (scaffolding) + Phase 2 (Job Description
Analyzer) are live. Running this now parses arguments, validates
paths, analyzes the job description into a structured `JobDescription`
with requirement clusters ready for embedding, logs a summary, and
stops — candidate loading and scoring (Phases 3-12) aren't wired in
yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config.logging_config import configure_logging, get_logger
from app.config.settings import get_settings
from app.ranking.pipeline import RankingPipeline
from app.ranking.csv_generator import CSVGenerator
import json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="rank",
        description="Redrob AI Ranking Engine — rank candidates against a job description.",
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Path to candidates.jsonl",
    )
    parser.add_argument(
        "--jd",
        type=Path,
        required=True,
        help="Path to the job description text file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to write the ranked submission CSV",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Override the number of ranked candidates to output (default: 100, per settings)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override log level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--debug-trace",
        type=Path,
        default=None,
        help="Optional path to write debug JSON ScoreTraces for demonstration/debugging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()

    if args.log_level:
        settings.log_level = args.log_level.upper()

    configure_logging(
        level=settings.log_level,
        log_file=(settings.output_dir / "run.log") if settings.log_to_file else None,
    )
    logger = get_logger(__name__)

    settings.resolved_paths()

    if not args.candidates.exists():
        logger.error("Candidates file not found: %s", args.candidates)
        return 1
    if not args.jd.exists():
        logger.error("Job description file not found: %s", args.jd)
        return 1

    top_n = args.top_n or settings.top_n

    logger.info("AI Ranking Engine starting")
    logger.info("  candidates file : %s", args.candidates)
    logger.info("  job description : %s", args.jd)
    logger.info("  output CSV      : %s", args.out)
    logger.info("  top_n           : %d", top_n)
    logger.info("  embedding model : %s", settings.embedding_model_name)
    logger.info("  random seed     : %d", settings.random_seed)

    # Initialize the ranking pipeline and CSV generator
    pipeline = RankingPipeline(settings)
    csv_gen = CSVGenerator()

    # Run the end-to-end pipeline
    top_results, all_traces, metrics = pipeline.run(
        candidates_path=args.candidates,
        jd_path=args.jd,
        top_n=top_n
    )

    # Write final submission CSV
    csv_gen.write_csv(top_results, args.out)

    # Optionally write debug traces
    if args.debug_trace:
        logger.info("Writing debug traces JSON to %s...", args.debug_trace)
        args.debug_trace.parent.mkdir(parents=True, exist_ok=True)
        serialized_traces = [t.model_dump() for t in all_traces]
        with open(args.debug_trace, "w", encoding="utf-8") as f:
            json.dump(serialized_traces, f, indent=2, default=str)
        logger.info("Debug traces successfully written.")

    # Print execution metrics
    logger.info("==================================================================")
    logger.info("AI Ranking Pipeline Summary Metrics:")
    logger.info("  Total candidates processed : %d", int(metrics["total_processed"]))
    logger.info("  Integrity Filter rejected  : %d", int(metrics["rejected_count"]))
    logger.info("  Candidates scored          : %d", int(metrics["scored_count"]))
    logger.info("  Embedding cache hit rate   : %.2f%%", metrics["cache_hit_rate"] * 100.0)
    logger.info("  Peak memory usage          : %.2f MB", metrics["peak_memory_mb"])
    logger.info("  Total runtime              : %.2f seconds", metrics["runtime_seconds"])
    logger.info("==================================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
