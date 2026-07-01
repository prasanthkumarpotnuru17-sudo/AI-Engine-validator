"""
Ranking Pipeline orchestrating loading, integrity filtering, scoring, sorting, tiebreaking, and metrics.
"""

from __future__ import annotations

import time
import logging
import hashlib
from pathlib import Path
from datetime import date
from typing import Generator

from app.config.settings import Settings, get_settings
from app.config.scoring_config import ScoringConfig, get_scoring_config
from app.parser.candidate import CandidateParser
from app.parser.jd.analyzer import JobDescriptionAnalyzer
from app.embeddings.engine import EmbeddingEngine
from app.taxonomy.engine import SkillTaxonomyEngine
from app.integrity.filter import IntegrityFilter
from app.scoring.engine import ScoringEngine
from app.scoring.models import ScoreTrace
from app.reasoning.generator import ReasoningGenerator
from app.models.candidate import Candidate, ProcessedCandidate, CandidateEmbeddings

logger = logging.getLogger(__name__)


def get_peak_memory_mb() -> float:
    """Robust fallback helper to get peak working set size on Windows/Linux in MB."""
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().peak_wset / (1024 * 1024)
    except Exception:
        try:
            import ctypes
            from ctypes import wintypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            GetProcessMemoryInfo = ctypes.windll.psapi.GetProcessMemoryInfo
            GetCurrentProcess = ctypes.windll.kernel32.GetCurrentProcess
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if GetProcessMemoryInfo(GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024 * 1024)
        except Exception:
            pass
    return 0.0


class RankingPipeline:
    """
    Orchestrates the candidate ranking process:
    - Streams and validates candidate profiles.
    - Filters profiles using the Integrity Filter.
    - Scores and tags candidate profiles.
    - Sorts with a deterministic tiebreaker.
    - Returns the final ranked traces and records metrics.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        scoring_config: ScoringConfig | None = None,
        reference_date: date | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.scoring_config = scoring_config or get_scoring_config()
        self.reference_date = reference_date or date(2026, 7, 1)

        # Initialize engines
        self.embedding_engine = EmbeddingEngine(self.settings)
        self.taxonomy_engine = SkillTaxonomyEngine(self.embedding_engine, self.settings)
        self.integrity_filter = IntegrityFilter(self.scoring_config, self.reference_date)
        self.scoring_engine = ScoringEngine(self.scoring_config, self.reference_date)
        self.reasoning_generator = ReasoningGenerator()

    def run(
        self,
        candidates_path: Path,
        jd_path: Path,
        top_n: int = 100
    ) -> tuple[list[tuple[ProcessedCandidate, ScoreTrace, str]], list[ScoreTrace], dict[str, float]]:
        """
        Run the ranking pipeline end-to-end.
        Returns:
            - A list of tuples containing: (ProcessedCandidate, ScoreTrace, reasoning_text) for top-N.
            - A list of all ScoreTraces for debugging/debug exports.
            - A dictionary of runtime and performance metrics.
        """
        start_time = time.perf_counter()

        # 1. Parse Job Description
        logger.info("Analyzing Job Description at %s...", jd_path)
        jd_analyzer = JobDescriptionAnalyzer()
        jd = jd_analyzer.analyze(jd_path)

        # Embed JD requirement clusters
        clusters_to_embed = jd.clusters_pending_embedding()
        if clusters_to_embed:
            logger.info("Embedding %d JD requirement clusters", len(clusters_to_embed))
            cluster_texts = [c.description_text for c in clusters_to_embed]
            cluster_embeddings = self.embedding_engine.get_embeddings_batch(cluster_texts)
            for cluster, emb in zip(clusters_to_embed, cluster_embeddings):
                cluster.embedding = emb

        # Reset embedding cache lookup stats
        # Adding lookup tracking attributes dynamically to keep EmbeddingEngine frozen
        if not hasattr(self.embedding_engine, "lookups_count"):
            self.embedding_engine.lookups_count = 0
            self.embedding_engine.hits_count = 0
        else:
            self.embedding_engine.lookups_count = 0
            self.embedding_engine.hits_count = 0

        # 2. Stream candidates & filter by integrity
        logger.info("Streaming and parsing candidates from %s...", candidates_path)
        candidate_parser = CandidateParser()
        
        parsed_candidates: list[Candidate] = []
        rejected_count = 0

        for cand in candidate_parser.parse_stream(candidates_path):
            is_valid, reasons = self.integrity_filter.validate(cand)
            if is_valid:
                parsed_candidates.append(cand)
            else:
                rejected_count += 1

        total_processed = candidate_parser.total_records
        scored_count = len(parsed_candidates)
        logger.info("Parsing complete. Scored candidates: %d, Integrity rejected: %d", scored_count, rejected_count)

        # 3. Batch embed career histories of valid candidates
        logger.info("Extracting career histories for embedding...")
        career_descriptions: list[str] = []
        for cand in parsed_candidates:
            for entry in cand.career_history:
                career_descriptions.append(entry.description)

        logger.info("Batch embedding %d career history entries...", len(career_descriptions))
        
        # Track hits before running batch
        initial_cache_size = len(self.embedding_engine._cache)
        
        # Count cache hit rate manually by checking what is already in cache
        hits = sum(1 for text in career_descriptions if hashlib.md5(text.strip().encode("utf-8")).hexdigest() in self.embedding_engine._cache)
        lookups = len(career_descriptions)

        all_embeddings = self.embedding_engine.get_embeddings_batch(career_descriptions)

        # 4. Assemble ProcessedCandidate structures and score them
        logger.info("Scoring candidates and generating trace logs...")
        candidate_score_pairs: list[tuple[ProcessedCandidate, ScoreTrace]] = []
        all_traces: list[ScoreTrace] = []
        vector_idx = 0

        for cand in parsed_candidates:
            cand_embs = []
            for entry in cand.career_history:
                cand_embs.append(all_embeddings[vector_idx])
                vector_idx += 1

            normalized_skills = self.taxonomy_engine.process_candidate_skills(cand)

            processed = ProcessedCandidate(
                candidate=cand,
                normalized_skills=normalized_skills,
                embeddings=CandidateEmbeddings(
                    candidate_id=cand.candidate_id,
                    career_history_embeddings=cand_embs
                )
            )

            trace = self.scoring_engine.score_candidate(processed, jd)
            candidate_score_pairs.append((processed, trace))
            all_traces.append(trace)

        # 5. Deterministic sorting and tiebreaking
        # Sorting key for reverse=False (ascending):
        # We want: score descending, career evidence descending, response rate descending, notice period ascending, candidate_id ascending.
        # So we negate score, career_evidence, and response rate.
        def sort_key(item: tuple[ProcessedCandidate, ScoreTrace]) -> tuple[float, float, float, int, str]:
            proc, tr = item
            return (
                -tr.final_score,
                -tr.career_evidence_score,
                -proc.candidate.redrob_signals.recruiter_response_rate,
                proc.candidate.redrob_signals.notice_period_days,
                proc.candidate.candidate_id
            )

        logger.info("Sorting and tiebreaking candidates...")
        candidate_score_pairs.sort(key=sort_key)

        # Select Top N
        top_pairs = candidate_score_pairs[:top_n]
        logger.info("Selected Top %d candidates.", len(top_pairs))

        # 6. Generate reasoning text for top candidates
        top_results: list[tuple[ProcessedCandidate, ScoreTrace, str]] = []
        for rank_idx, (processed, trace) in enumerate(top_pairs, start=1):
            reasoning = self.reasoning_generator.generate(trace, processed.candidate)
            top_results.append((processed, trace, reasoning))

        # Save model cache changes to disk
        self.embedding_engine.save_cache()

        # Compute execution metrics
        end_time = time.perf_counter()
        elapsed_seconds = end_time - start_time
        peak_mem_mb = get_peak_memory_mb()
        
        cache_hit_rate = (hits / lookups) if lookups > 0 else 1.0

        metrics = {
            "total_processed": float(total_processed),
            "rejected_count": float(rejected_count),
            "scored_count": float(scored_count),
            "runtime_seconds": elapsed_seconds,
            "peak_memory_mb": peak_mem_mb,
            "cache_hit_rate": cache_hit_rate
        }

        logger.info("Ranking Pipeline completed in %.2f seconds. Peak memory: %.2f MB", elapsed_seconds, peak_mem_mb)
        return top_results, all_traces, metrics
