"""
Core runtime settings for the AI Ranking Engine.

Distinct from `scoring_config.py`: this module holds *operational*
configuration (paths, compute budget, model selection, determinism),
while `scoring_config.py` holds *domain* configuration (weights,
multipliers, thresholds derived from the JD). Splitting them keeps a
future "swap the embedding model" change from touching the same file
as a "recalibrate the consistency floor" change.

Values here are readable from environment variables (via
pydantic-settings), so the compute environment described in the
hackathon submission portal (e.g. a specific data directory or a
lower-memory CI box) can override defaults without code changes —
this matters directly for Stage 3 reproduction, which runs in a
sandboxed container we do not control the working directory of.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class ComputeBudget(BaseSettings):
    """
    Hard constraints from the submission spec. These are asserted
    against at runtime (see `app/utils/budget.py`, later phase) rather
    than just documented — a benchmark that silently exceeds budget in
    development and only fails at Stage 3 reproduction is a bug we can
    catch ourselves first.
    """

    max_runtime_seconds: int = Field(default=300)  # 5 minutes
    max_memory_gb: float = Field(default=16.0)
    max_disk_gb: float = Field(default=5.0)


class Settings(BaseSettings):
    """
    Top-level application settings, overridable via environment
    variables prefixed `RANKING_` (e.g. `RANKING_TOP_N=50`) or a
    `.env` file at the project root.
    """

    model_config = SettingsConfigDict(
        env_prefix="RANKING_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- I/O paths -----------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    output_dir: Path = Field(default=PROJECT_ROOT / "outputs")
    cache_dir: Path = Field(default=PROJECT_ROOT / "data" / "cache")

    candidates_file: Path = Field(default=PROJECT_ROOT / "data" / "candidates.jsonl")
    job_description_file: Path = Field(default=PROJECT_ROOT / "data" / "job_description.md")
    output_csv_name: str = Field(default="submission.csv")

    # --- Ranking behavior ------------------------------------------------
    top_n: int = Field(default=100, ge=1)

    # Fixed seed used anywhere randomness could otherwise appear
    # (e.g. shuffling ties before the deterministic tiebreak is
    # applied, or any stochastic component of the embedding backend).
    # Reproducibility at Stage 3 depends on this being fixed and never
    # read from system entropy.
    random_seed: int = Field(default=42)

    # --- Embedding backend -----------------------------------------------
    # A small, CPU-friendly local sentence-embedding model. Chosen for
    # (a) no network access required after first download/cache,
    # (b) fast batch inference on CPU across 100K career_history
    # entries within the precompute budget, (c) well-established
    # general-purpose semantic similarity performance. Swappable via
    # env var without touching embedding code.
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_batch_size: int = Field(default=256, ge=1)
    embedding_dim: int = Field(default=384, ge=1)

    # Below this cosine similarity, an unmatched skill string is left
    # "unclassified" rather than force-assigned to a taxonomy tier —
    # see the Skill Taxonomy design discussion on explainability.
    taxonomy_fallback_confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)

    # --- Logging -----------------------------------------------------------
    log_level: str = Field(default="INFO")
    log_to_file: bool = Field(default=True)

    # --- Compute budget --------------------------------------------------
    compute_budget: ComputeBudget = Field(default_factory=ComputeBudget)

    def resolved_paths(self) -> dict[str, Path]:
        """
        Ensure output/cache directories exist and return the resolved
        path set. Called once at startup by `main.py` rather than
        scattering `mkdir(parents=True, exist_ok=True)` calls across
        modules that happen to write files.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return {
            "data_dir": self.data_dir,
            "output_dir": self.output_dir,
            "cache_dir": self.cache_dir,
        }


def get_settings() -> Settings:
    """
    Return application settings.

    A function rather than a module-level singleton so tests can
    construct `Settings(candidates_file=..., top_n=10)` for a small
    fixture run without mutating global state that other tests depend
    on.
    """
    return Settings()
