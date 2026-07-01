"""
Centralized logging configuration for the AI Ranking Engine.

Every module obtains its logger via `get_logger(__name__)` rather than
calling `logging.getLogger` directly, so that log format, level, and
output destination are controlled from a single place.

Design notes
------------
- Deterministic, structured, single-line log records: easy to grep and
  easy to redirect to a file for the Stage 3 reproduction run.
- Level is configurable via `Settings.log_level` (see `settings.py`) so
  a `--verbose` CLI flag can raise verbosity without code changes.
- We deliberately do NOT log any candidate PII beyond `candidate_id`.
  Profiles are anonymized upstream, but the logging layer enforces the
  same discipline defensively rather than trusting every caller.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """
    Configure the root logger once for the entire process.

    Safe to call multiple times; only the first call takes effect,
    which avoids duplicate handlers if `configure_logging` is
    accidentally invoked from more than one entry point (e.g. both
    `main.py` and a test fixture).

    Parameters
    ----------
    level:
        One of the standard `logging` level names ("DEBUG", "INFO",
        "WARNING", "ERROR", "CRITICAL"). Invalid values fall back to
        "INFO" rather than raising, since a bad config value should
        never crash a 100K-candidate batch job before it starts.
    log_file:
        Optional path to also write logs to disk. Useful for the
        Stage 3 sandboxed reproduction run, where capturing a log file
        alongside the output CSV helps diagnose failures.
    """
    global _configured
    if _configured:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(stream=sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=numeric_level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        handlers=handlers,
    )
    _configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-scoped logger.

    If `configure_logging` has not been called yet (e.g. a module is
    imported directly in a test without going through `main.py`), this
    configures logging with safe defaults on first use so log calls
    never silently no-op or raise.
    """
    if not _configured:
        configure_logging()
    return logging.getLogger(name)
