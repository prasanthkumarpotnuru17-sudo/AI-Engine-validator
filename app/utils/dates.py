"""
Date and duration utilities.

Used by:
- Phase 6 (Integrity Filter): comparing `duration_months` against the
  actual (start_date, end_date) delta to catch impossible profiles.
- Phase 7 (Experience Fit Score): computing the applied-ML-at-
  product-company ratio from `career_history`.

All "as of" comparisons use a single injected reference date rather
than `date.today()` scattered through the codebase, so a full pipeline
run is reproducible on any machine on any day — required for the
Stage 3 sandboxed reproduction, which may run at a different wall-clock
time than the original submission.
"""

from __future__ import annotations

from datetime import date


def months_between(start: date, end: date) -> int:
    """
    Whole calendar months between two dates, end exclusive-ish (i.e.
    Jan 2024 -> Mar 2024 = 2 months), floored at 0. Day-of-month is
    ignored, matching how `duration_months` appears to be computed in
    the source schema (a role starting and ending mid-month still
    counts whole months).
    """
    if end < start:
        return 0
    return (end.year - start.year) * 12 + (end.month - start.month)


def resolve_end_date(end_date: date | None, reference_date: date) -> date:
    """
    Resolve an open-ended (`end_date=None`, i.e. `is_current=True`)
    career_history entry to a concrete date for duration math, using
    the supplied reference date rather than `date.today()`.
    """
    return end_date if end_date is not None else reference_date


def duration_discrepancy_months(
    start_date: date,
    end_date: date | None,
    stated_duration_months: int,
    reference_date: date,
) -> int:
    """
    Absolute difference (in months) between the stated
    `duration_months` and the duration implied by the date range.
    Used by the Integrity Filter against
    `IntegrityThresholds.duration_tolerance_months`.
    """
    resolved_end = resolve_end_date(end_date, reference_date)
    computed = months_between(start_date, resolved_end)
    return abs(computed - stated_duration_months)
