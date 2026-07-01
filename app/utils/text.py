"""
Text normalization utilities.

Shared by the Skill Taxonomy Engine (Phase 4) for alias lookups and by
the Integrity Filter / Production Experience detection (Phases 6-7)
for keyword and phrase matching over free-text fields like
`career_history[].description`.

Kept deliberately small and dependency-free (no NLP library) — this is
cheap, deterministic string normalization, not semantic processing.
Semantic work belongs to the Embedding Engine (Phase 5).
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def normalize(text: str) -> str:
    """
    Lowercase, strip accents/diacritics, collapse whitespace.

    Used as the canonical normalization for alias-table lookups so
    that "Weights & Biases", "weights and biases", and "  Weights  &
    Biases  " all normalize toward comparable forms before the alias
    table (which itself further strips punctuation via
    `normalize_for_matching`) is consulted.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.strip().lower()
    text = _WHITESPACE_RE.sub(" ", text)
    return text


def normalize_for_matching(text: str) -> str:
    """
    Aggressive normalization for exact alias-table matching: strips
    all punctuation, not just whitespace. "W&B" and "W and B" won't
    coincide under this alone, which is precisely why the alias table
    (Phase 4) enumerates known variants explicitly rather than relying
    on normalization to paper over them — normalization handles
    incidental formatting differences, not genuine synonym mapping.
    """
    text = normalize(text)
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def contains_any(text: str, phrases: tuple[str, ...] | list[str]) -> bool:
    """
    Case/format-insensitive substring check: does `text` contain any of
    `phrases`. Both sides are normalized identically before comparison
    so callers never need to pre-normalize their phrase lists.
    """
    normalized_text = normalize(text)
    return any(normalize(phrase) in normalized_text for phrase in phrases)
