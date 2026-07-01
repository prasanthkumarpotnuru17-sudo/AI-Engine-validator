"""
Heading classification rules for the Requirement Extractor.

Kept as data, separate from extraction logic, so a future JD revision
that renames a section ("Things you absolutely need" -> "Must-haves")
is a one-line config change here, not a code change in
`requirement_extractor.py` — this is the Open/Closed piece of the
design: extraction behavior is closed for modification, open for
extension via this table.

Matching is substring-based against normalized (lowercased,
whitespace-collapsed) heading text, so minor punctuation or wording
drift between JD revisions doesn't silently break classification the
way an exact-match dict would.
"""

from __future__ import annotations

# category -> heading substrings that map to it. Order doesn't matter;
# a heading matches the first category whose any substring is found.
HEADING_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "required_skills": (
        "things you absolutely need",
        "must have",
        "required skills",
    ),
    "preferred_skills": (
        "won't reject you for",
        "wont reject you for",
        "nice to have",
        "preferred skills",
    ),
    "negative_signals": (
        "explicitly do not want",
        "explicitly do NOT want".lower(),
        "we do not want",
    ),
    "experience_band": (
        "what we mean by",
    ),
    "behavioral": (
        "vibe check",
        "culture",
    ),
    "geographic": (
        "location, comp",
        "location comp",
        "on location",
    ),
    "ideal_profile": (
        "read between the lines",
        "ideal candidate",
    ),
}


def classify_heading(normalized_heading: str) -> str | None:
    """
    Return the category a normalized heading belongs to, or `None` if
    it doesn't match any known category (e.g. "Let's be honest about
    this role" — scene-setting prose with no structured requirements
    to extract, which is expected and fine).
    """
    for category, keywords in HEADING_CATEGORY_KEYWORDS.items():
        if any(keyword in normalized_heading for keyword in keywords):
            return category
    return None
