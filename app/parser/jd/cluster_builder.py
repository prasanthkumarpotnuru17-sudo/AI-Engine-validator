"""
Requirement Cluster Builder: turns extracted requirements into
`RequirementCluster` objects ready for Phase 5 to embed.

Single responsibility: produce good `(cluster_id, description_text)`
pairs. Does not touch embeddings, does not know anything about the
Embedding Engine beyond the fact that `description_text` is what will
eventually get embedded — see `RequirementCluster.embedding` staying
`None` here, populated later.

Three tiers of cluster, all traced to a specific JD section:
  - "required"      <- "Things you absolutely need"
  - "preferred"      <- "Things we'd like you to have but won't reject you for"
  - "ideal_profile"  <- "How to read between the lines" (excluding the
                         numeric experience-ratio sentence, which is
                         handled separately as structured data, not
                         semantic text)

`ideal_profile` clusters are an intentional addition beyond the
literal skills lists: the JD's strongest fit signals ("shipped an
end-to-end ranking/search/recsys system to real users," "defends
retrieval/eval/LLM-integration opinions with reference to systems
built") live in that section's prose, not in the skills inventory.
Career Evidence Score (Phase 7) needs these as match targets to
capture what the design phase called "hidden signals."
"""

from __future__ import annotations

import re
from typing import Protocol

from app.config.logging_config import get_logger
from app.parser.jd.models import RawRequirements, RequirementCluster, RequirementItem

logger = get_logger(__name__)

_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, max_len: int = 40) -> str:
    slug = _SLUG_NON_ALNUM_RE.sub("_", text.lower()).strip("_")
    return slug[:max_len].rstrip("_") or "item"


class ClusterBuilderProtocol(Protocol):
    def build(self, raw: RawRequirements) -> list[RequirementCluster]: ...


class RequirementClusterBuilder:
    """Builds the final `RequirementCluster` list from extracted requirements."""

    def build(self, raw: RawRequirements) -> list[RequirementCluster]:
        clusters: list[RequirementCluster] = []
        seen_ids: set[str] = set()

        clusters.extend(self._build_tier(raw.required_skills, tier="required", seen_ids=seen_ids))
        clusters.extend(self._build_tier(raw.preferred_skills, tier="preferred", seen_ids=seen_ids))
        clusters.extend(
            self._build_tier(raw.ideal_profile_statements, tier="ideal_profile", seen_ids=seen_ids)
        )

        logger.info(
            "Built %d requirement clusters (required=%d, preferred=%d, ideal_profile=%d)",
            len(clusters),
            len(raw.required_skills),
            len(raw.preferred_skills),
            len(raw.ideal_profile_statements),
        )
        return clusters

    def _build_tier(
        self, items: list[RequirementItem], *, tier: str, seen_ids: set[str]
    ) -> list[RequirementCluster]:
        clusters: list[RequirementCluster] = []
        for item in items:
            cluster_id = self._unique_id(tier, item.name, seen_ids)
            clusters.append(
                RequirementCluster(
                    cluster_id=cluster_id,
                    name=item.name,
                    tier=tier,
                    description_text=item.text,
                    source_section=item.source_section,
                    embedding=None,
                )
            )
        return clusters

    @staticmethod
    def _unique_id(tier: str, name: str, seen_ids: set[str]) -> str:
        base = f"{tier}__{_slugify(name)}"
        candidate = base
        suffix = 2
        while candidate in seen_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        seen_ids.add(candidate)
        return candidate
