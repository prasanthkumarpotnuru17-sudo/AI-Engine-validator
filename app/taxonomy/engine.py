"""
Skill Taxonomy Engine for normalizing candidate skills and classifying them into Tiers A-E.
Combines exact alias dictionary matching with semantic embedding fallback.
"""

from __future__ import annotations

import logging
from app.config.settings import Settings, get_settings
from app.embeddings.engine import EmbeddingEngine
from app.models.candidate import Candidate, NormalizedSkill, SkillTier
from app.utils.text import normalize_for_matching

logger = logging.getLogger(__name__)

# Canonical skills and their matching Tier A-D mapping.
CANONICAL_SKILLS: dict[str, SkillTier] = {
    "embeddings_retrieval": SkillTier.TIER_A,
    "vector_hybrid_search": SkillTier.TIER_A,
    "ranking_evaluation": SkillTier.TIER_A,
    
    "llm_fine_tuning": SkillTier.TIER_B,
    "learning_to_rank": SkillTier.TIER_B,
    
    "python": SkillTier.TIER_C,
    "distributed_systems": SkillTier.TIER_C,
    "open_source": SkillTier.TIER_C,
    
    "hr_tech_marketplace": SkillTier.TIER_D,
}

# Descriptions of canonical skills used for high-fidelity semantic embedding fallback.
CANONICAL_SKILL_DESCRIPTIONS: dict[str, str] = {
    "embeddings_retrieval": "embeddings-based retrieval systems sentence-transformers dense retrieval neural search",
    "vector_hybrid_search": "vector databases or hybrid search infrastructure pinecone weaviate qdrant milvus faiss opensearch elasticsearch",
    "ranking_evaluation": "evaluation frameworks for ranking systems ndcg mrr map offline evaluation online a/b testing",
    "llm_fine_tuning": "LLM fine-tuning lora qlora peft parameter-efficient fine-tuning",
    "learning_to_rank": "learning-to-rank models ltr xgboost neural ranker learning to rank",
    "python": "Python programming language python3 code quality",
    "distributed_systems": "distributed systems large-scale inference optimization cuda model speedup distributed inference",
    "open_source": "open-source contributions oss github pull requests",
    "hr_tech_marketplace": "HR-tech recruiting tech marketplace products talent intelligence acquisition applicant tracking system",
}

# The alias dictionary. Keys are pre-normalized using normalize_for_matching().
ALIAS_DICTIONARY: dict[str, str] = {
    # embeddings_retrieval
    "embeddings based retrieval systems": "embeddings_retrieval",
    "sentence transformers": "embeddings_retrieval",
    "openai embeddings": "embeddings_retrieval",
    "bge": "embeddings_retrieval",
    "e5": "embeddings_retrieval",
    "dense retrieval": "embeddings_retrieval",
    "embeddings retrieval": "embeddings_retrieval",
    "dense embeddings": "embeddings_retrieval",
    "rag": "embeddings_retrieval",
    "retrieval augmented generation": "embeddings_retrieval",

    # vector_hybrid_search
    "vector databases": "vector_hybrid_search",
    "hybrid search infrastructure": "vector_hybrid_search",
    "pinecone": "vector_hybrid_search",
    "weaviate": "vector_hybrid_search",
    "qdrant": "vector_hybrid_search",
    "milvus": "vector_hybrid_search",
    "opensearch": "vector_hybrid_search",
    "elasticsearch": "vector_hybrid_search",
    "faiss": "vector_hybrid_search",
    "vector database": "vector_hybrid_search",
    "hybrid search": "vector_hybrid_search",
    "vector search": "vector_hybrid_search",
    "vector db": "vector_hybrid_search",
    "chromadb": "vector_hybrid_search",

    # ranking_evaluation
    "evaluation frameworks for ranking systems": "ranking_evaluation",
    "ndcg": "ranking_evaluation",
    "mrr": "ranking_evaluation",
    "map": "ranking_evaluation",
    "offline evaluation": "ranking_evaluation",
    "offline benchmarks": "ranking_evaluation",
    "online a b testing": "ranking_evaluation",
    "a b testing": "ranking_evaluation",
    "ranking evaluation": "ranking_evaluation",
    "search evaluation": "ranking_evaluation",
    "eval frameworks": "ranking_evaluation",

    # llm_fine_tuning
    "llm fine tuning": "llm_fine_tuning",
    "lora": "llm_fine_tuning",
    "qlora": "llm_fine_tuning",
    "peft": "llm_fine_tuning",
    "parameter efficient fine tuning": "llm_fine_tuning",
    "fine tuning llms": "llm_fine_tuning",

    # learning_to_rank
    "learning to rank": "learning_to_rank",
    "ltr": "learning_to_rank",
    "xgboost ranker": "learning_to_rank",
    "neural ranker": "learning_to_rank",
    "xgboost": "learning_to_rank",
    "lightgbm": "learning_to_rank",
    "re ranking": "learning_to_rank",

    # python
    "python": "python",
    "py": "python",
    "python programming": "python",
    "python3": "python",

    # distributed_systems
    "distributed systems": "distributed_systems",
    "large scale inference optimization": "distributed_systems",
    "inference optimization": "distributed_systems",
    "cuda optimization": "distributed_systems",
    "model optimization": "distributed_systems",
    "distributed inference": "distributed_systems",
    "tensorrt": "distributed_systems",
    "onnx": "distributed_systems",

    # open_source
    "open source contributions": "open_source",
    "open source": "open_source",
    "oss": "open_source",
    "github contributions": "open_source",

    # hr_tech_marketplace
    "hr tech": "hr_tech_marketplace",
    "recruiting tech": "hr_tech_marketplace",
    "marketplace products": "hr_tech_marketplace",
    "talent intelligence": "hr_tech_marketplace",
    "talent acquisition": "hr_tech_marketplace",
    "applicant tracking system": "hr_tech_marketplace",
    "ats": "hr_tech_marketplace",
}


class SkillTaxonomyEngine:
    """
    Skill Taxonomy Engine for normalizing candidate skills and categorizing them into Tiers A-E.
    Utilizes direct alias lookups and a local embedding fallback for unknown skills.
    Uses memory caching to optimize lookup performance.
    """

    def __init__(self, embedding_engine: EmbeddingEngine, settings: Settings | None = None) -> None:
        self.embedding_engine = embedding_engine
        self.settings = settings or get_settings()
        self.threshold = self.settings.taxonomy_fallback_confidence_threshold

        # In-memory lookup cache to prevent redundant semantic computations
        self._lookup_cache: dict[str, NormalizedSkill] = {}

        # Precompute canonical skill embeddings on startup
        logger.info("Precomputing taxonomy canonical skill embeddings...")
        canonical_texts = [CANONICAL_SKILL_DESCRIPTIONS[k] for k in CANONICAL_SKILLS]
        vectors = self.embedding_engine.get_embeddings_batch(canonical_texts)
        self._canonical_embeddings = dict(zip(CANONICAL_SKILLS.keys(), vectors))

    def normalize_and_classify(self, skill_name: str) -> NormalizedSkill:
        """
        Normalize a skill string, match it to the taxonomy alias dictionary or
        fall back to semantic similarity using embeddings, and assign a Tier (A-E).
        """
        if not skill_name or not skill_name.strip():
            return NormalizedSkill(
                original_name=skill_name or "",
                normalized_name="",
                tier=SkillTier.TIER_E,
                confidence=0.0
            )

        norm_name = normalize_for_matching(skill_name)
        if not norm_name:
            return NormalizedSkill(
                original_name=skill_name,
                normalized_name="",
                tier=SkillTier.TIER_E,
                confidence=0.0
            )

        # Check lookup cache
        if norm_name in self._lookup_cache:
            cached = self._lookup_cache[norm_name]
            return NormalizedSkill(
                original_name=skill_name,
                normalized_name=cached.normalized_name,
                canonical_name=cached.canonical_name,
                tier=cached.tier,
                confidence=cached.confidence
            )

        # 1. Alias Dictionary check
        canonical_key = ALIAS_DICTIONARY.get(norm_name)
        if canonical_key:
            tier = CANONICAL_SKILLS[canonical_key]
            result = NormalizedSkill(
                original_name=skill_name,
                normalized_name=norm_name,
                canonical_name=canonical_key,
                tier=tier,
                confidence=1.0
            )
            self._lookup_cache[norm_name] = result
            return result

        # 2. Semantic Fallback check
        try:
            skill_vector = self.embedding_engine.get_embedding(norm_name)
            
            best_canonical: str | None = None
            best_sim = -1.0

            for canonical_key, canonical_vector in self._canonical_embeddings.items():
                sim = self.embedding_engine.cosine_similarity(skill_vector, canonical_vector)
                if sim > best_sim:
                    best_sim = sim
                    best_canonical = canonical_key

            if best_canonical and best_sim >= self.threshold:
                tier = CANONICAL_SKILLS[best_canonical]
                result = NormalizedSkill(
                    original_name=skill_name,
                    normalized_name=norm_name,
                    canonical_name=best_canonical,
                    tier=tier,
                    confidence=best_sim
                )
            else:
                result = NormalizedSkill(
                    original_name=skill_name,
                    normalized_name=norm_name,
                    canonical_name=None,
                    tier=SkillTier.TIER_E,
                    confidence=max(0.0, best_sim)
                )
        except Exception as e:
            logger.error("Error during semantic fallback matching for skill '%s': %s", skill_name, e)
            result = NormalizedSkill(
                original_name=skill_name,
                normalized_name=norm_name,
                canonical_name=None,
                tier=SkillTier.TIER_E,
                confidence=0.0
            )

        self._lookup_cache[norm_name] = result
        return result

    def process_candidate_skills(self, candidate: Candidate) -> list[NormalizedSkill]:
        """Normalize and classify all skills listed on a candidate profile."""
        normalized_list: list[NormalizedSkill] = []
        for s in candidate.skills:
            normalized_list.append(self.normalize_and_classify(s.name))
        return normalized_list
