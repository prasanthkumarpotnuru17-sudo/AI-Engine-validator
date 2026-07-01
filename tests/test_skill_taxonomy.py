"""
Unit tests for the SkillTaxonomyEngine.
"""

from __future__ import annotations

from unittest.mock import MagicMock
import numpy as np
import pytest

from app.taxonomy.engine import SkillTaxonomyEngine
from app.models.candidate import SkillTier
from app.config.settings import Settings
from app.embeddings.engine import EmbeddingEngine


def test_alias_matching_and_normalization() -> None:
    mock_emb = MagicMock()
    mock_emb.get_embeddings_batch.return_value = [[0.1] * 384 for _ in range(9)]
    
    settings = Settings(taxonomy_fallback_confidence_threshold=0.5)
    engine = SkillTaxonomyEngine(mock_emb, settings)

    res1 = engine.normalize_and_classify("Python")
    assert res1.canonical_name == "python"
    assert res1.tier == SkillTier.TIER_C
    assert res1.confidence == 1.0

    res2 = engine.normalize_and_classify("Sentence Transformers")
    assert res2.canonical_name == "embeddings_retrieval"
    assert res2.tier == SkillTier.TIER_A
    assert res2.confidence == 1.0

    assert mock_emb.get_embedding.call_count == 0


def test_semantic_fallback_and_caching() -> None:
    mock_emb = MagicMock()
    
    canonical_vectors = []
    for i in range(9):
        vec = [0.0] * 384
        vec[i] = 1.0
        canonical_vectors.append(vec)
        
    mock_emb.get_embeddings_batch.return_value = canonical_vectors

    settings = Settings(taxonomy_fallback_confidence_threshold=0.45)
    engine = SkillTaxonomyEngine(mock_emb, settings)

    query_vector = [0.0] * 384
    query_vector[0] = 1.0  # matches embeddings_retrieval (index 0)
    mock_emb.get_embedding.return_value = query_vector

    mock_emb.cosine_similarity.side_effect = EmbeddingEngine.cosine_similarity

    res = engine.normalize_and_classify("some unseen neural search")
    assert res.canonical_name == "embeddings_retrieval"
    assert res.tier == SkillTier.TIER_A
    assert res.confidence == pytest.approx(1.0)

    res2 = engine.normalize_and_classify("some unseen neural search")
    assert res2.canonical_name == "embeddings_retrieval"
    assert mock_emb.get_embedding.call_count == 1  # cached lookup hit


def test_semantic_fallback_below_threshold() -> None:
    mock_emb = MagicMock()
    canonical_vectors = [[0.0] * 384 for _ in range(9)]
    canonical_vectors[0][0] = 1.0
    mock_emb.get_embeddings_batch.return_value = canonical_vectors

    settings = Settings(taxonomy_fallback_confidence_threshold=0.8)
    engine = SkillTaxonomyEngine(mock_emb, settings)

    # Vector that has a norm of 1.0 and a cosine similarity of 0.3 with index 0
    query_vector = [0.0] * 384
    query_vector[0] = 0.3
    query_vector[1] = 0.954  # sqrt(0.3^2 + 0.954^2) ≈ 1.0
    mock_emb.get_embedding.return_value = query_vector

    mock_emb.cosine_similarity.side_effect = EmbeddingEngine.cosine_similarity

    res = engine.normalize_and_classify("unrelated skill")
    assert res.canonical_name is None
    assert res.tier == SkillTier.TIER_E
    assert res.confidence == pytest.approx(0.3, abs=1e-3)
