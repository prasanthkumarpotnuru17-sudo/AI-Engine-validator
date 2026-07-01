"""
Unit tests for the EmbeddingEngine.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from app.embeddings.engine import EmbeddingEngine, compute_md5
from app.config.settings import Settings


def test_cosine_similarity() -> None:
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    v3 = [1.0, 1.0, 0.0]
    
    assert EmbeddingEngine.cosine_similarity(v1, v2) == 0.0
    assert EmbeddingEngine.cosine_similarity(v1, v1) == pytest.approx(1.0)
    assert EmbeddingEngine.cosine_similarity(v1, v3) == pytest.approx(0.70710678)


def test_cosine_similarity_batch() -> None:
    vector = [1.0, 0.0]
    matrix = [
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [0.0, 0.0],
    ]
    sims = EmbeddingEngine.cosine_similarity_batch(vector, matrix)
    assert len(sims) == 4
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(0.0)
    assert sims[2] == pytest.approx(0.70710678)
    assert sims[3] == 0.0


def test_cache_saving_loading_and_retrieval(tmp_path: Path) -> None:
    settings = Settings(
        cache_dir=tmp_path / "cache",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    engine = EmbeddingEngine(settings)
    
    dummy_text = "test query string"
    dummy_hash = compute_md5(dummy_text)
    dummy_vector = [0.1] * 384
    engine._cache[dummy_hash] = dummy_vector
    engine.save_cache()
    
    new_engine = EmbeddingEngine(settings)
    assert dummy_hash in new_engine._cache
    assert new_engine._cache[dummy_hash] == dummy_vector
    
    result_vector = new_engine.get_embedding(dummy_text)
    assert result_vector == dummy_vector
