"""
Embedding engine utilizing local sentence-transformers, batch processing, and caching.
Runs completely offline on CPU.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def compute_md5(text: str) -> str:
    """Compute the MD5 hash of a normalized string."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


class EmbeddingEngine:
    """
    Sentence embedding engine that runs completely offline.
    Uses local sentence-transformers, buffers/batches inferences, and caches results on disk.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.embedding_model_name
        self.cache_path = self.settings.cache_dir / "embeddings_cache.pkl"

        # Lazy load the model on first encode to keep startup fast/light
        self._model: SentenceTransformer | None = None
        self._cache: dict[str, list[float]] = {}
        self.load_cache()

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading local SentenceTransformer model: %s on CPU", self.model_name)
            # Explicitly force CPU usage to comply with constraints
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def load_cache(self) -> None:
        """Load the embedding cache from disk."""
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "rb") as f:
                    self._cache = pickle.load(f)
                logger.info("Loaded %d embeddings from cache at %s", len(self._cache), self.cache_path)
            except Exception as e:
                logger.error("Failed to load embedding cache from %s: %s. Starting fresh.", self.cache_path, e)
                self._cache = {}
        else:
            logger.info("No embedding cache found at %s. Starting fresh.", self.cache_path)
            self._cache = {}

    def save_cache(self) -> None:
        """Save the embedding cache to disk."""
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "wb") as f:
                pickle.dump(self._cache, f)
            logger.info("Saved %d embeddings to cache at %s", len(self._cache), self.cache_path)
        except Exception as e:
            logger.error("Failed to save embedding cache to %s: %s", self.cache_path, e)

    def get_embedding(self, text: str) -> list[float]:
        """Retrieve embedding for a single text, encoding it if not in cache."""
        cleaned_text = text.strip()
        text_hash = compute_md5(cleaned_text)

        if text_hash in self._cache:
            return self._cache[text_hash]

        embedding = self.model.encode(cleaned_text, show_progress_bar=False)
        embedding_list = embedding.tolist()
        self._cache[text_hash] = embedding_list
        return embedding_list

    def get_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Deduplicates, batch-embeds missing texts, updates cache, and returns embeddings
        for all input texts in their original order.
        """
        if not texts:
            return []

        cleaned_texts = [t.strip() for t in texts]
        hashes = [compute_md5(t) for t in cleaned_texts]

        # Identify missing texts that need encoding
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        seen_missing_hashes = set()

        for idx, text_hash in enumerate(hashes):
            if text_hash not in self._cache and text_hash not in seen_missing_hashes:
                missing_indices.append(idx)
                missing_texts.append(cleaned_texts[idx])
                seen_missing_hashes.add(text_hash)

        if missing_texts:
            logger.info("Embedding %d unseen unique texts in batches...", len(missing_texts))
            batch_size = self.settings.embedding_batch_size
            encoded_vectors = self.model.encode(
                missing_texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )

            for text, vector in zip(missing_texts, encoded_vectors):
                text_hash = compute_md5(text)
                self._cache[text_hash] = vector.tolist()

            self.save_cache()

        results = [self._cache[h] for h in hashes]
        return results

    @staticmethod
    def cosine_similarity(v1: list[float] | np.ndarray, v2: list[float] | np.ndarray) -> float:
        """Compute the cosine similarity between two vectors."""
        arr1 = np.asarray(v1, dtype=np.float32)
        arr2 = np.asarray(v2, dtype=np.float32)

        norm1 = np.linalg.norm(arr1)
        norm2 = np.linalg.norm(arr2)

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0

        return float(np.dot(arr1, arr2) / (norm1 * norm2))

    @staticmethod
    def cosine_similarity_batch(vector: list[float] | np.ndarray, matrix: list[list[float]] | np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between a single vector and a matrix of vectors (N, D).
        Returns a 1D NumPy array of length N.
        """
        vec = np.asarray(vector, dtype=np.float32)
        mat = np.asarray(matrix, dtype=np.float32)

        if mat.ndim == 1:
            mat = np.expand_dims(mat, axis=0)

        norm_vec = np.linalg.norm(vec)
        norm_mat = np.linalg.norm(mat, axis=1)

        if norm_vec == 0.0:
            return np.zeros(mat.shape[0], dtype=np.float32)

        norm_mat[norm_mat == 0.0] = 1.0
        dot_products = np.dot(mat, vec)
        similarities = dot_products / (norm_vec * norm_mat)
        return similarities
