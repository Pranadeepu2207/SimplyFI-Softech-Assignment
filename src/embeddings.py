"""Sentence Transformer embedding generation with L2 normalization."""

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingModel:
    """Wrapper around SentenceTransformer for document and query embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load the SentenceTransformer model, preferring local cache."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(
                    self.model_name, local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """Encode a list of document strings into normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 0), dtype="float32")
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized (1, dim) float32 array."""
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embedding, dtype="float32")
