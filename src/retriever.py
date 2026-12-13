"""Semantic retrieval with top-k search and similarity threshold filtering."""

from typing import Any
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore


DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.40


class Retriever:
    """Retrieves relevant dataset records for a user query."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Embed the query, search FAISS, and filter weak matches by threshold."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        query_embedding = self.embedding_model.encode_query(cleaned_query)
        candidates = self.vector_store.search(query_embedding, top_k=k)

        filtered = [
            item for item in candidates if item["score"] >= threshold
        ]
        filtered.sort(key=lambda item: item["score"], reverse=True)
        return filtered
