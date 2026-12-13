"""FAISS vector store management for document embeddings and metadata."""

import json
from pathlib import Path
from typing import Any
import faiss
import numpy as np


DEFAULT_INDEX_DIR = Path("data/faiss_index")


class VectorStore:
    """Manages a FAISS IndexFlatIP index and aligned JSON metadata."""

    def __init__(self, index_dir: str | Path = DEFAULT_INDEX_DIR) -> None:
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "index.faiss"
        self.metadata_path = self.index_dir / "metadata.json"
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: list[dict[str, Any]] = []

    def build(
        self, embeddings: np.ndarray, documents: list[dict[str, Any]]
    ) -> None:
        """Build the FAISS index from normalized embeddings and document metadata."""
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("Embeddings must be a non-empty 2D array.")
        if embeddings.shape[0] != len(documents):
            raise ValueError(
                "Number of embeddings must match number of document records."
            )

        dimension = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(np.asarray(embeddings, dtype="float32"))

        self.index = index
        self.metadata = documents

    def save(self) -> None:
        """Persist the FAISS index and metadata JSON to disk."""
        if self.index is None:
            raise RuntimeError("Cannot save an uninitialized vector store.")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    def load(self) -> bool:
        """Load persisted FAISS index and metadata if present on disk."""
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False

        self.index = faiss.read_index(str(self.index_path))
        with self.metadata_path.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        return True

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[dict[str, Any]]:
        """Search for top_k most similar documents and return metadata with scores."""
        if self.index is None or self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(
            np.asarray(query_embedding, dtype="float32"), k
        )

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)

        return results
