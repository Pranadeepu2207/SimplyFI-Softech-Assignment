"""End-to-end RAG chatbot orchestrator."""

from pathlib import Path
from typing import Any
from src.data_loader import load_dataset
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.llm import FALLBACK_RESPONSE, GroqLLM
from src.preprocessing import clean_dataset, prepare_documents
from src.retriever import (
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    Retriever,
)
from src.vector_store import DEFAULT_INDEX_DIR, VectorStore


DEFAULT_DATASET_PATH = Path("data/college_faq.csv")


class RAGChatbot:
    """Coordinates dataset indexing, semantic retrieval, and grounded generation."""

    def __init__(
        self,
        dataset_path: str | Path = DEFAULT_DATASET_PATH,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        groq_model: str | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.index_dir = Path(index_dir)
        self.embedding_model = EmbeddingModel(model_name=embedding_model_name)
        self.vector_store = VectorStore(index_dir=self.index_dir)
        self.retriever = Retriever(
            embedding_model=self.embedding_model,
            vector_store=self.vector_store,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        self.llm = GroqLLM(model=groq_model)
        self._initialized = False

    def initialize(self, force_rebuild: bool = False) -> int:
        """Load persisted FAISS index or build it from the source dataset."""
        if not force_rebuild and self.vector_store.load():
            self._initialized = True
            return len(self.vector_store.metadata)

        raw_df = load_dataset(self.dataset_path)
        cleaned_df = clean_dataset(raw_df)
        documents = prepare_documents(
            cleaned_df, source_name=self.dataset_path.name
        )
        texts = [doc["text"] for doc in documents]
        embeddings = self.embedding_model.encode_documents(texts)

        self.vector_store.build(embeddings, documents)
        self.vector_store.save()
        self._initialized = True
        return len(documents)

    @property
    def record_count(self) -> int:
        """Return the number of indexed document chunks."""
        return len(self.vector_store.metadata)

    def ask(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Process a user question and return grounded answer with source citations."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return {
                "answer": "",
                "is_fallback": False,
                "sources": [],
                "error": "Please enter a valid question.",
            }

        try:
            if not self._initialized:
                self.initialize()

            retrieved = self.retriever.retrieve(
                cleaned_query,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )

            if not retrieved:
                return {
                    "answer": FALLBACK_RESPONSE,
                    "is_fallback": True,
                    "sources": [],
                    "error": None,
                }

            answer = self.llm.generate_answer(cleaned_query, retrieved)
            is_fallback = (
                answer.strip().strip('"').lower()
                == FALLBACK_RESPONSE.lower()
            )

            if is_fallback:
                return {
                    "answer": FALLBACK_RESPONSE,
                    "is_fallback": True,
                    "sources": [],
                    "error": None,
                }

            sources = [
                {
                    "record_id": item["record_id"],
                    "category": item["category"],
                    "score": round(float(item["score"]), 4),
                    "source": item["source"],
                    "question": item["question"],
                    "answer": item["answer"],
                }
                for item in retrieved
            ]

            return {
                "answer": answer,
                "is_fallback": False,
                "sources": sources,
                "error": None,
            }
        except Exception as exc:
            return {
                "answer": "",
                "is_fallback": False,
                "sources": [],
                "error": str(exc),
            }
