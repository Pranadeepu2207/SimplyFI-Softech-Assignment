"""Dataset cleaning and document preparation for RAG indexing."""

from typing import Any
import pandas as pd


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, normalize whitespace, and remove duplicate records."""
    cleaned = df.copy()

    if "question" in cleaned.columns and "answer" in cleaned.columns:
        for col in ("question", "answer"):
            cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()

        cleaned = cleaned[
            (cleaned["question"] != "") & (cleaned["answer"] != "")
        ].copy()

        if "category" in cleaned.columns:
            cleaned["category"] = (
                cleaned["category"].fillna("General").astype(str).str.strip()
            )
            cleaned.loc[cleaned["category"] == "", "category"] = "General"
        else:
            cleaned["category"] = "General"

        cleaned["_norm_q"] = cleaned["question"].str.lower()
        cleaned = cleaned.drop_duplicates(subset=["_norm_q", "answer"]).drop(
            columns=["_norm_q"]
        )
    else:
        for col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("").astype(str).str.strip()
        non_id_cols = [c for c in cleaned.columns if c != "id"]
        if not non_id_cols:
            raise ValueError("Dataset must contain at least one content column.")
        has_content = cleaned[non_id_cols].apply(
            lambda row: any(val != "" for val in row), axis=1
        )
        cleaned = cleaned[has_content].copy()
        cleaned = cleaned.drop_duplicates(subset=non_id_cols)

    cleaned = cleaned.reset_index(drop=True)

    if "id" not in cleaned.columns:
        cleaned["id"] = cleaned.index + 1
    else:
        cleaned["id"] = pd.to_numeric(cleaned["id"], errors="coerce")
        missing_ids = cleaned["id"].isna()
        if missing_ids.any():
            cleaned.loc[missing_ids, "id"] = cleaned.index[missing_ids] + 1
        cleaned["id"] = cleaned["id"].astype(int)

    return cleaned


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Split long text into overlapping word-boundary chunks; keep short text intact."""
    if len(text) <= max_chars:
        return [text]

    words = text.split()
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current_words else 0)
        if current_len + added_len > max_chars and current_words:
            chunk = " ".join(current_words)
            chunks.append(chunk)
            overlap_words: list[str] = []
            overlap_len = 0
            for prev_word in reversed(current_words):
                next_len = len(prev_word) + (1 if overlap_words else 0)
                if overlap_len + next_len > overlap:
                    break
                overlap_words.insert(0, prev_word)
                overlap_len += next_len
            current_words = overlap_words
            current_len = overlap_len

        current_words.append(word)
        current_len += len(word) + (1 if len(current_words) > 1 else 0)

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def prepare_documents(
    df: pd.DataFrame,
    source_name: str = "college_faq.csv",
    max_chars: int = 800,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """Convert cleaned DataFrame rows into searchable document chunks with metadata."""
    documents: list[dict[str, Any]] = []
    chunk_id = 0
    is_qa_schema = "question" in df.columns and "answer" in df.columns

    for _, row in df.iterrows():
        record_id = int(row["id"])
        if is_qa_schema:
            category = str(row["category"])
            question = str(row["question"])
            answer = str(row["answer"])
            combined_text = f"Question: {question} Answer: {answer}"
        else:
            category = str(row["category"]) if "category" in df.columns else "General"
            parts = [
                f"{col}: {row[col]}"
                for col in df.columns
                if col != "id" and str(row[col]).strip() != ""
            ]
            combined_text = " | ".join(parts)
            question = combined_text
            answer = combined_text

        for text_chunk in chunk_text(combined_text, max_chars=max_chars, overlap=overlap):
            documents.append(
                {
                    "chunk_id": chunk_id,
                    "record_id": record_id,
                    "category": category,
                    "question": question,
                    "answer": answer,
                    "text": text_chunk,
                    "source": f"{source_name}#row-{record_id}",
                }
            )
            chunk_id += 1

    return documents
