"""Groq LLM integration with strict dataset grounding instructions."""

import os
from typing import Any
from dotenv import load_dotenv
from groq import Groq


load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
FALLBACK_RESPONSE = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = (
    "You are a strict dataset question-answering assistant.\n"
    "Answer the user's question using ONLY the retrieved context provided below.\n"
    "Do not use any general knowledge, external facts, or assumptions.\n"
    "Do not invent or extrapolate missing details.\n"
    "If the retrieved context does not contain the answer to the question, "
    "respond with exact text:\n"
    f'"{FALLBACK_RESPONSE}"'
)


def format_context(records: list[dict[str, Any]]) -> str:
    """Format retrieved dataset records into a structured context block."""
    sections: list[str] = []
    for record in records:
        record_id = record.get("record_id", "?")
        category = record.get("category", "General")
        text = record.get("text", "")
        sections.append(f"[Record #{record_id} | Category: {category}]\n{text}")
    return "\n\n".join(sections)


class GroqLLM:
    """Client wrapper for generating grounded answers via the Groq API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "").strip()
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
        self._client: Groq | None = None

    @property
    def client(self) -> Groq:
        """Lazily initialize the Groq client after validating the API key."""
        if not self.api_key:
            raise RuntimeError(
                "Missing GROQ_API_KEY. Set GROQ_API_KEY in your .env file or environment."
            )
        if self._client is None:
            self._client = Groq(api_key=self.api_key)
        return self._client

    def generate_answer(
        self, query: str, records: list[dict[str, Any]]
    ) -> str:
        """Generate a grounded answer strictly from retrieved dataset records."""
        if not records:
            return FALLBACK_RESPONSE

        formatted_context = format_context(records)
        user_prompt = (
            f"Retrieved Context:\n{formatted_context}\n\n"
            f"User Question:\n{query.strip()}\n\n"
            "Answer:"
        )

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=512,
            )
        except Exception as exc:
            raise RuntimeError(f"Groq API error: {exc}") from exc

        content = completion.choices[0].message.content or ""
        cleaned = content.strip()
        return cleaned if cleaned else FALLBACK_RESPONSE
