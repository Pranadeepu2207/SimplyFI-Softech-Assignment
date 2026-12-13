"""Streamlit interface for the College FAQ RAG Chatbot."""

import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from src.chatbot import RAGChatbot
from src.llm import FALLBACK_RESPONSE
from src.retriever import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K


load_dotenv()

DEFAULT_DATASET = Path("data/college_faq.csv")
DEFAULT_INDEX = Path("data/faiss_index")

st.set_page_config(
    page_title="College FAQ RAG Chatbot",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    :root {
        --bg-primary: #F7F6F2;
        --surface-elevated: #FFFFFF;
        --border-default: #C7C3B8;
        --border-focus: #588157;
        --text-primary: #344E41;
        --text-secondary: #3A5A40;
        --text-muted: #588157;
        --accent-primary: #3A5A40;
        --accent-hover: #344E41;
    }

    .stApp {
        background-color: var(--bg-primary);
        color: var(--text-primary);
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .header-box {
        background-color: var(--surface-elevated);
        border: 1px solid var(--border-default);
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }

    .header-title-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 4px;
    }

    .header-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.3;
    }

    .header-subtitle {
        font-size: 0.9375rem;
        color: var(--text-secondary);
        margin: 0;
    }

    .source-card {
        background-color: var(--surface-elevated);
        border: 1px solid var(--border-default);
        border-left: 3px solid var(--accent-primary);
        border-radius: 6px;
        padding: 10px 12px;
        margin-bottom: 8px;
    }

    .source-meta {
        font-family: "JetBrains Mono", "Fira Code", Consolas, monospace;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-muted);
        margin-bottom: 4px;
    }

    .source-text {
        font-size: 0.875rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    .stButton > button,
    .stButton > button * {
        background-color: var(--accent-primary);
        color: #FFFFFF !important;
        border: 1px solid var(--accent-primary);
        border-radius: 6px;
        font-size: 0.8125rem;
        font-weight: 500;
        padding: 0.35rem 0.75rem;
        white-space: nowrap;
    }

    .stButton > button:hover {
        background-color: var(--accent-hover);
        border-color: var(--accent-hover);
        color: #FFFFFF !important;
    }

    div[data-testid="stChatInput"] {
        border-radius: 6px;
        border: 1px solid var(--border-default);
        background-color: var(--surface-elevated);
    }

    div[data-testid="stChatInput"]:focus-within {
        border-color: var(--border-focus);
    }

    div[data-testid^="stChatMessageAvatar"] {
        display: none !important;
    }

    div[data-testid="stChatMessage"] {
        background-color: var(--surface-elevated);
        border: 1px solid var(--border-default);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }

    .msg-role-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-muted);
        margin-bottom: 4px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model and vector index...")
def get_chatbot() -> RAGChatbot:
    """Initialize and cache the RAGChatbot instance across reruns."""
    bot = RAGChatbot(
        dataset_path=DEFAULT_DATASET,
        index_dir=DEFAULT_INDEX,
        top_k=DEFAULT_TOP_K,
        similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
    )
    bot.initialize()
    return bot


def render_sources(sources: list[dict]) -> None:
    """Render retrieved dataset records inside a collapsible expander."""
    if not sources:
        return
    with st.expander(f"Retrieved Sources ({len(sources)})", expanded=False):
        for src in sources:
            score_str = f"{src['score']:.2f}"
            if src["question"] == src["answer"]:
                body_html = f"<strong>Record:</strong> {src['answer']}"
            else:
                body_html = (
                    f"<strong>Question:</strong> {src['question']}<br/>"
                    f"<strong>Answer:</strong> {src['answer']}"
                )
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        Record #{src['record_id']} | Category: {src['category']} | Similarity: {score_str}
                    </div>
                    <div class="source-text">
                        {body_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    """Render the Streamlit RAG chatbot application."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    try:
        chatbot = get_chatbot()
        init_error = None
    except Exception as exc:
        chatbot = None
        init_error = str(exc)

    api_key_configured = bool(os.getenv("GROQ_API_KEY", "").strip())

    st.markdown(
        """
        <div class="header-box">
            <h1 class="header-title">College FAQ RAG Chatbot</h1>
            <p class="header-subtitle">
                Ask questions about the College FAQ dataset. Responses are generated strictly from the retrieved dataset records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_key_configured:
        st.warning(
            "GROQ_API_KEY is not set. Add it to your .env file before asking questions."
        )

    if init_error:
        st.error(f"Initialization failed: {init_error}")
        return

    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            role_label = "You" if message["role"] == "user" else "Assistant"
            with st.chat_message(message["role"]):
                st.markdown(
                    f'<div class="msg-role-label">{role_label}</div>',
                    unsafe_allow_html=True,
                )
                st.write(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    render_sources(message["sources"])

    input_col, clear_col = st.columns([6, 1], vertical_alignment="center")
    with input_col:
        user_query = st.chat_input("Ask a question about the dataset...")
    with clear_col:
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(
                    '<div class="msg-role-label">You</div>',
                    unsafe_allow_html=True,
                )
                st.write(user_query)

            with st.chat_message("assistant"):
                st.markdown(
                    '<div class="msg-role-label">Assistant</div>',
                    unsafe_allow_html=True,
                )
                with st.spinner("Searching dataset and generating answer..."):
                    result = chatbot.ask(user_query)

                if result["error"]:
                    st.error(result["error"])
                else:
                    answer = result["answer"] or FALLBACK_RESPONSE
                    st.write(answer)
                    if result["sources"]:
                        render_sources(result["sources"])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "is_fallback": result["is_fallback"],
                            "sources": result["sources"],
                        }
                    )


if __name__ == "__main__":
    main()
