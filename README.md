# College FAQ RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Sentence Transformers, FAISS, Groq API, and Streamlit. It answers user questions strictly from a supplied College FAQ dataset (`data/college_faq.csv`) and refuses to answer when the requested information is not present in the dataset.

## Features
- **Dataset Loading and Cleaning:** Reads CSV or JSON datasets using Pandas, removes duplicate records, and filters empty values.
- **Semantic Retrieval:** Converts FAQ records and user queries into normalized 384-dimensional embeddings (`all-MiniLM-L6-v2`) and searches a persisted FAISS `IndexFlatIP` vector store.
- **Two-Layer Hallucination Prevention:**
  1. Applies a cosine similarity threshold (`0.40`) before invoking the LLM so out-of-dataset questions are rejected early.
  2. Instructs the LLM to answer strictly using retrieved context and return `"I could not find this information in the provided dataset."` if the answer is unavailable.
- **Streamlit Chat Interface:** Provides session conversation history, loading indicators, error handling, a Clear Chat button, and collapsible retrieved source citations with similarity scores.

## Technology Stack
- **Language:** Python 3.10+
- **Data Processing:** Pandas
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Store:** FAISS (`faiss-cpu`)
- **LLM Provider:** Groq API (`openai/gpt-oss-20b`)
- **Frontend UI:** Streamlit
- **Configuration:** `python-dotenv`

## Project Structure
```text
rag-dataset-chatbot/
├── data/
│   ├── college_faq.csv     # Source College FAQ dataset
│   └── faiss_index/        # Auto-generated persisted FAISS index and metadata
├── src/
│   ├── data_loader.py      # CSV/JSON dataset loader and column validator
│   ├── preprocessing.py    # Cleaning, chunking, and metadata preparation
│   ├── embeddings.py       # Sentence Transformer embedding wrapper
│   ├── vector_store.py     # FAISS index build, save, load, and search
│   ├── retriever.py        # Top-k retrieval with similarity threshold filtering
│   ├── llm.py              # Groq API client with strict grounding prompt
│   └── chatbot.py          # End-to-end RAG orchestrator
├── app.py                  # Streamlit chat interface
├── screenshots/            # Application screenshots for submission
├── requirements.txt        # Pinned Python dependencies
├── .env.example            # Environment variable template
├── .gitignore
├── README.md
└── test_report.md          # Evaluation report with 10+ test cases
```

## Installation

1. **Clone the repository and navigate into the project folder:**
   ```bash
   cd "SimplyFI Softech"
   ```

2. **Create and activate a Python virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Environment Variable Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_actual_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```
   Never commit `.env` or expose API keys in source control.

## Running the Application

Start the Streamlit app:
```bash
streamlit run app.py
```

On the first run, the application will automatically load `data/college_faq.csv`, generate Sentence Transformer embeddings, and save the FAISS index to `data/faiss_index/`. Subsequent runs load the persisted index directly.

## Sample Questions and Expected Behavior

| Question Type | Sample Question | Expected Behavior |
| :--- | :--- | :--- |
| Factual | What courses are available? | Retrieves Course FAQ and lists B.Tech, MBA, and MCA programs. |
| Paraphrased | Which programs can students study? | Semantically matches Course FAQ and lists available programs. |
| Factual | What is the admission eligibility for Computer Science? | Retrieves Computer Science eligibility details (Class 12 PCM with 60% and entrance exam). |
| Out-of-Dataset | What is the weather today? | Returns `"I could not find this information in the provided dataset."` |
| Out-of-Dataset | What scholarships are available? | Returns `"I could not find this information in the provided dataset."` |

## Screenshots
- [01_home_page.png](screenshots/01_home_page.png) - Chatbot home page
- [02_factual_answer.png](screenshots/02_factual_answer.png) - Successfully answered factual question
- [03_retrieved_sources.png](screenshots/03_retrieved_sources.png) - Expanded retrieved source citations
- [04_paraphrased_question.png](screenshots/04_paraphrased_question.png) - Paraphrased question handling
- [05_fallback_response.png](screenshots/05_fallback_response.png) - Unsupported question fallback response
- [demo_recording.mp4](screenshots/demo_recording.mp4) - Full-feature walkthrough screen recording
