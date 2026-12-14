# Context-Aware RAG Chatbot with Active Groq Fallbacks

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot powered by Groq with automatic model fallbacks, sliding-window conversation memory, and source citations.

## Features

- **Document Ingestion & Hybrid RAG** (`rag_engine.py`):
  - Upload `.pdf`, `.txt`, `.md`, `.csv`, `.json`, or `.docx` files.
  - Recursive boundary-aware chunking with configurable chunk size and overlap.
  - Hybrid BM25 + TF-IDF bigram retrieval with page/chunk citations and relevance scores.
- **Active Groq Model Fallbacks** (`llm_client.py`):
  - Automatically falls back across:
    1. `qwen/qwen3.8-27b`
    2. `allam-2-7b`
    3. `openai/gpt-oss-120b`
    4. `openai/gpt-oss-20b`
- **Sliding-Window Context Memory**:
  - Remembers the last `WINDOW_SIZE` turns cleanly without bloating history with duplicate document chunks.
- **Interactive Streamlit UI** (`app.py`):
  - Sidebar configuration for API key, document indexing, retrieval parameters, model priority, and session metrics.
  - Expandable source citations and fallback warnings on each assistant reply.

## Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set your Groq API key in a `.env` file (see `.env.example`) or enter it directly in the Streamlit sidebar:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Launch the app:

```powershell
streamlit run app.py
```
