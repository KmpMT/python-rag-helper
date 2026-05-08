# 🐍 Python Student Helper — RAG System

A **Retrieval-Augmented Generation (RAG)** chatbot that answers Python programming questions using a curated knowledge base. Built with LangChain, OpenAI, and FAISS.

---

## Architecture

```
User Query
    │
    ▼
OpenAI text-embedding-3-small   ← embed the query
    │
    ▼
FAISS vector store              ← retrieve top-4 relevant chunks (MMR)
    │
    ▼
gpt-4o-mini + context prompt    ← generate grounded answer
    │
    ▼
Answer + source attribution
```

---

## Project Structure

```
rag-lab/
├── 104-rag-systems.ipynb    ← main notebook (explore & experiment)
├── requirements.txt
├── .env.example             ← copy to .env and add your keys
│
├── data/                    ← knowledge base documents
│   ├── python_basics.txt
│   ├── python_advanced.txt
│   └── python_errors_debug.txt
│
├── faiss_index/             ← generated on first run (auto-created)
│
├── backend/
│   └── main.py              ← FastAPI REST API
│
└── frontend/
    └── index.html           ← single-file chat UI
```

---

## Quick Start

### 1. Clone & set up environment

```bash
git clone https://github.com/YOUR_USERNAME/python-rag-helper.git
cd python-rag-helper

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | https://platform.openai.com/settings/organization/api-keys |
| `LANGCHAIN_API_KEY` | https://smith.langchain.com/ (free) |

### 3a. Run the Jupyter notebook (exploration)

```bash
jupyter notebook 104-rag-systems.ipynb
```

The notebook walks through:
- Loading and inspecting documents
- Three chunking strategies (fixed-size, recursive, token-aware)
- Building the FAISS vector store
- A basic RAG chain
- A conversational chain with memory
- Side-by-side chunking comparison

### 3b. Run the backend API

```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open http://localhost:8000/docs for the interactive API docs (Swagger UI).

### 3c. Open the frontend

Just open `frontend/index.html` in your browser. No build step needed.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check API status & index state |
| `POST` | `/ask` | Ask a Python question |
| `DELETE` | `/session/{id}` | Clear conversation memory |
| `GET` | `/sessions` | List active sessions |

**POST /ask — example request:**

```json
{
  "question": "What is a list comprehension?",
  "session_id": "student-1"
}
```

**Response:**

```json
{
  "answer": "A list comprehension is a concise way to create lists...",
  "session_id": "student-1",
  "sources": ["python_basics.txt"]
}
```

---

## Chunking Strategies Compared

| Strategy | Chunk size | Overlap | Notes |
|---|---|---|---|
| Fixed-size | 500 chars | 50 | Simple, ignores structure |
| **Recursive** ✅ | 600 chars | 100 | Respects paragraphs & sections |
| Token-aware | 150 tokens | 20 | Precise for LLM context windows |

Recursive chunking is used in production as it preserves semantic boundaries (e.g. `=== SECTION ===` headers).

---

## Extending the Knowledge Base

Add any `.txt` file to the `data/` directory, then delete `faiss_index/` and restart the backend (it will rebuild the index automatically).

```bash
rm -rf faiss_index/
uvicorn backend.main:app --reload
```

---

## Tech Stack

| Component | Library / Service |
|---|---|
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | FAISS (local) |
| RAG framework | LangChain |
| Observability | LangSmith |
| Backend | FastAPI + Uvicorn |
| Frontend | Vanilla HTML/CSS/JS |
