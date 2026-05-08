"""
RAG System Backend — Python Student Helper
FastAPI application exposing the RAG chain as a REST API.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

# ─── Config ───────────────────────────────────────────────────────────────────

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
INDEX_DIR = Path(__file__).parent.parent / "faiss_index"

SYSTEM_PROMPT = """
You are a helpful Python programming tutor for university students.
Use ONLY the context below to answer the question.
If the context does not contain enough information, say so honestly
and suggest what topic the student should look up.
Provide clear, beginner-friendly explanations with code examples where helpful.

Context:
{context}

Question: {question}

Answer:"""

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Python Student Helper — RAG API",
    description="Ask Python programming questions answered from a curated knowledge base.",
    version="1.0.0",
)


@app.get("/")
def root():
    return RedirectResponse(url="/docs")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global state ─────────────────────────────────────────────────────────────

vectorstore: Optional[FAISS] = None
sessions: dict[str, ConversationBufferWindowMemory] = {}


def get_or_build_vectorstore() -> FAISS:
    """Load FAISS index from disk, or build it from documents if missing."""
    global vectorstore
    if vectorstore is not None:
        return vectorstore

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if INDEX_DIR.exists():
        print("📂 Loading FAISS index from disk...")
        vectorstore = FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
    else:
        print("🔄 Building FAISS index from documents...")
        loader = DirectoryLoader(
            str(DATA_DIR),
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=100,
            separators=["\n=== ", "\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(str(INDEX_DIR))
        print(f"✅ Indexed {len(chunks)} chunks and saved.")

    return vectorstore


def get_chain(session_id: str) -> ConversationalRetrievalChain:
    """Return (or create) a conversational chain for the given session."""
    if session_id not in sessions:
        sessions[session_id] = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=5,
        )

    vs = get_or_build_vectorstore()
    retriever = vs.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10},
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, max_tokens=1024)

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=sessions[session_id],
        verbose=False,
    )


# ─── Request / Response Models ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[str]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    active_sessions: int


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    """Pre-load the vector store so the first request isn't slow."""
    try:
        get_or_build_vectorstore()
    except Exception as e:
        print(f"⚠️  Could not pre-load index on startup: {e}")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    return HealthResponse(
        status="ok",
        index_loaded=vectorstore is not None,
        active_sessions=len(sessions),
    )


@app.post("/ask", response_model=QueryResponse, tags=["RAG"])
def ask_question(body: QueryRequest):
    """
    Ask a Python programming question.
    The system retrieves relevant context from the knowledge base
    and returns a grounded answer.
    """
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        chain = get_chain(body.session_id)
        result = chain.invoke({"question": body.question})

        # Collect unique source file names
        sources = []
        seen = set()
        for doc in result.get("source_documents", []):
            src = doc.metadata.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                sources.append(Path(src).name)

        return QueryResponse(
            answer=result["answer"],
            session_id=body.session_id,
            sources=sources,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}", tags=["Session"])
def clear_session(session_id: str):
    """Clear the conversation memory for a session."""
    if session_id in sessions:
        del sessions[session_id]
        return {"message": f"Session '{session_id}' cleared."}
    return {"message": f"Session '{session_id}' not found."}


@app.get("/sessions", tags=["Session"])
def list_sessions():
    """List all active session IDs."""
    return {"sessions": list(sessions.keys()), "count": len(sessions)}


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
