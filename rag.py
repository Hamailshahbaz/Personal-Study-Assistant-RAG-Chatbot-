"""All the RAG logic: load PDF -> chunk -> store -> retrieve -> ask LLM."""
import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

load_dotenv()

# ---------- Settings ----------
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")  # the only LLM used
CHUNK_SIZES = [500, 1000]   # the two sizes we compare
TOP_K = 4                   # chunks sent to the LLM
PDF_DIR = "pdfs"
IDK = "I do not know."

SYSTEM_PROMPT = (
    "You are a study assistant. Answer the question using ONLY the context given. "
    "After each fact, cite the source like (file.pdf, p.3). "
    f"If the answer is not clearly in the context, reply exactly: {IDK} "
    "Never use outside knowledge."
)

_embedder = embedding_functions.DefaultEmbeddingFunction()  # small local model, free


# Load PDF and split into chunks
def load_chunks(path, chunk_size):
    name = Path(path).name
    overlap = chunk_size // 5
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        for n, start in enumerate(range(0, len(text), chunk_size - overlap)):
            piece = text[start:start + chunk_size]
            if len(piece) >= 30:
                chunks.append({"id": f"{name}-p{page_no}-c{n}", "text": piece,
                               "source": name, "page": page_no})
    return chunks


# Store in ChromaDB
def get_collection(chunk_size):
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_or_create_collection(
        name=f"study_{chunk_size}", embedding_function=_embedder,
        metadata={"hnsw:space": "cosine"})


def ingest_pdf(path, chunk_size):
    chunks = load_chunks(path, chunk_size)
    col = get_collection(chunk_size)
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i + 100]
        col.upsert(ids=[c["id"] for c in batch],
                   documents=[c["text"] for c in batch],
                   metadatas=[{"source": c["source"], "page": c["page"]} for c in batch])
    return len(chunks)


def count(chunk_size):
    return get_collection(chunk_size).count()


def clear(chunk_size):
    try:
        chromadb.PersistentClient(path="chroma_db").delete_collection(f"study_{chunk_size}")
    except Exception:
        pass


# Retrieve, ask the LLM, return answer + sources
def ask(question, chunk_size=1000):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    col = get_collection(chunk_size)
    if col.count() == 0:
        return {"answer": IDK, "sources": []}
    res = col.query(query_texts=[question], n_results=min(TOP_K, col.count()))
    docs, metas = res["documents"][0], res["metadatas"][0]

    context = "\n\n".join(f"[{m['source']}, p.{m['page']}]\n{d}" for d, m in zip(docs, metas))
    reply = Groq(api_key=key).chat.completions.create(
        model=LLM_MODEL, temperature=0, max_tokens=400,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    answer = reply.choices[0].message.content.strip()

    if answer.lower().startswith("i do not know"):
        return {"answer": IDK, "sources": []}
    sources = sorted({(m["source"], m["page"]) for m in metas})
    return {"answer": answer, "sources": [{"source": s, "page": p} for s, p in sources]}
