import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag.retriever import Retriever

load_dotenv()

app = FastAPI(title="Traffic Watch RAG API", version="1.0.0")

_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever(
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            top_k=5,
        )
    return _retriever


SYSTEM_PROMPT = (
    "You are a traffic analyst assistant. "
    "Answer questions based ONLY on the provided detection log excerpts. "
    "Be concise and precise. Include numbers where available."
)


def _build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(c["text"] for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def _call_llm(prompt: str) -> str:
    """Call LLM: local llama.cpp server or OpenAI API."""
    from langchain_community.chat_models import ChatOpenAI
    from langchain.schema import HumanMessage, SystemMessage

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        llm = ChatOpenAI(
            api_key=openai_key,
            model="gpt-4o-mini",
            temperature=0,
        )
    else:
        llm = ChatOpenAI(
            base_url=os.getenv("LLAMA_URL", "http://localhost:8080/v1"),
            api_key="no-key",
            model="local-model",
            temperature=0,
        )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]
    return llm(messages).content


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    latency_ms: int


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    t0 = time.perf_counter()
    retriever = get_retriever()
    chunks = retriever.retrieve(req.question)

    if not chunks:
        return AskResponse(
            answer="No relevant detection data found.",
            sources=[],
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    prompt = _build_prompt(req.question, chunks)
    answer = _call_llm(prompt)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return AskResponse(
        answer=answer,
        sources=[f"chunk_{c['chunk_id']}" for c in chunks],
        latency_ms=latency_ms,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
