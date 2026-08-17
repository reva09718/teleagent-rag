"""FastAPI REST API for TeleAgent-RAG."""

import os
import yaml
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(
    title="TeleAgent-RAG",
    description="Multi-agent RAG system for telecom RAN intelligence",
    version="1.0.0"
)

# API Key auth — read from env var; falls back to default for local dev.
API_KEY = os.getenv("TELEAGENT_API_KEY", "teleagent-rag-2026")
api_key_header = APIKeyHeader(name="X-API-Key")


async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return api_key


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3


class SourceInfo(BaseModel):
    text: str
    section_id: str
    doc: str
    distance: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceInfo]
    faithful: bool
    verification_score: float
    attempts: int
    latency: float


# Global RAG instance (loaded once at startup)
rag_instance = None


def get_rag():
    global rag_instance
    if rag_instance is None:
        from ..orchestrator import TeleAgentRAG
        rag_instance = TeleAgentRAG("configs/default.yaml")
        rag_instance.load_index()
    return rag_instance


@app.get("/health")
async def health():
    return {"status": "healthy", "model": "TeleAgent-RAG"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, api_key: str = Depends(verify_api_key)):
    import time
    start = time.time()

    rag = get_rag()
    result = rag.query(request.question)

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=[SourceInfo(**s) for s in result.sources],
        faithful=result.faithful,
        verification_score=result.verification.get('score', 0.0),
        attempts=result.attempts,
        latency=time.time() - start
    )


@app.get("/")
async def root():
    return {
        "name": "TeleAgent-RAG",
        "version": "1.0.0",
        "description": "Multi-agent RAG for telecom RAN intelligence",
        "endpoints": {
            "GET /health": "Health check",
            "POST /query": "Ask a telecom question",
        }
    }
