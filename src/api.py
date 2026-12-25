import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import GENERATION_MODEL, TOP_K
from src.generator import ComplianceGenerator, ComplianceResponse
from src.retriever import HybridRetriever, expand_context

app = FastAPI(
    title="SafetyGuard OSHA Compliance RAG API",
    description="Citation-enforced RAG service grounded in 29 CFR Part 1910 and Part 1904.",
    version="0.1.0",
)

retriever = HybridRetriever()
generator = ComplianceGenerator()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    top_k: int = Field(default=TOP_K, ge=1, le=10)


class QueryAPIResponse(ComplianceResponse):
    latency_ms: float


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "generation_model": GENERATION_MODEL,
        "indexed_chunks": len(retriever.chunks),
        "dense_index_loaded": retriever.embeddings is not None,
    }


@app.post("/query", response_model=QueryAPIResponse)
def query_compliance(req: QueryRequest) -> QueryAPIResponse:
    start = time.perf_counter()
    try:
        chunks = retriever.retrieve(req.question, top_k=req.top_k)
        expanded_chunks = expand_context(chunks, retriever.chunks)
        result = generator.generate(req.question, expanded_chunks)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return QueryAPIResponse(**result.model_dump(), latency_ms=elapsed_ms)