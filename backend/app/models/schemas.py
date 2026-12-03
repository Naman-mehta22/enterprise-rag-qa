from pydantic import BaseModel, Field
from typing import List, Optional


class IngestResponse(BaseModel):
    filename: str
    file_type: str
    total_chunks: int
    status: str


class DocumentInfo(BaseModel):
    filename: str
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question to answer from indexed documents")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of re-ranked chunks to pass to the LLM")
    source_filter: Optional[str] = Field(default=None, description="Optional filename to filter search results")


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int
    rerank_score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    latency_ms: float