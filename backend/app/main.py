import os
import shutil
import time
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from app.core.generator import GroundedGenerator
from app.core.ingestor import DocumentIngestor
from app.core.reranker import CrossEncoderReranker
from app.core.retriever import HybridRetriever
from app.models.schemas import (
    DocumentInfo,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

app = FastAPI(title="Enterprise Document Q&A RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Initialize pipeline components once at startup
ingestor = DocumentIngestor()
retriever = HybridRetriever(ingestor=ingestor)
reranker = CrossEncoderReranker()
generator = GroundedGenerator()


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "enterprise-rag-qa"}


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return ingestor.list_documents()


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    save_path = os.path.join(DATA_DIR, file.filename)
    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = ingestor.ingest_file(file_path=save_path, filename=file.filename)
        return IngestResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    start_time = time.perf_counter()
    try:
        # Stage 1: Hybrid retrieval (Dense ChromaDB + Sparse BM25)
        candidates = retriever.retrieve(
            query=request.question,
            candidate_k=15,
            source_filter=request.source_filter,
        )

        # Stage 2: Cross-Encoder re-ranking
        reranked = reranker.rerank(
            query=request.question,
            candidates=candidates,
            top_k=request.top_k,
        )

        # Stage 3: Grounded LLM generation with citations
        answer, citations = generator.generate(
            question=request.question,
            reranked_docs=reranked,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return QueryResponse(
            answer=answer,
            citations=citations,
            latency_ms=latency_ms,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")