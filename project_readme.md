# Enterprise Document Q&A — Hybrid RAG & Cross-Encoder Re-Ranking

An end-to-end Retrieval-Augmented Generation (RAG) web application built with **FastAPI**, **LangChain**, **ChromaDB**, **Gemini**, and **React**. Designed for accurate, hallucination-resistant question answering over enterprise documents (`.pdf`, `.docx`, `.txt`, `.md`) with verifiable inline citations and re-ranking confidence scores.

## Key Features

- **Multi-Format Document Ingestion:** Extracts text across PDF pages (`PyMuPDF`), Word paragraphs, tables, and headers/footers (`python-docx`), Markdown, and plain text files into semantically chunked vector embeddings.
- **Hybrid Retrieval (Dense + Lexical):** Combines semantic vector search (`BAAI/bge-small-en-v1.5` in ChromaDB) with keyword-based BM25 retrieval using Reciprocal Rank Fusion (RRF) so both conceptual queries and exact identifiers (codes, registration numbers, acronyms) are captured.
- **Cross-Encoder Re-Ranking:** Scores candidate passages jointly against the user query with `cross-encoder/ms-marco-MiniLM-L-6-v2` to surface only the highest-precision `Top-K` context chunks.
- **Grounded Generation & Failover:** Enforces strict context-only answering with `[Source | Page]` inline citations, automatic fallback to `"Insufficient information..."` when answers are absent from documents, and dynamic Gemini model discovery with retry/failover handling.
- **Interactive Workspace UI:** Dark-themed React + Vite interface featuring real-time document indexing, source filtering, adjustable `Top-K` context depth, response latency tracking, and expandable citation cards.

## Architecture

```text
Document Upload (.pdf, .docx, .txt, .md)
       │
       ▼
[Ingestor] ──► Semantic Chunking ──► ChromaDB (BAAI/bge-small-en-v1.5) + BM25 Index
                                                    │
User Query + Source Filter ─────────────────────────▼
                                   [Hybrid Retriever (Dense + BM25)]
                                                    │ (Top-15 Candidates)
                                                    ▼
                                   [Cross-Encoder Re-Ranker (MiniLM-L-6)]
                                                    │ (Top-K Context)
                                                    ▼
                                   [Grounded Gemini Generator] ──► Answer + Citations + Latency
```

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, LangChain, ChromaDB, `rank_bm25`, `sentence-transformers`, `google-genai`, `PyMuPDF`, `python-docx`
- **Frontend:** React, Vite, Lucide Icons, Custom CSS

## Project Structure

```text
enterprise-rag-qa/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   ├── ingestor.py      # Multi-format parsing (PDF, DOCX paragraphs + tables, TXT, MD)
│   │   │   ├── retriever.py     # Hybrid Dense + BM25 retrieval with metadata filtering
│   │   │   ├── reranker.py      # Cross-Encoder passage scoring and Top-K selection
│   │   │   └── generator.py     # Grounded Gemini prompt chain with dynamic model failover
│   │   ├── models/
│   │   │   └── schemas.py       # Pydantic request/response & citation models
│   │   └── main.py              # FastAPI routes (/ingest, /query, /documents) & CORS
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Knowledge base sidebar, query controls & citation viewer
│   │   └── App.css              # Dark obsidian UI theme
│   └── package.json
├── .gitignore
├── LICENSE
└── README.md
```

## Local Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Naman-mehta22/enterprise-rag-qa.git
cd enterprise-rag-qa
```

### 2. Backend Setup (FastAPI)

```bash
cd backend
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

Create a `backend/.env` file with your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
CHROMA_PERSIST_DIR=./chroma_db
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

Start the FastAPI server:

```bash
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup (React + Vite)

Open a second terminal in the root directory:

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser (or inspect the interactive Swagger API docs at **`http://127.0.0.1:8000/docs`**).

## Cloud Deployment

- **Backend (Render):** Set Root Directory to `backend`, Build Command to `pip install -r requirements.txt`, Start Command to `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, and add the `.env` variables in Render's Environment settings.
- **Frontend (Netlify):** Set Base Directory to `frontend`, Build Command to `npm run build`, Publish Directory to `frontend/dist`, and set `VITE_API_URL` to your deployed Render backend URL.

## License

Licensed under the [MIT License](LICENSE).