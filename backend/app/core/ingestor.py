import os
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
COLLECTION_NAME = "enterprise_docs"


class DocumentIngestor:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _parse_file(self, file_path: str, filename: str) -> list[Document]:
        ext = os.path.splitext(filename)[1].lower()
        raw_docs: list[Document] = []

        if ext == ".pdf":
            pdf = fitz.open(file_path)
            for page_idx, page in enumerate(pdf):
                text = page.get_text("text").strip()
                if text:
                    raw_docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": filename, "page": page_idx + 1, "file_type": "pdf"},
                        )
                    )
            pdf.close()

        elif ext == ".docx":
            doc = DocxDocument(file_path)
            full_text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
            if full_text:
                raw_docs.append(
                    Document(
                        page_content=full_text,
                        metadata={"source": filename, "page": 1, "file_type": "docx"},
                    )
                )

        elif ext in {".txt", ".md"}:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
            if text:
                raw_docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": 1, "file_type": ext.lstrip(".")},
                    )
                )
        else:
            raise ValueError(f"Unsupported file format: {ext}. Supported: .pdf, .docx, .txt, .md")

        return raw_docs

    def ingest_file(self, file_path: str, filename: str) -> dict:
        raw_docs = self._parse_file(file_path, filename)
        if not raw_docs:
            raise ValueError(f"No readable text found in '{filename}'.")

        chunks = self.splitter.split_documents(raw_docs)
        ids = []
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{filename}::chunk_{idx}"
            chunk.metadata["chunk_id"] = chunk_id
            chunk.metadata["chunk_index"] = idx
            ids.append(chunk_id)

        self.vector_store.add_documents(documents=chunks, ids=ids)

        return {
            "filename": filename,
            "file_type": os.path.splitext(filename)[1].lower().lstrip("."),
            "total_chunks": len(chunks),
            "status": "indexed",
        }

    def list_documents(self) -> list[dict]:
        data = self.vector_store.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            src = meta.get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return [{"filename": k, "chunk_count": v} for k, v in counts.items()]

    def get_all_chunks(self) -> list[Document]:
        data = self.vector_store.get(include=["documents", "metadatas"])
        docs = []
        for text, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
            docs.append(Document(page_content=text, metadata=meta or {}))
        return docs