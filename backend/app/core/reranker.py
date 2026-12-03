import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

load_dotenv()

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")


class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder(RERANKER_MODEL, device="cpu")

    def rerank(
        self,
        query: str,
        candidates: list[Document],
        top_k: int = 4,
    ) -> list[tuple[Document, float]]:
        if not candidates:
            return []

        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.model.predict(pairs)

        scored_docs = list(zip(candidates, [float(s) for s in scores]))
        scored_docs.sort(key=lambda item: item[1], reverse=True)

        return scored_docs[:top_k]
