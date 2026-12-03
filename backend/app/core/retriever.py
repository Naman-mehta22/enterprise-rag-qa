import re
from typing import Optional
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from app.core.ingestor import DocumentIngestor


class HybridRetriever:
    def __init__(self, ingestor: DocumentIngestor):
        self.ingestor = ingestor
        self.vector_store = ingestor.vector_store

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def retrieve(
        self,
        query: str,
        candidate_k: int = 15,
        source_filter: Optional[str] = None,
    ) -> list[Document]:
        search_kwargs: dict = {"k": candidate_k}
        if source_filter:
            search_kwargs["filter"] = {"source": source_filter}

        dense_docs = self.vector_store.similarity_search(query, **search_kwargs)

        all_docs = self.ingestor.get_all_chunks()
        if source_filter:
            all_docs = [d for d in all_docs if d.metadata.get("source") == source_filter]

        sparse_docs: list[Document] = []
        if all_docs:
            tokenized_corpus = [self._tokenize(d.page_content) for d in all_docs]
            bm25 = BM25Okapi(tokenized_corpus)
            scores = bm25.get_scores(self._tokenize(query))
            ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            sparse_docs = [all_docs[i] for i in ranked_indices[:candidate_k] if scores[i] > 0]

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        k_rrf = 60

        for rank, doc in enumerate(dense_docs):
            cid = doc.metadata.get("chunk_id", doc.page_content[:40])
            doc_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)

        for rank, doc in enumerate(sparse_docs):
            cid = doc.metadata.get("chunk_id", doc.page_content[:40])
            doc_map[cid] = doc
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k_rrf + rank + 1)

        merged_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        return [doc_map[cid] for cid in merged_ids[:candidate_k]]
