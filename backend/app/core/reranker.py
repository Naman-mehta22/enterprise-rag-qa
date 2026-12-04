from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CrossEncoderReranker:
    def __init__(self, model_name: str | None = None):
        # Lightweight TF-IDF + cosine similarity scorer (avoids PyTorch 512MB RAM limit)
        pass

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 4,
    ) -> list[tuple[Document, float]]:
        if not documents:
            return []

        texts = [query] + [doc.page_content for doc in documents]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(texts)
        scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        scored_docs = list(zip(documents, [float(s) for s in scores]))
        scored_docs.sort(key=lambda item: item[1], reverse=True)
        return scored_docs[:top_k]