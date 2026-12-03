import os
import time
from dotenv import load_dotenv
from google import genai
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from app.models.schemas import Citation

load_dotenv()

SYSTEM_PROMPT = """You are an Enterprise Document Q&A assistant.
Answer the user's question strictly using ONLY the provided context passages below.

Rules:
1. Do NOT use outside knowledge, assumptions, or extrapolation.
2. If the context does not contain enough information to answer the question, respond ONLY with:
   "Insufficient information in the provided documents to answer this question."
3. Cite your sources inline using the exact bracketed source tag provided with each passage, e.g..
4. Be concise, accurate, and factual.

Context Passages:
{context}
"""


def _extract_text(content) -> str:
    """Normalize string or Gemini 3.x list-of-blocks response content into a clean string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content)


def _discover_available_models(api_key: str) -> list[str]:
    """Discover active Gemini 3.x / latest models enabled for new API keys."""
    client = genai.Client(api_key=api_key)
    valid_models: list[str] = []

    for m in client.models.list():
        actions = getattr(m, "supported_actions", []) or []
        name = getattr(m, "name", "").replace("models/", "")
        if "generateContent" not in actions or "gemini" not in name:
            continue

        if any(
            blocked in name
            for blocked in (
                "embedding",
                "imagen",
                "tts",
                "audio",
                "vision",
                "robotics",
                "gemini-1.",
                "gemini-2.",
            )
        ):
            continue

        valid_models.append(name)

    preferred_order = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.8-pro",
        "gemini-3.5-pro",
        "gemini-flash-latest",
        "gemini-pro-latest",
    ]
    ordered = [m for m in preferred_order if m in valid_models]
    for m in valid_models:
        if m not in ordered:
            ordered.append(m)

    for fallback in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
        if fallback not in ordered:
            ordered.append(fallback)

    print(f"[GroundedGenerator] Active model failover chain: {ordered}")
    return ordered


class GroundedGenerator:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "your_api_key_here":
            raise ValueError("GOOGLE_API_KEY is missing in backend/.env")

        self.model_names = _discover_available_models(api_key)
        self.llms = [
            ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.0,
                max_retries=1,
            )
            for model_name in self.model_names
        ]
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )

    def generate(
        self,
        question: str,
        reranked_docs: list[tuple[Document, float]],
    ) -> tuple[str, list[Citation]]:
        if not reranked_docs:
            return (
                "Insufficient information in the provided documents to answer this question.",
                [],
            )

        context_blocks: list[str] = []
        citations: list[Citation] = []

        for doc, score in reranked_docs:
            source = doc.metadata.get("source", "unknown")
            page = int(doc.metadata.get("page", 1))
            chunk_id = doc.metadata.get("chunk_id", "unknown")

            context_blocks.append(
                f"[Source: {source} | Page {page}]\n{doc.page_content}"
            )
            citations.append(
                Citation(
                    chunk_id=chunk_id,
                    source=source,
                    page=page,
                    rerank_score=round(score, 4),
                    snippet=doc.page_content[:240].replace("\n", " ") + "...",
                )
            )

        formatted_context = "\n\n---\n\n".join(context_blocks)
        payload = {"context": formatted_context, "question": question}

        last_err = None
        for model_name, llm in zip(self.model_names, self.llms):
            for attempt in range(2):
                try:
                    response = (self.prompt | llm).invoke(payload)
                    return _extract_text(response.content), citations
                except Exception as e:
                    last_err = e
                    err_str = str(e)
                    if any(code in err_str for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if "404" in err_str or "NOT_FOUND" in err_str:
                        break
                    raise

        raise last_err