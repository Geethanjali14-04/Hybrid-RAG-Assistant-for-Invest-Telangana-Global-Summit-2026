import json
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

from src.config import CHROMA_DIR, CHUNKS_PATH, EMBEDDING_MODEL, TOP_K


def load_chunk_documents():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError("Chunks not found. Run ingestion first.")
    docs = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                item = json.loads(line)
                docs.append(Document(
                    page_content=item["page_content"],
                    metadata=item.get("metadata", {}),
                ))
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid chunk at line {line_number}.") from exc
    if not docs:
        raise ValueError("Chunk index is empty.")
    return docs


class HybridRetriever:
    """BM25 + dense vector retrieval combined with Reciprocal Rank Fusion."""

    def __init__(self, top_k=TOP_K):
        if not CHROMA_DIR.exists():
            raise FileNotFoundError("Vector index missing. Run ingestion first.")
        self.top_k = top_k
        self.documents = load_chunk_documents()
        self.bm25 = BM25Retriever.from_documents(self.documents)
        self.bm25.k = top_k * 2

        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        vector_store = Chroma(
            collection_name="telangana_summit_report",
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )
        self.vector_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k * 2},
        )

    @staticmethod
    def _key(doc):
        return (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", ""),
            doc.metadata.get("start_index", ""),
            doc.page_content[:160],
        )

    def invoke(self, query):
        if not query or not query.strip():
            raise ValueError("Please enter a question.")
        keyword_docs = self.bm25.invoke(query)
        semantic_docs = self.vector_retriever.invoke(query)

        # RRF score = sum(1 / (60 + rank)) across retrieval lists.
        scores, documents = {}, {}
        for result_list in (keyword_docs, semantic_docs):
            for rank, doc in enumerate(result_list, start=1):
                key = self._key(doc)
                documents[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        ordered_keys = sorted(scores, key=scores.get, reverse=True)
        return [documents[key] for key in ordered_keys[:self.top_k]]
