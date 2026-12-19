
import os

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from src.embeddings.embedding_service import EmbeddingService


VECTOR_SIZE = 384


class RAGEmbeddings(Embeddings):

    def __init__(self, service):
        self.service = service

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        documents = [
            Document(page_content=text) for text in texts
        ]
        return self.service.embed_documents(documents)

    def embed_query(self, text: str) -> list[float]:
        return self.service.embed_query(text)


class VectorStoreService:

    def __init__(
        self,
        embedding_service=None,
        url: str | None = None,
        collection_name: str | None = None,
    ):
        self.collection_name = (
            collection_name
            or os.getenv("QDRANT_COLLECTION", "documents")
        )

        self.client = QdrantClient(
            url=url or os.getenv(
                "QDRANT_URL", "http://localhost:6333"
            )
        )

        service = embedding_service or EmbeddingService()
        self.embeddings = RAGEmbeddings(service)

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        if not documents:
            return []

        return self.vector_store.add_documents(documents)

    def search(self, query: str, k: int = 4) -> list[Document]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        return self.vector_store.similarity_search(
            query=query,
            k=k,
        )

    def search_with_scores(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        return self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
        )

    def close(self):
        self.client.close()
