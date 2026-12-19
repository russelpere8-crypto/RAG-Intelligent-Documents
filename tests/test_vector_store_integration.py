
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from src.retrieval.vector_store import VectorStoreService


class FakeEmbeddingService:

    def embed_documents(self, documents):
        return [[0.1] * 384 for _ in documents]

    def embed_query(self, query):
        return [0.1] * 384


def test_real_qdrant_storage_and_search():
    collection = "rag_integration_test"
    client = QdrantClient(url="http://localhost:6333")

    try:
        if client.collection_exists(collection):
            client.delete_collection(collection)

        service = VectorStoreService(
            embedding_service=FakeEmbeddingService(),
            collection_name=collection,
        )

        documents = [
            Document(page_content="Le RAG utilise une base vectorielle."),
            Document(page_content="Qdrant stocke les embeddings."),
        ]

        ids = service.add_documents(documents)
        results = service.search("Comment fonctionne Qdrant ?", k=2)

        assert len(ids) == 2
        assert len(results) == 2
        assert {
            doc.page_content for doc in results
        } == {
            doc.page_content for doc in documents
        }

    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
