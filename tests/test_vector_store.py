
import pytest

from langchain_core.documents import Document

from src.retrieval import vector_store


class FakeEmbeddingService:
    def embed_documents(self, documents):
        return [[0.1] * 384 for _ in documents]

    def embed_query(self, query):
        return [0.1] * 384


class FakeClient:
    def __init__(self, **kwargs):
        self.collections = set()
        self.created = []

    def collection_exists(self, name):
        return name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.collections.add(collection_name)
        self.created.append(collection_name)

    def close(self):
        pass


class FakeVectorStore:
    def __init__(self, **kwargs):
        self.documents = []

    def add_documents(self, documents):
        self.documents.extend(documents)
        return ["id-1"] * len(documents)

    def similarity_search(self, query, k):
        return self.documents[:k]


def setup_fakes(monkeypatch):
    monkeypatch.setattr(
        vector_store, "QdrantClient", FakeClient
    )
    monkeypatch.setattr(
        vector_store, "QdrantVectorStore", FakeVectorStore
    )


def test_create_collection(monkeypatch):
    setup_fakes(monkeypatch)

    service = vector_store.VectorStoreService(
        embedding_service=FakeEmbeddingService()
    )

    assert service.collection_name == "documents"
    assert service.client.created == ["documents"]


def test_add_documents(monkeypatch):
    setup_fakes(monkeypatch)

    service = vector_store.VectorStoreService(
        embedding_service=FakeEmbeddingService()
    )

    documents = [
        Document(page_content="Introduction au RAG")
    ]

    ids = service.add_documents(documents)

    assert len(ids) == 1
    assert len(service.vector_store.documents) == 1


def test_empty_documents(monkeypatch):
    setup_fakes(monkeypatch)

    service = vector_store.VectorStoreService(
        embedding_service=FakeEmbeddingService()
    )

    assert service.add_documents([]) == []


def test_search(monkeypatch):
    setup_fakes(monkeypatch)

    service = vector_store.VectorStoreService(
        embedding_service=FakeEmbeddingService()
    )

    service.add_documents([
        Document(page_content="Le RAG combine recherche et génération")
    ])

    results = service.search("Comment fonctionne le RAG ?")

    assert len(results) == 1


def test_invalid_search(monkeypatch):
    setup_fakes(monkeypatch)

    service = vector_store.VectorStoreService(
        embedding_service=FakeEmbeddingService()
    )

    with pytest.raises(ValueError):
        service.search("   ")

    with pytest.raises(ValueError):
        service.search("RAG", k=0)

