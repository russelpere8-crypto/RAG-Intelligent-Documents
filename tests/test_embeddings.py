
import numpy as np
import pytest

from langchain_core.documents import Document
from src.embeddings import embedding_service


class FakeModel:
    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return np.array([0.1, 0.2, 0.3])

        return np.array([
            [0.1, 0.2, 0.3] for _ in texts
        ])


def test_embed_documents(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        lambda name: FakeModel(),
    )

    service = embedding_service.EmbeddingService()

    documents = [
        Document(page_content="Data Engineering"),
        Document(page_content="Intelligence artificielle"),
    ]

    vectors = service.embed_documents(documents)

    assert len(vectors) == 2
    assert len(vectors[0]) == 3


def test_embed_query(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        lambda name: FakeModel(),
    )

    service = embedding_service.EmbeddingService()

    vector = service.embed_query("Qu'est-ce que le RAG ?")

    assert len(vector) == 3


def test_empty_documents(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        lambda name: FakeModel(),
    )

    service = embedding_service.EmbeddingService()

    assert service.embed_documents([]) == []


def test_empty_query(monkeypatch):
    monkeypatch.setattr(
        embedding_service,
        "SentenceTransformer",
        lambda name: FakeModel(),
    )

    service = embedding_service.EmbeddingService()

    with pytest.raises(ValueError):
        service.embed_query("   ")
