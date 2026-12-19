
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.rag_service import RAGService


@pytest.fixture
def services():
    vector_store = MagicMock()
    generation_service = MagicMock()

    service = RAGService(
        vector_store=vector_store,
        generation_service=generation_service,
    )

    return service, vector_store, generation_service


def test_ingest_document_success(services):
    service, vector_store, _ = services

    documents = [
        Document(
            page_content="Le RAG combine recherche documentaire et génération."
        )
    ]

    chunks = [
        Document(page_content="Le RAG combine recherche documentaire.")
    ]

    with (
        patch("src.rag_service.load_document", return_value=documents),
        patch("src.rag_service.split_documents", return_value=chunks),
    ):
        result = service.ingest_document("document.pdf")

    assert result == 1
    vector_store.add_documents.assert_called_once_with(chunks)


def test_ingest_empty_document(services):
    service, vector_store, _ = services

    with patch("src.rag_service.load_document", return_value=[]):
        result = service.ingest_document("document.pdf")

    assert result == 0
    vector_store.add_documents.assert_not_called()


def test_ingest_empty_chunks(services):
    service, vector_store, _ = services

    documents = [Document(page_content="Contenu")]

    with (
        patch("src.rag_service.load_document", return_value=documents),
        patch("src.rag_service.split_documents", return_value=[]),
    ):
        result = service.ingest_document("document.pdf")

    assert result == 0
    vector_store.add_documents.assert_not_called()


def test_ask_success(services):
    service, vector_store, generation_service = services

    vector_store.search.return_value = [
        Document(
            page_content="Qdrant stocke les embeddings.",
            metadata={"source": "guide.pdf"},
        )
    ]

    generation_service.generate.return_value = (
        "Qdrant est une base vectorielle."
    )

    result = service.ask("Quel est le rôle de Qdrant ?")

    assert result == "Qdrant est une base vectorielle."

    vector_store.search.assert_called_once_with(
        query="Quel est le rôle de Qdrant ?",
        k=4,
    )

    generation_service.generate.assert_called_once()


def test_ask_no_results(services):
    service, vector_store, generation_service = services

    vector_store.search.return_value = []

    result = service.ask("Question sans résultat")

    assert "Aucun passage pertinent" in result
    generation_service.generate.assert_not_called()


def test_ask_empty_question(services):
    service, _, _ = services

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.ask("")


def test_close(services):
    service, vector_store, generation_service = services

    service.close()

    vector_store.close.assert_called_once()
    generation_service.close.assert_called_once()
