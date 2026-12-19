
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.main import app, rag_service


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_pdf_success(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "ingest_document",
        MagicMock(return_value=3),
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "guide.pdf",
                b"fake pdf content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["chunks_indexed"] == 3
    assert response.json()["status"] == "success"


def test_upload_invalid_extension():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "image.png",
                b"fake image",
                "image/png",
            )
        },
    )

    assert response.status_code == 400


def test_upload_empty_document(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "ingest_document",
        MagicMock(return_value=0),
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400



def test_chat_success(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "ask_with_sources",
        MagicMock(return_value={
            "answer": "Qdrant stocke les embeddings.",
            "sources": [
                {
                    "source": "guide.pdf",
                    "page": 1,
                    "chunk_id": 0,
                    "score": 0.85,
                    "content": "Qdrant est une base de données vectorielle.",
                }
            ],
        }),
    )

    response = client.post(
        "/chat",
        json={
            "question": "Quel est le rôle de Qdrant ?",
            "k": 4,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Qdrant stocke les embeddings."
    assert data["question"] == "Quel est le rôle de Qdrant ?"

    assert len(data["sources"]) == 1
    assert data["sources"][0]["source"] == "guide.pdf"
    assert data["sources"][0]["page"] == 1
    assert data["sources"][0]["score"] == 0.85


def test_chat_empty_question():
    response = client.post(
        "/chat",
        json={"question": ""},
    )

    assert response.status_code == 400


def test_chat_invalid_k(monkeypatch):
    response = client.post(
        "/chat",
        json={
            "question": "Une question ?",
            "k": 0,
        },
    )

    assert response.status_code == 400
