

import pytest

from langchain_core.documents import Document
from src.ingestion.text_splitter import split_documents


def test_split_document():
    document = Document(
        page_content="Bonjour. " * 300,
        metadata={"source": "test.txt"},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 200 for chunk in chunks)


def test_preserve_metadata():
    document = Document(
        page_content="Contenu du document.",
        metadata={"source": "rapport.pdf", "page": 2},
    )

    chunks = split_documents([document])

    assert chunks[0].metadata["source"] == "rapport.pdf"
    assert chunks[0].metadata["page"] == 2
    assert chunks[0].metadata["chunk_id"] == 0


def test_empty_documents():
    assert split_documents([]) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=100, chunk_overlap=100)
