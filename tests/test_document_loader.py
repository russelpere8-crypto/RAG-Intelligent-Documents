
import pytest
import fitz

from src.ingestion.document_loader import load_document

def test_load_txt(tmp_path):
    file = tmp_path / "test.txt"
    file.write_text("Bonjour, ceci est un document RAG.", encoding="utf-8")
    documents = load_document(file)
    assert len(documents) == 1
    assert "document RAG" in documents[0].page_content
    assert documents[0].metadata["file_type"] == "txt"

def test_load_pdf(tmp_path):
    file = tmp_path / "test.pdf"
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Document PDF pour notre projet RAG.")
    pdf.save(file)
    pdf.close()
    documents = load_document(file)
    assert len(documents) == 1
    assert "projet RAG" in documents[0].page_content
    assert documents[0].metadata["page"] == 1

def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_document("document_inexistant.pdf")

def test_unsupported_format(tmp_path):
    file = tmp_path / "document.docx"
    file.write_text("Contenu", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(file)

def test_empty_txt(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")
    assert load_document(file) == []
