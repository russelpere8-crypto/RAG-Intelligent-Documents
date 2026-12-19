
from pathlib import Path
import fitz
from langchain_core.documents import Document
SUPPORTED_FORMATS = {".pdf", ".txt"}
def validate_document(file_path: str | Path) -> Path:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {path.suffix}. "
            f"Supported formats: {SUPPORTED_FORMATS}"
        )

    return path

def load_pdf(path: Path) -> list[Document]:
    documents = []

    with fitz.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text("text").strip()

            if content:
                documents.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source": str(path.resolve()),
                            "file_name": path.name,
                            "file_type": "pdf",
                            "page": page_number,
                        },
                    )
                )

    return documents


def load_txt(path: Path) -> list[Document]:

    content = path.read_text(encoding="utf-8-sig").strip()

    if not content:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "file_type": "txt",
                "page": 1,
            },
        )
    ]
def load_document(file_path: str | Path) -> list[Document]:
    path = validate_document(file_path)

    if path.suffix.lower() == ".pdf":
        return load_pdf(path)

    if path.suffix.lower() == ".txt":
        return load_txt(path)

    return []
