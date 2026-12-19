

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.rag_service import RAGService


app = FastAPI(
    title="RAG Intelligent Documents",
    description="API de recherche et de question-réponse sur des documents.",
    version="1.1.0",
)

rag_service = RAGService()


class ChatRequest(BaseModel):
    question: str
    k: int = 4


class SourceResponse(BaseModel):
    source: str
    page: int | None = None
    chunk_id: int | None = None
    score: float
    content: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse] = []


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Seuls les fichiers PDF et TXT sont acceptés.",
        )

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            shutil.copyfileobj(file.file, temporary_file)

        chunks_count = rag_service.ingest_document(temporary_path)

        if chunks_count == 0:
            raise HTTPException(
                status_code=400,
                detail="Le document ne contient aucun texte exploitable.",
            )

        return {
            "filename": file.filename,
            "chunks_indexed": chunks_count,
            "status": "success",
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Erreur lors de l'indexation du document.",
        ) from error

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

        await file.close()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = rag_service.ask_with_sources(
            question=request.question,
            k=request.k,
        )

        return ChatResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Erreur lors de la génération de la réponse.",
        ) from error
