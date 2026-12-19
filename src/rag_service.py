
from pathlib import Path

from src.generation.generation_service import GenerationService
from src.ingestion.document_loader import load_document
from src.ingestion.text_splitter import split_documents
from src.retrieval.vector_store import VectorStoreService


class RAGService:

    def __init__(
        self,
        vector_store=None,
        generation_service=None,
    ):
        self.vector_store = vector_store or VectorStoreService()
        self.generation_service = (
            generation_service or GenerationService()
        )

    def ingest_document(self, file_path: str | Path) -> int:
        documents = load_document(file_path)

        if not documents:
            return 0

        chunks = split_documents(documents)

        if not chunks:
            return 0

        self.vector_store.add_documents(chunks)

        return len(chunks)


    def ask_with_sources(
        self,
        question: str,
        k: int = 4,
    ) -> dict:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        results = self.vector_store.search_with_scores(
            query=question,
            k=k,
        )

        MIN_SIMILARITY_SCORE = 0.40

        results = [
            (document, score)
            for document, score in results
            if score >= MIN_SIMILARITY_SCORE
        ]

        if not results:
            return {
                "answer": "Aucun passage pertinent trouvé dans les documents.",
                "sources": [],
            }

        context_parts = []
        sources = []

        for index, (document, score) in enumerate(results, start=1):
            metadata = document.metadata

            source = metadata.get("source", "Source inconnue")
            page = metadata.get("page")
            chunk_id = metadata.get("chunk_id")

            context_parts.append(
                f"[Passage {index} | Source : {source}]\n"
                f"{document.page_content}"
            )

            sources.append({
                "source": str(source),
                "page": page,
                "chunk_id": chunk_id,
                "score": float(score),
                "content": document.page_content,
            })

        context = "\n\n".join(context_parts)

        answer = self.generation_service.generate(
            question=question,
            context=context,
        )

        return {
            "answer": answer,
            "sources": sources,
        }


    def ask(self, question: str, k: int = 4) -> str:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        documents = self.vector_store.search(
            query=question,
            k=k,
        )

        if not documents:
            return "Aucun passage pertinent trouvé dans les documents."

        context_parts = []

        for index, document in enumerate(documents, start=1):
            source = document.metadata.get(
                "source", "Source inconnue"
            )

            context_parts.append(
                f"[Passage {index} | Source : {source}]\n"
                f"{document.page_content}"
            )

        context = "\n\n".join(context_parts)

        return self.generation_service.generate(
            question=question,
            context=context,
        )

    def close(self):
        self.vector_store.close()
        self.generation_service.close()
