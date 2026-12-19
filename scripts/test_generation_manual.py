
from src.generation.generation_service import GenerationService

service = GenerationService()

try:
    context = """
    Le projet RAG utilise Qdrant comme base vectorielle.
    Les documents sont transformés en embeddings.
    Qdrant permet de retrouver les passages pertinents.
    """

    answer = service.generate(
        question="Quel est le rôle de Qdrant ?",
        context=context,
    )

    print("\nGENERATION REUSSIE")
    print("Réponse :", answer)

except Exception as error:
    print("\nECHEC DE GENERATION")
    print("Type :", type(error).__name__)
    print("Code :", getattr(error, "code", "inconnu"))
    print("Détail :", getattr(error, "message", str(error)))

finally:
    service.close()

