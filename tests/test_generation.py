
import pytest
from unittest.mock import MagicMock, patch

from src.generation.generation_service import GenerationService


@pytest.fixture
def service():
    with patch(
        "src.generation.generation_service.genai.Client"
    ) as mock_client:

        instance = GenerationService.__new__(GenerationService)

        instance.provider = "gemini"
        instance.api_key = "fake-api-key"
        instance.model = "gemini-3.5-flash-lite"
        instance.client = mock_client.return_value
        instance.temperature = 0.2
        instance.max_output_tokens = 1024

        yield instance


def test_generate_success(service):
    service.client.models.generate_content.return_value = (
        MagicMock(text="Qdrant stocke les embeddings.")
    )

    result = service.generate(
        question="Quel est le rôle de Qdrant ?",
        context="Qdrant stocke les embeddings.",
    )

    assert result == "Qdrant stocke les embeddings."


def test_generate_empty_question(service):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.generate("", "Contexte documentaire")


def test_generate_empty_context(service):
    with pytest.raises(ValueError, match="Context cannot be empty"):
        service.generate("Une question ?", "")


def test_generate_empty_response(service):
    service.client.models.generate_content.return_value = (
        MagicMock(text=None)
    )

    with pytest.raises(RuntimeError, match="empty response"):
        service.generate(
            question="Question ?",
            context="Contexte documentaire",
        )


def test_close(service):
    service.close()

    service.client.close.assert_called_once()
