
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()


class GenerationService:
    """Service de génération de réponses avec un LLM cloud."""

    def __init__(
        self,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
    ):
        self.provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        self.api_key = os.getenv("LLM_API_KEY")
        self.model = os.getenv("LLM_MODEL")

        if self.provider != "gemini":
            raise ValueError(
                f"Unsupported LLM provider: {self.provider}"
            )

        if not self.api_key:
            raise ValueError("LLM_API_KEY is missing.")

        if not self.model:
            raise ValueError("LLM_MODEL is missing.")

        self.client = genai.Client(api_key=self.api_key)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def generate(self, question: str, context: str) -> str:
        """Génère une réponse fondée sur le contexte documentaire."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not context or not context.strip():
            raise ValueError("Context cannot be empty.")

        prompt = f"""
Tu es un assistant spécialisé dans l'analyse documentaire.

RÈGLES :
- Réponds uniquement à partir du contexte fourni.
- N'invente aucune information.
- Si le contexte ne contient pas la réponse,
  indique clairement que l'information est absente.
- Réponds en français de manière claire et précise.

CONTEXTE :
{context}

QUESTION :
{question}
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
        )

        if not response.text:
            raise RuntimeError("The LLM returned an empty response.")

        return response.text.strip()

    def close(self):
        """Ferme le client."""
        self.client.close()

