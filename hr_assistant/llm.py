
"""
LLM configuration for the HR Policy RAG Assistant.

Provides a Groq-backed chat model using settings from the project's
.env file.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from hr_assistant.config import BASE_DIR


def get_llm() -> ChatGroq:
    """
    Initialize and return the configured Groq chat model.

    Returns:
        ChatGroq: Configured Groq chat model.

    Raises:
        ValueError: If the Groq API key is missing.
    """
    load_dotenv(BASE_DIR / ".env", override=False)

    api_key = os.getenv("AI_API_KEY")
    model_name = os.getenv("AI_MODEL", "llama-3.3-70b-versatile")
    temperature = float(os.getenv("AI_TEMPERATURE", "0"))

    if not api_key:
        raise ValueError(
            "AI_API_KEY is missing. Add your Groq API key to the .env file."
        )

    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
    )
