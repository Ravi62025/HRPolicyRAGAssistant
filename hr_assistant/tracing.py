
"""
Optional LangSmith tracing status for the HR Policy RAG Assistant.

LangChain automatically handles LangSmith tracing through environment
variables. This module only reports whether tracing is configured.

Tracing should remain disabled by default to protect local HR data.
"""

import logging
import os

from hr_assistant import config  # Loads the project's .env configuration.

logger = logging.getLogger(__name__)


def check_langsmith_tracing() -> None:
    """
    Log whether LangSmith tracing is enabled.

    Does not enable or disable tracing. LangChain reads the relevant
    environment variables automatically.
    """
    tracing_enabled = (
        os.getenv("LANGSMITH_TRACING", "false").strip().lower()
        in {"true", "1", "yes"}
    )

    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv("LANGSMITH_PROJECT", "default")

    if tracing_enabled and api_key:
        logger.warning(
            "LangSmith tracing is ENABLED for project '%s'. "
            "Prompts, retrieved documents, and model responses may "
            "be transmitted to LangSmith.",
            project,
        )
    elif tracing_enabled:
        logger.warning(
            "LangSmith tracing is requested, but LANGSMITH_API_KEY "
            "is missing."
        )
    else:
        logger.info(
            "LangSmith tracing is DISABLED. "
            "No LangSmith traces should be submitted."
        )


if __name__ == "__main__":
    from hr_assistant.logging_config import configure_logging

    configure_logging()
    check_langsmith_tracing()
