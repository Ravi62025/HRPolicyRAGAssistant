
"""
LangGraph Studio entry point for the HR Policy RAG Assistant.

Builds the HR agent using local Qdrant storage, local embeddings,
and the configured Groq chat model.

LangGraph Studio manages graph persistence, so no application-level
checkpointer is attached here.
"""

from hr_assistant.logging_config import configure_logging
from hr_assistant.pipeline import build_hr_assistant


# Configure application logging before initializing the agent.
configure_logging()


# Build the agent without an application-level checkpointer.
agent = build_hr_assistant(checkpointer=False)


# Export the compiled graph for LangGraph Studio.
graph = agent
