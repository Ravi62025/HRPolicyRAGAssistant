
"""
Pipeline orchestration for the HR Policy RAG Assistant.

Connects the local Qdrant vector store, search tool, Groq LLM,
and LangGraph agent. Supports optional conversation memory.
"""

import logging

from langgraph.checkpoint.memory import InMemorySaver

from hr_assistant import config
from hr_assistant.agent import create_hr_agent
from hr_assistant.llm import get_llm
from hr_assistant.tools import create_search_tool
from hr_assistant.vector_store import collection_exists, load_vector_store

logger = logging.getLogger(__name__)


def _bootstrap_collection(collection_name: str, ingest_fn) -> None:
    """
    Create a missing Qdrant collection using local document ingestion.

    Existing collections are left untouched. No cloud storage or
    external document upload is performed.

    Args:
        collection_name: Name of the Qdrant collection to check.
        ingest_fn: Local ingestion function to execute if missing.
    """
    if collection_exists(collection_name):
        logger.info("Collection '%s' already exists.", collection_name)
        return

    logger.info(
        "Collection '%s' not found. Starting local ingestion.",
        collection_name,
    )
    ingest_fn()


def build_hr_assistant(checkpointer=None):
    """
    Build and return the HR Policy RAG agent.

    Connects to the existing local Qdrant collection and initializes
    the Groq chat model and search tool.

    Args:
        checkpointer: Optional LangGraph checkpointer.
            Defaults to InMemorySaver.
            Pass False to disable the checkpointer, for example
            when running through LangGraph Studio.

    Returns:
        A compiled LangGraph agent.
    """
    from hr_assistant.ingestion import ingest_hr_policies

    _bootstrap_collection(
        config.QDRANT_COLLECTION_NAME,
        ingest_hr_policies,
    )

    if checkpointer is None:
        checkpointer = InMemorySaver()
    elif checkpointer is False:
        checkpointer = None

    vector_store = load_vector_store(config.QDRANT_COLLECTION_NAME)
    search_tool = create_search_tool(vector_store)
    llm = get_llm()

    return create_hr_agent(
        llm,
        [search_tool],
        checkpointer=checkpointer,
    )


def ask(
    agent,
    question: str,
    thread_id: str = "default-session",
) -> str:
    """
    Submit a question to the HR agent and return its final answer.

    Reusing the same thread_id preserves conversation context when
    a checkpointer is configured. A different thread_id starts a
    separate conversation.

    Args:
        agent: Compiled LangGraph agent.
        question: User's HR policy question.
        thread_id: Identifier for the conversation session.

    Returns:
        The final assistant response as plain text.
    """
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        },
        config={
            "configurable": {
                "thread_id": thread_id,
            }
        },
    )

    return response["messages"][-1].text
