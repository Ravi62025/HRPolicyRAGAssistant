
"""
Search tools for the HR Policy RAG Assistant.

Combines Qdrant retrieval and CrossEncoder reranking into a single
tool that the LangGraph agent can use to find relevant HR policies.
"""

from langchain.tools import tool

from hr_assistant import config
from hr_assistant.reranker import rerank
from hr_assistant.vector_store import get_retriever


def create_search_tool(vector_store):
    """
    Create an HR policy search tool using retrieval and reranking.

    The retriever is initialized once and reused for subsequent
    tool calls.

    Args:
        vector_store: Initialized local Qdrant vector store.

    Returns:
        A LangChain tool that searches and reranks HR policy documents.
    """
    retriever = get_retriever(
        vector_store,
        k=config.RERANK_CANDIDATE_K,
    )

    @tool
    def search_hr_policy(question: str) -> str:
        """
        Search the official HR policy documents for relevant information.

        Use this tool whenever answering questions about company HR
        policies, including annual leave, sick leave, work from home,
        probation, notice periods, reimbursements, code of conduct,
        holidays, maternity or paternity leave, travel expenses,
        and employee exit procedures.

        Always use retrieved policy content as the factual basis
        for the answer. Do not invent policy details or citations.
        """
        candidates = retriever.invoke(question)

        if not candidates:
            return (
                "No relevant HR policy documents were found for this "
                "question. Do not invent an answer."
            )

        top_chunks = rerank(
            question,
            candidates,
            top_n=config.TOP_K_RESULTS,
        )

        if not top_chunks:
            return (
                "No sufficiently relevant HR policy passages were found. "
                "Do not invent an answer."
            )

        results = []

        for index, chunk in enumerate(top_chunks, start=1):
            metadata = chunk.metadata or {}

            source = metadata.get("source", "Unknown source")
            category = metadata.get("policy_category", "Uncategorized")
            chunk_id = metadata.get("chunk_id", "Not available")

            results.append(
                f"[Result {index}]\n"
                f"[Source: {source}]\n"
                f"[Category: {category}]\n"
                f"[Chunk ID: {chunk_id}]\n"
                f"{chunk.page_content}"
            )

        return "\n\n".join(results)

    return search_hr_policy
