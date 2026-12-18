
"""
10 · reranker — locally re-rank retrieved candidates with a cross-encoder.

The model evaluates each query-document pair together and assigns a
relevance score. Model inference runs locally on the CPU after the
initial Hugging Face model download.
"""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from hr_assistant import config


RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker_model() -> CrossEncoder:
    """
    Load and cache the local cross-encoder model.

    Returns:
        CrossEncoder: A locally running cross-encoder model.
    """
    return CrossEncoder(
        RERANKER_MODEL_NAME,
        device=getattr(config, "EMBEDDING_DEVICE", "cpu"),
    )


def rerank(
    query: str,
    candidates: list,
    top_n: int = config.TOP_K_RESULTS,
) -> list:
    """
    Re-rank retrieved document candidates using local cross-encoder scores.

    Args:
        query: User's search question.
        candidates: Retrieved LangChain Documents.
        top_n: Maximum number of ranked documents to return.

    Returns:
        list: The highest-scoring candidate Documents, best first.
    """
    if not candidates or top_n <= 0:
        return []

    if not query or not query.strip():
        raise ValueError("The reranking query cannot be empty.")

    model = get_reranker_model()

    query_document_pairs = [
        (query, candidate.page_content)
        for candidate in candidates
    ]

    scores = model.predict(
        query_document_pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    ranked_candidates = sorted(
        zip(scores, candidates),
        key=lambda item: float(item[0]),
        reverse=True,
    )

    return [
        candidate
        for _, candidate in ranked_candidates[:top_n]
    ]
