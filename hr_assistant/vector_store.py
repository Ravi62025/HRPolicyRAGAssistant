
"""
08 · vector_store — manage embeddings in a persistent local Qdrant database.

This module supports dense and hybrid retrieval using local embeddings
and a local Qdrant database. No Qdrant Cloud connection or API key is used.
"""
import atexit
import uuid

from langchain_qdrant import (
    FastEmbedSparse,
    QdrantVectorStore,
    RetrievalMode,
)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    PayloadSchemaType,
)

from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model


_ID_NAMESPACE = uuid.UUID("a17e1b62-54d2-4a6e-9e13-7a5e6d2f8c41")
_SPARSE_MODEL = "Qdrant/bm25"


def _qdrant_client() -> QdrantClient:
    """
    Create a client connected to the persistent local Qdrant database.

    Returns:
        QdrantClient: A client using the configured local storage path.
    """
    config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    return QdrantClient(path=str(config.QDRANT_PATH))


def collection_exists(collection_name: str) -> bool:
    """
    Check whether a local Qdrant collection exists and contains records.

    Args:
        collection_name: Name of the collection to check.

    Returns:
        bool: True if the collection exists and contains at least one point.
    """
    client = _qdrant_client()

    try:
        if not client.collection_exists(collection_name):
            return False

        return client.count(collection_name).count > 0
    finally:
        client.close()


def _stable_chunk_id(chunk) -> str:
    """
    Generate a deterministic UUID for a document chunk.

    The source and chunk content are used so the same chunk receives
    the same ID across repeated ingestion runs.

    Args:
        chunk: LangChain Document containing page content and metadata.

    Returns:
        str: Deterministic UUID string.
    """
    source = chunk.metadata.get("source", "unknown")
    unique_value = f"{source}::{chunk.page_content}"

    return str(uuid.uuid5(_ID_NAMESPACE, unique_value))


def load_vector_store(
    collection_name: str | None = None,
    hybrid: bool = True,
) -> QdrantVectorStore:
    """
    Load an existing local Qdrant collection.

    Args:
        collection_name: Collection to load. Defaults to the HR collection.
        hybrid: Whether to enable dense and sparse retrieval.

    Returns:
        QdrantVectorStore: Existing local vector store.

    Raises:
        RuntimeError: If the requested collection does not exist or is empty.
    """
    collection_name = (
        collection_name or config.QDRANT_COLLECTION_NAME
    )

    if not collection_exists(collection_name):
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' does not exist "
            "or contains no records. Run ingestion first."
        )

    kwargs = {
        "collection_name": collection_name,
        "embedding": get_embeddings_model(),
        "path": str(config.QDRANT_PATH),
    }

    if hybrid:
        kwargs["sparse_embedding"] = FastEmbedSparse(
            model_name=_SPARSE_MODEL
        )
        kwargs["retrieval_mode"] = RetrievalMode.HYBRID
    else:
        kwargs["retrieval_mode"] = RetrievalMode.DENSE

    vector_store = QdrantVectorStore.from_existing_collection(**kwargs)
    # Close the embedded Qdrant client cleanly when Python exits.
    atexit.register(vector_store.client.close)
    return vector_store


def build_vector_store(
    chunks: list,
    hybrid: bool = True,
    collection_name: str | None = None,
) -> QdrantVectorStore:
    """
    Create a local Qdrant collection and store document chunks.

    Args:
        chunks: LangChain Document chunks to store.
        hybrid: Whether to enable dense and sparse retrieval.
        collection_name: Target collection name. Defaults to the HR collection.

    Returns:
        QdrantVectorStore: The newly created vector store.

    Raises:
        ValueError: If no document chunks are provided.
    """
    if not chunks:
        raise ValueError("Cannot build a vector store from empty chunks.")

    collection_name = (
        collection_name or config.QDRANT_COLLECTION_NAME
    )

    config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    kwargs = {
        "documents": chunks,
        "embedding": get_embeddings_model(),
        "ids": [_stable_chunk_id(chunk) for chunk in chunks],
        "path": str(config.QDRANT_PATH),
        "collection_name": collection_name,
    }

    if hybrid:
        kwargs["sparse_embedding"] = FastEmbedSparse(
            model_name=_SPARSE_MODEL
        )
        kwargs["retrieval_mode"] = RetrievalMode.HYBRID
    else:
        kwargs["retrieval_mode"] = RetrievalMode.DENSE

    vector_store = QdrantVectorStore.from_documents(**kwargs)

    return vector_store


def get_retriever(
    vector_store: QdrantVectorStore,
    k: int = 5,
    filter_categories: list[str] | None = None,
):
    """
    Create a retriever with optional HR policy category filtering.

    Args:
        vector_store: Qdrant vector store to search.
        k: Maximum number of documents to retrieve.
        filter_categories: Optional policy categories to include.

    Returns:
        A LangChain retriever configured for the requested search.
    """
    search_kwargs = {"k": k}

    if filter_categories:
        search_kwargs["filter"] = Filter(
            must=[
                FieldCondition(
                    key="metadata.policy_category",
                    match=MatchAny(any=list(filter_categories)),
                )
            ]
        )

    return vector_store.as_retriever(
        search_kwargs=search_kwargs
    )
