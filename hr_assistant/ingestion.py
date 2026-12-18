
"""
09 · ingestion — load local documents into persistent Qdrant collections.

Orchestrates:
    04 · document_loader
    05 · processor
    06 · splitter
    07 · embeddings
    08 · vector_store

Two collections are maintained:

    hr_policies
        HR text documents + processed HR binary documents.

    hr_policies_noisy_demo
        HR documents + noise documents, including text and binary formats.

All documents, embeddings, and vector data are stored locally.
No GCS uploads or cloud credentials are required.
"""

import logging
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import QdrantClient

from hr_assistant import config
from hr_assistant.document_loader import (
    extract_policy_category,
    load_processed_documents_from_local,
)
from hr_assistant.processor import process_raw_to_json
from hr_assistant.splitter import split_into_chunks
from hr_assistant.vector_store import build_vector_store, collection_exists


logger = logging.getLogger(__name__)

_BINARY_EXTENSIONS = {".pdf", ".docx", ".pptx"}


def _load_text_documents(directory: Path) -> list[Document]:
    """Load all raw TXT documents recursively from a local directory.

    Args:
        directory: Directory containing TXT documents.

    Returns:
        LangChain Documents with source, category, and local path metadata.
    """
    directory = Path(directory)

    if not directory.exists():
        logger.warning("Document directory does not exist: %s", directory)
        return []

    documents = []

    for file_path in sorted(directory.rglob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        if not text.strip():
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "policy_category": extract_policy_category(text),
                    "local_path": str(file_path.resolve()),
                },
            )
        )

    return documents


def _has_binary_documents(directories: tuple[Path, ...]) -> bool:
    """Check whether any supported binary documents exist in the directories."""
    return any(
        file.is_file() and file.suffix.lower() in _BINARY_EXTENSIONS
        for directory in directories
        if directory.exists()
        for file in directory.rglob("*")
    )


def _has_processed_json(directories: tuple[Path, ...]) -> bool:
    """Check whether at least one processed JSON file exists."""
    return any(
        file.is_file()
        for directory in directories
        if directory.exists()
        for file in directory.rglob("*.json")
    )


def _ensure_processed_documents(
    directories: tuple[Path, ...],
    force: bool = False,
) -> None:
    """Ensure binary documents have been converted into local JSON records.

    Processing is skipped when processed JSON records already exist,
    unless force=True.

    The processor handles both HR and noise binary documents.
    """
    if not _has_binary_documents(directories):
        return

    if force or not _has_processed_json(directories):
        logger.info("Parsing local PDF, DOCX, and PPTX documents...")
        count = process_raw_to_json()
        logger.info("Processed %d binary document(s).", count)


def _delete_collection(collection_name: str) -> None:
    """Delete an existing local Qdrant collection before rebuilding it."""
    client = QdrantClient(path=str(config.QDRANT_PATH))

    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
            logger.info("Deleted existing collection '%s'.", collection_name)
    finally:
        client.close()


def ingest_hr_policies(force: bool = False) -> None:
    """Build the clean HR-only collection from local HR documents."""
    name = config.QDRANT_COLLECTION_NAME

    if collection_exists(name) and not force:
        logger.info(
            "Collection '%s' already populated — skipping "
            "(use --force to rebuild).",
            name,
        )
        return

    processed_directories = (Path(config.PROCESSED_HR_DIR),)

    _ensure_processed_documents(
        directories=(
            Path(config.HR_POLICIES_DIR),
            Path(config.NOISE_DIR),
        ),
        force=force,
    )

    documents = _load_text_documents(Path(config.HR_POLICIES_DIR))

    documents.extend(
        load_processed_documents_from_local(
            directories=processed_directories,
        )
    )

    if not documents:
        raise RuntimeError(
            "No HR documents found. Check data/hr_policies/ "
            "and data/processed/hr_policies/."
        )

    if force:
        _delete_collection(name)

    chunks = split_into_chunks(documents)

    build_vector_store(
        chunks,
        hybrid=True,
        collection_name=name,
    )

    logger.info(
        "Ingested %d HR document(s) -> %d chunk(s) into '%s'.",
        len(documents),
        len(chunks),
        name,
    )


def ingest_noisy_corpus(force: bool = False) -> None:
    """Build the mixed HR + noise collection for retrieval evaluation."""
    name = config.QDRANT_NOISY_COLLECTION_NAME

    if collection_exists(name) and not force:
        logger.info(
            "Collection '%s' already populated — skipping "
            "(use --force to rebuild).",
            name,
        )
        return

    processed_directories = (
        Path(config.PROCESSED_HR_DIR),
        Path(config.PROCESSED_NOISE_DIR),
    )

    _ensure_processed_documents(
        directories=(
            Path(config.HR_POLICIES_DIR),
            Path(config.NOISE_DIR),
        ),
        force=force,
    )

    # Include raw HR and noise TXT documents.
    documents = _load_text_documents(Path(config.HR_POLICIES_DIR))
    documents.extend(_load_text_documents(Path(config.NOISE_DIR)))

    # Include processed HR and noise binary documents.
    documents.extend(
        load_processed_documents_from_local(
            directories=processed_directories,
        )
    )

    if not documents:
        raise RuntimeError(
            "No documents found for the noisy collection. "
            "Check data/hr_policies/, data/noise/, and data/processed/."
        )

    if force:
        _delete_collection(name)

    chunks = split_into_chunks(documents)

    build_vector_store(
        chunks,
        hybrid=True,
        collection_name=name,
    )

    logger.info(
        "Ingested %d document(s) (HR + noise) -> %d chunk(s) into '%s'.",
        len(documents),
        len(chunks),
        name,
    )


def run_ingestion(
    force: bool = False,
    hr: bool = True,
    noisy: bool = True,
) -> None:
    """Run the requested local ingestion pipelines.

    Args:
        force: Rebuild selected collections from local source documents.
        hr: Whether to ingest the clean HR collection.
        noisy: Whether to ingest the mixed HR + noise collection.
    """
    if not hr and not noisy:
        logger.warning("No ingestion target selected.")
        return

    if hr:
        ingest_hr_policies(force=force)

    if noisy:
        ingest_noisy_corpus(force=force)
