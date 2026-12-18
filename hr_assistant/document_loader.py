
"""
04 · document_loader — load raw and processed documents from local storage.

Two readers:
    load_documents_from_local()
        Reads raw .txt HR policies from data/hr_policies/.

    load_processed_documents_from_local()
        Reads processed JSON records from data/processed/.

Binary formats (.pdf, .docx, .pptx) are parsed in processor.py.
This module only loads text that has already been extracted.

Each document is returned as a LangChain Document containing:
    page_content: document text.
    metadata: source, policy_category, and local_path.
"""

import json
from pathlib import Path

from langchain_core.documents import Document

from hr_assistant import config


def extract_policy_category(text: str) -> str:
    """Extract a policy category from the first five lines of document text.

    Supports both 'Policy Category: X' and 'Category: X' formats.

    Returns:
        The extracted category, or 'Unknown' if no category is found.
    """
    for line in text.splitlines()[:5]:
        stripped = line.strip().lower()

        if stripped.startswith("policy category:"):
            return line.split(":", 1)[1].strip()

        if stripped.startswith("category:"):
            return line.split(":", 1)[1].strip()

    return "Unknown"


def load_documents_from_local() -> list[Document]:
    """Load raw HR policy text files from the local HR policies directory.

    Recursively reads .txt files from config.HR_POLICIES_DIR.

    Returns:
        A list of LangChain Documents with source, policy_category,
        and local_path metadata.
    """
    policies_dir = Path(config.HR_POLICIES_DIR)

    if not policies_dir.exists():
        raise FileNotFoundError(
            f"HR policies directory does not exist: {policies_dir}"
        )

    documents = []

    for file_path in sorted(policies_dir.rglob("*.txt")):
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


def load_processed_documents_from_local(
    directories: tuple[Path, ...] | None = None,
) -> list[Document]:
    """Load previously processed JSON records from local directories.

    Each JSON file is expected to contain:
        text: extracted document text.
        source: original document filename.
        policy_category: document category.

    The optional raw_local_path field stores the original local file path.

    Args:
        directories: Directories containing processed JSON files.
            Defaults to the processed HR and noise directories.

    Returns:
        A list of LangChain Documents with source, policy_category,
        and local_path metadata.
    """
    if directories is None:
        directories = (
            config.PROCESSED_HR_DIR,
            config.PROCESSED_NOISE_DIR,
        )

    documents = []

    for directory in directories:
        directory = Path(directory)

        if not directory.exists():
            continue

        for file_path in sorted(directory.rglob("*.json")):
            with file_path.open("r", encoding="utf-8") as file:
                record = json.load(file)

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in processed file: {file_path}"
                )

            required_fields = ("text", "source", "policy_category")
            missing_fields = [
                field for field in required_fields if field not in record
            ]

            if missing_fields:
                raise ValueError(
                    f"Missing fields {missing_fields} in {file_path}"
                )

            text = record["text"]

            if not isinstance(text, str):
                raise ValueError(
                    f"'text' must be a string in processed file: {file_path}"
                )

            if not text.strip():
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": record["source"],
                        "policy_category": record["policy_category"],
                        "local_path": record.get(
                            "raw_local_path",
                            record.get("raw_path", str(file_path.resolve())),
                        ),
                    },
                )
            )

    return documents
