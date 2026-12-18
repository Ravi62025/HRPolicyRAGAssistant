
"""
05 · processor — parse local binary documents into plain-text JSON records.

Local processing workflow:

    data/hr_policies/file.pdf
        --parse-->
    data/processed/hr_policies/file.json

    data/noise/file.docx
        --parse-->
    data/processed/noise/file.json

Supported formats:
    PDF, DOCX, PPTX

TXT files are not processed here because document_loader.py
loads them directly.

Processing happens during ingestion so binary documents do not
need to be parsed again every time the vector store is rebuilt.
"""

import io
import json
import logging
from pathlib import Path

from docx import Document as DocxReader
from pptx import Presentation
from pypdf import PdfReader

from hr_assistant import config
from hr_assistant.document_loader import extract_policy_category


logger = logging.getLogger(__name__)


# Map local raw directories to their corresponding processed directories.
_RAW_TO_PROCESSED = {
    Path(config.HR_POLICIES_DIR): Path(config.PROCESSED_HR_DIR),
    Path(config.NOISE_DIR): Path(config.PROCESSED_NOISE_DIR),
}


def _parse_pdf(raw_bytes: bytes) -> str:
    """Extract text from all pages of a PDF document."""
    reader = PdfReader(io.BytesIO(raw_bytes))

    return "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )


def _parse_docx(raw_bytes: bytes) -> str:
    """Extract paragraph text from a DOCX document."""
    doc = DocxReader(io.BytesIO(raw_bytes))

    return "\n".join(
        paragraph.text
        for paragraph in doc.paragraphs
    )


def _parse_pptx(raw_bytes: bytes) -> str:
    """Extract slide titles and text from a PowerPoint presentation."""
    presentation = Presentation(io.BytesIO(raw_bytes))

    lines = []

    for slide in presentation.slides:
        title = slide.shapes.title

        if title is not None:
            lines.append(title.text)

        for shape in slide.shapes:
            if shape.has_text_frame and shape != title:
                lines.append(shape.text_frame.text)

    return "\n".join(lines)


_PARSERS = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".pptx": _parse_pptx,
}


def parse_file(file_path: str | Path) -> str:
    """Read a local binary document and extract its plain text.

    Args:
        file_path: Path to a PDF, DOCX, or PPTX file.

    Returns:
        Extracted document text.

    Raises:
        ValueError: If the file format is not supported.
    """
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    parser = _PARSERS.get(extension)

    if parser is None:
        raise ValueError(
            f"No parser registered for file extension "
            f"{extension!r} ({file_path})"
        )

    raw_bytes = file_path.read_bytes()

    return parser(raw_bytes)


def process_raw_to_json() -> int:
    """Parse local PDF, DOCX, and PPTX documents into JSON records.

    Processes files from the HR policies and noise directories.
    The processed directory structure mirrors the original directory
    structure to avoid filename collisions.

    Each JSON record contains:
        source: Original filename.
        policy_category: Extracted document category.
        text: Extracted plain text.
        raw_local_path: Absolute path to the original document.

    Existing JSON records are overwritten when the corresponding
    source document is processed again.

    Returns:
        Number of JSON records successfully written.
    """
    count = 0

    for raw_directory, processed_directory in _RAW_TO_PROCESSED.items():

        if not raw_directory.exists():
            logger.warning(
                "Raw directory does not exist: %s",
                raw_directory,
            )
            continue

        for file_path in sorted(raw_directory.rglob("*")):

            if not file_path.is_file():
                continue

            extension = file_path.suffix.lower()

            # TXT files are loaded directly by document_loader.py.
            if extension not in _PARSERS:
                continue

            text = parse_file(file_path)

            if not text.strip():
                logger.warning(
                    "No text extracted from: %s",
                    file_path,
                )
                continue

            relative_path = file_path.relative_to(raw_directory)

            processed_file = (
                processed_directory / relative_path
            ).with_suffix(".json")

            processed_file.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            record = {
                "source": file_path.name,
                "policy_category": extract_policy_category(text),
                "text": text,
                "raw_local_path": str(file_path.resolve()),
            }

            with processed_file.open("w", encoding="utf-8") as file:
                json.dump(
                    record,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            logger.info(
                "  %s  ->  %s",
                file_path,
                processed_file,
            )

            count += 1

    logger.info("Processed %d binary documents.", count)

    return count
