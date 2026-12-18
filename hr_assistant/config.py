
"""
01 · config — centralized configuration for the HR Policy RAG Assistant.

All application settings are defined here.
The project uses local document storage, local Hugging Face embeddings,
and a persistent local Qdrant database.

No cloud storage or cloud vector database credentials are required.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# Load environment variables from the project root.
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


# ---------------------------------------------------------------------
# LOCAL DOCUMENT STORAGE
# ---------------------------------------------------------------------

DATA_DIR = BASE_DIR / "data"

HR_POLICIES_DIR = DATA_DIR / "hr_policies"
NOISE_DIR = DATA_DIR / "noise"

# Optional directories for processed documents.
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_HR_DIR = PROCESSED_DIR / "hr_policies"
PROCESSED_NOISE_DIR = PROCESSED_DIR / "noise"


# ---------------------------------------------------------------------
# LOCAL VECTOR DATABASE
# ---------------------------------------------------------------------

VECTOR_STORE_TYPE = "qdrant"

QDRANT_PATH = BASE_DIR / "storage" / "qdrant"

QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "hr_policies",
)

QDRANT_NOISY_COLLECTION_NAME = os.getenv(
    "QDRANT_NOISY_COLLECTION_NAME",
    "hr_policies_noisy_demo",
)


# ---------------------------------------------------------------------
# LOCAL EMBEDDINGS
# ---------------------------------------------------------------------

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)

EMBEDDING_DEVICE = "cpu"


# ---------------------------------------------------------------------
# RETRIEVAL SETTINGS
# ---------------------------------------------------------------------

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))

TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))

RERANK_CANDIDATE_K = int(os.getenv("RERANK_CANDIDATE_K", "12"))


# ---------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
