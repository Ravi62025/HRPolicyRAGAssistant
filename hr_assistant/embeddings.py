"""
07 · embeddings — convert text into numerical vectors using
a locally running Hugging Face Sentence Transformers model.

The model is downloaded once and then runs locally on the CPU.
No external embedding API or API key is required.
"""

from langchain_huggingface import HuggingFaceEmbeddings

from hr_assistant import config


def get_embeddings_model():
    """
    Initialize and return the local Hugging Face embedding model.

    Uses the model configured in config.EMBEDDING_MODEL_NAME.

    The model runs on the CPU and normalizes generated embeddings.

    Returns:
        HuggingFaceEmbeddings: A LangChain-compatible local embedding model.
    """
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )