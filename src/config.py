"""Configuration settings for the RAG pipeline."""
import os

from dotenv import load_dotenv

load_dotenv()


class Config:
    """Global configuration class."""

    # Model Settings
    EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
    LLM_MODEL_NAME = "llama3-70b-8192"  # Available on Groq

    # Chunking Settings
    CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50

    # Database Settings
    CHROMA_PERSIST_DIR = "./chroma_db"
    COLLECTION_NAME = "rag_documents"

    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    # Categories for Query Classification
    QUERY_CATEGORIES = ["finance", "general", "technical", "other"]
