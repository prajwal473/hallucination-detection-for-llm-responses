"""Evidence retrieval module."""

from src.retrieval.base import BaseRetriever, EmbedderProtocol, NullRetriever
from src.retrieval.factory import get_retriever
from src.retrieval.faiss_retriever import FAISSRetriever, chunk_text_by_words
from src.retrieval.web_retriever import WebRetriever

__all__ = [
    "BaseRetriever",
    "NullRetriever",
    "EmbedderProtocol",
    "FAISSRetriever",
    "WebRetriever",
    "chunk_text_by_words",
    "get_retriever",
]
