"""Retriever factory selecting FAISSRetriever, WebRetriever, or NullRetriever."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional
from src.config import AppConfig, RetrievalConfig
from src.retrieval.base import BaseRetriever, EmbedderProtocol, NullRetriever
from src.retrieval.faiss_retriever import FAISSRetriever, SentenceTransformersEmbedder
from src.retrieval.web_retriever import WebRetriever


def get_retriever(
    config: Optional[AppConfig | RetrievalConfig] = None,
    context: Optional[str] = None,
    embedder: Optional[EmbedderProtocol] = None,
    custom_search_fn: Optional[Callable[[str, int], List[Dict[str, str]]]] = None,
    force_numpy: bool = False,
    cache_dir: Optional[str] = None,
) -> BaseRetriever:
    """Instantiate and prepare the appropriate retriever based on context and configuration.

    Args:
        config: Application or retrieval configuration. Defaults to default RetrievalConfig if None.
        context: Optional source document context string.
        embedder: Optional custom or fake embedder.
        custom_search_fn: Optional custom search function for web retrieval testing.
        force_numpy: Force NumPy search instead of FAISS.
        cache_dir: Optional directory for caching web results.

    Returns:
        Configured BaseRetriever instance.
    """
    if config is None:
        retrieval_cfg = RetrievalConfig()
    elif isinstance(config, AppConfig):
        retrieval_cfg = config.retrieval
    else:
        retrieval_cfg = config

    # 1. If context is provided and non-empty, use FAISSRetriever
    if context and context.strip():
        resolved_embedder = embedder or SentenceTransformersEmbedder(
            model_name=retrieval_cfg.embedding_model
        )
        use_numpy = force_numpy or (getattr(retrieval_cfg, "backend", "faiss") == "numpy")
        retriever = FAISSRetriever(
            embedder=resolved_embedder,
            top_k=retrieval_cfg.top_k,
            chunk_size=retrieval_cfg.chunk_size,
            chunk_overlap=retrieval_cfg.chunk_overlap,
            force_numpy=use_numpy,
        )
        retriever.index_context(context)
        return retriever

    # 2. If no context but web fallback is allowed, use WebRetriever with web_max_results
    if retrieval_cfg.allow_web_fallback:
        web_cache = cache_dir if cache_dir is not None else ".cache/web_retrieval"
        web_timeout = getattr(retrieval_cfg, "web_timeout", 10.0)
        return WebRetriever(
            top_k=retrieval_cfg.web_max_results,
            timeout=web_timeout,
            custom_search_fn=custom_search_fn,
            cache_dir=web_cache,
            relevance_threshold=getattr(retrieval_cfg, "relevance_threshold", 0.8),
            embedder=embedder,
        )

    # 3. Otherwise, use NullRetriever
    return NullRetriever(top_k=retrieval_cfg.top_k)
