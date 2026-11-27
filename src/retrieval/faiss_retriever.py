"""Vector-based evidence retrieval using FAISS or NumPy cosine similarity."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional
import numpy as np

from src.models import Claim, Evidence
from src.retrieval.base import BaseRetriever, EmbedderProtocol
from src.utils.text_utils import split_into_sentences

logger = logging.getLogger(__name__)


def chunk_text_by_words(
    text: str,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> List[str]:
    """Chunk text into sentence-aware blocks of approximately `chunk_size` words with `chunk_overlap`.

    Args:
        text: Input document context.
        chunk_size: Target maximum word count per chunk.
        chunk_overlap: Number of overlapping words between consecutive chunks.

    Returns:
        List of non-empty text chunks.
    """
    if not text or not text.strip():
        return []

    sentences = [s[0] for s in split_into_sentences(text)]
    if not sentences:
        # Fallback to simple paragraph or whitespace split if no sentence boundaries found
        sentences = [p.strip() for p in text.split("\n") if p.strip()]
        if not sentences:
            sentences = [text.strip()]

    chunks: List[str] = []
    current_sentences: List[str] = []
    current_word_count = 0

    for sent in sentences:
        words_in_sent = len(sent.split())
        if current_word_count + words_in_sent > chunk_size and current_sentences:
            # Emit current chunk
            chunk_str = " ".join(current_sentences).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Build overlap from trailing sentences
            overlap_sentences: List[str] = []
            overlap_word_count = 0
            for prev_sent in reversed(current_sentences):
                prev_words = len(prev_sent.split())
                if overlap_word_count + prev_words <= chunk_overlap:
                    overlap_sentences.insert(0, prev_sent)
                    overlap_word_count += prev_words
                else:
                    break

            current_sentences = overlap_sentences
            current_word_count = overlap_word_count

        current_sentences.append(sent)
        current_word_count += words_in_sent

    # Emit any remaining sentences
    if current_sentences:
        last_chunk = " ".join(current_sentences).strip()
        if last_chunk and (not chunks or chunks[-1] != last_chunk):
            chunks.append(last_chunk)

    return chunks


_EMBEDDER_CACHE: Dict[str, Any] = {}
_EMBEDDER_CACHE_LOCK = threading.Lock()


class SentenceTransformersEmbedder:
    """Lazy-loaded sentence-transformers embedder with process-level model caching."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            with _EMBEDDER_CACHE_LOCK:
                if self.model_name not in _EMBEDDER_CACHE:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as e:
                        raise ImportError(
                            "sentence-transformers is required for default embeddings. "
                            "Install with `pip install sentence-transformers`."
                        ) from e
                    _EMBEDDER_CACHE[self.model_name] = SentenceTransformer(self.model_name)
                self._model = _EMBEDDER_CACHE[self.model_name]
        return self._model

    @classmethod
    def clear_cache(cls) -> None:
        """Clear singleton embedder cache (useful for test isolation)."""
        with _EMBEDDER_CACHE_LOCK:
            _EMBEDDER_CACHE.clear()

    def encode(self, texts: List[str]) -> np.ndarray:
        model = self._get_model()
        embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embs.astype(np.float32)


class FAISSRetriever(BaseRetriever):
    """Dense retriever using FAISS IndexFlatIP (cosine similarity) with NumPy fallback."""

    def __init__(
        self,
        embedder: Optional[EmbedderProtocol] = None,
        top_k: int = 3,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        force_numpy: bool = False,
    ) -> None:
        super().__init__(top_k=top_k)
        self.embedder = embedder or SentenceTransformersEmbedder()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.force_numpy = force_numpy

        self.chunks: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self._faiss_index = None

    def index_context(self, context: str) -> None:
        """Chunk context text, compute embeddings, and build the index."""
        self.chunks = chunk_text_by_words(
            context,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        if not self.chunks:
            self.embeddings = None
            self._faiss_index = None
            return

        raw_embs = self.embedder.encode(self.chunks)
        # Normalize embeddings to unit length for cosine similarity
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        self.embeddings = raw_embs / norms

        if not self.force_numpy:
            try:
                import faiss
                dim = self.embeddings.shape[1]
                self._faiss_index = faiss.IndexFlatIP(dim)
                self._faiss_index.add(self.embeddings.astype(np.float32))
            except (ImportError, Exception) as e:
                logger.info("FAISS not available (%s); using NumPy cosine search.", e)
                self._faiss_index = None

    def retrieve(self, claim: Claim, question: str = "") -> List[Evidence]:
        """Retrieve top-k evidence chunks matching claim and question."""
        if not self.chunks or self.embeddings is None:
            return []

        query = f"{question} {claim.text}".strip() if question else claim.text.strip()
        raw_q_emb = self.embedder.encode([query])
        q_norm = np.linalg.norm(raw_q_emb, axis=1, keepdims=True)
        q_norm[q_norm == 0] = 1e-12
        q_emb = (raw_q_emb / q_norm).astype(np.float32)

        k = min(self.top_k, len(self.chunks))

        if self._faiss_index is not None:
            distances, indices = self._faiss_index.search(q_emb, k)
            top_indices = indices[0].tolist()
            top_scores = distances[0].tolist()
        else:
            # NumPy cosine similarity fallback
            scores = np.dot(self.embeddings, q_emb.T).flatten()
            ranked_idx = np.argsort(scores)[::-1][:k]
            top_indices = ranked_idx.tolist()
            top_scores = scores[ranked_idx].tolist()

        evidence_list: List[Evidence] = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores)):
            if 0 <= idx < len(self.chunks):
                evidence_list.append(
                    Evidence(
                        text=self.chunks[idx],
                        source=f"provided_context#chunk_{idx}",
                        score=float(score),
                    )
                )

        return evidence_list
