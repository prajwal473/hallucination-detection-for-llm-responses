"""Unit tests for evidence retrieval, chunking, fake embedder, Wikipedia extracts, and caching."""

from typing import Any, Dict, List
import numpy as np
import pytest

from src.config import RetrievalConfig
from src.models import Claim, Evidence
from src.retrieval.factory import get_retriever
from src.retrieval.faiss_retriever import FAISSRetriever, chunk_text_by_words
from src.retrieval.web_retriever import WebRetriever


class FakeEmbedder:
    """Deterministic keyword-overlap embedder for offline unit tests."""

    def __init__(self, vocab: List[str] = None) -> None:
        self.vocab = vocab or [
            "paris", "france", "capital", "berlin", "germany", "tokyo", "japan"
        ]

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            words = set(text.lower().replace(".", "").replace(",", "").split())
            vec = [1.0 if w in words else 0.0 for w in self.vocab]
            if sum(vec) == 0:
                vec = [0.01] * len(self.vocab)
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


class NegativeCosineEmbedder:
    """Embedder designed to produce negative cosine similarity scores."""

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for t in texts:
            # Alternate positive and negative vectors
            if "positive" in t.lower():
                vectors.append([1.0, 0.0, 0.0])
            else:
                vectors.append([-1.0, 0.0, 0.0])
        return np.array(vectors, dtype=np.float32)


def test_negative_similarity_scores_allowed():
    embedder = NegativeCosineEmbedder()
    retriever = FAISSRetriever(
        embedder=embedder,
        top_k=2,
        force_numpy=True,
    )
    retriever.index_context("Negative context document.")

    claim = Claim(claim_id="c0", text="positive claim", start_char=0, end_char=14)
    evidence = retriever.retrieve(claim)

    assert len(evidence) == 1
    # Evidence score must allow negative cosine similarities
    assert evidence[0].score < 0.0
    assert isinstance(evidence[0], Evidence)


def test_chunking_boundaries_and_overlap():
    sentences = [
        "First sentence has five words.",
        "Second sentence has five words.",
        "Third sentence has five words.",
        "Fourth sentence has five words.",
    ]
    doc = " ".join(sentences)
    chunks = chunk_text_by_words(doc, chunk_size=10, chunk_overlap=5)

    assert len(chunks) >= 2
    assert "First sentence" in chunks[0]
    assert "Second sentence" in chunks[0]
    assert "Second sentence" in chunks[1]


def test_ranking_with_fake_embedder():
    context = (
        "Paris is the capital and largest city of France. "
        "Berlin is the capital and largest city of Germany. "
        "Tokyo is the bustling capital of Japan."
    )
    retriever = FAISSRetriever(
        embedder=FakeEmbedder(),
        top_k=2,
        chunk_size=12,
        chunk_overlap=0,
        force_numpy=True,
    )
    retriever.index_context(context)

    claim = Claim(
        claim_id="c0",
        text="Paris is in France.",
        start_char=0,
        end_char=18,
    )
    evidence = retriever.retrieve(claim)

    assert len(evidence) == 2
    assert "Paris" in evidence[0].text
    assert "France" in evidence[0].text
    assert evidence[0].score >= evidence[1].score


def test_top_k_greater_than_number_of_chunks():
    context = "Single short sentence in context."
    retriever = FAISSRetriever(
        embedder=FakeEmbedder(),
        top_k=10,
        force_numpy=True,
    )
    retriever.index_context(context)

    claim = Claim(claim_id="c0", text="Short claim.", start_char=0, end_char=12)
    evidence = retriever.retrieve(claim)

    assert len(evidence) == 1
    assert "Single short sentence" in evidence[0].text


def test_empty_context():
    retriever = FAISSRetriever(embedder=FakeEmbedder(), force_numpy=True)
    retriever.index_context("")

    claim = Claim(claim_id="c0", text="Any claim.", start_char=0, end_char=10)
    assert retriever.retrieve(claim) == []


def test_numpy_fallback_path():
    context = "The quick brown fox jumps over the lazy dog."
    retriever = FAISSRetriever(
        embedder=FakeEmbedder(),
        top_k=1,
        force_numpy=True,
    )
    retriever.index_context(context)
    assert retriever._faiss_index is None
    assert retriever.embeddings is not None

    claim = Claim(claim_id="c0", text="brown fox", start_char=0, end_char=9)
    results = retriever.retrieve(claim)
    assert len(results) == 1
    assert "brown fox" in results[0].text


def test_faiss_index_if_installed():
    import subprocess
    import sys

    code = (
        "import faiss\n"
        "from src.retrieval.faiss_retriever import FAISSRetriever\n"
        "from tests.test_retrieval import FakeEmbedder\n"
        "from src.models import Claim\n"
        "r = FAISSRetriever(embedder=FakeEmbedder(), top_k=1, force_numpy=False)\n"
        "r.index_context('Testing real FAISS index flat IP.')\n"
        "assert r._faiss_index is not None\n"
        "res = r.retrieve(Claim(claim_id='c0', text='Testing FAISS', start_char=0, end_char=13))\n"
        "assert len(res) == 1\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as e:
        pytest.fail(f"Subprocess probe failed to run: {e}")

    if proc.returncode != 0:
        if "ImportError" in proc.stderr or "ModuleNotFoundError" in proc.stderr or "DLL load failed" in proc.stderr:
            pytest.skip(f"FAISS is not importable at all: {proc.stderr.strip()}")
        pytest.fail(
            f"FAISS subprocess probe failed with exit code {proc.returncode}. "
            f"Stderr: {proc.stderr.strip()}"
        )


class FakeHttpSession:
    """Mock requests session for Wikipedia testing."""

    def __init__(self, search_results: List[Dict[str, Any]], extracts: Dict[str, str]) -> None:
        self.search_results = search_results
        self.extracts = extracts

    def get(self, url: str, params: Dict[str, Any], **kwargs):
        class FakeResponse:
            def __init__(self, data: Any):
                self._data = data

            def raise_for_status(self):
                pass

            def json(self):
                return self._data

        if "list" in params and params["list"] == "search":
            return FakeResponse({"query": {"search": self.search_results}})
        elif "prop" in params and params["prop"] == "extracts":
            pages = {}
            for idx, title in enumerate(self.extracts.keys()):
                pages[str(idx)] = {"title": title, "extract": self.extracts[title]}
            return FakeResponse({"query": {"pages": pages}})

        return FakeResponse({})


def test_wikipedia_intro_extracts_path(tmp_path):
    search_items = [{"title": "Marie Curie"}, {"title": "Pierre Curie"}]
    extracts = {
        "Marie Curie": "Marie Curie was a Polish-French physicist who pioneered radioactivity research.",
        "Pierre Curie": "Pierre Curie was a French physicist.",
    }
    fake_session = FakeHttpSession(search_items, extracts)

    retriever = WebRetriever(
        top_k=2,
        cache_dir=str(tmp_path / "wiki_cache"),
        http_session=fake_session,
    )

    claim = Claim(claim_id="c0", text="Marie Curie Nobel", start_char=0, end_char=17)
    evidence = retriever.retrieve(claim)

    assert len(evidence) == 2
    assert "radioactivity research" in evidence[0].text
    assert evidence[0].source == "wikipedia: Marie Curie"


def test_web_retriever_ddg_fallback_on_empty_wikipedia(tmp_path):
    # Empty Wikipedia search items
    fake_session = FakeHttpSession([], {})

    retriever = WebRetriever(
        top_k=2,
        cache_dir=str(tmp_path / "empty_wiki_cache"),
        http_session=fake_session,
    )
    # Mock DDG internal search
    retriever._search_duckduckgo = lambda query, limit: [
        Evidence(text="Obscure entity: DDG fallback snippet", source="ddg: fallback", score=0.85)
    ]

    claim = Claim(claim_id="c0", text="Obscure entity", start_char=0, end_char=14)
    evidence = retriever.retrieve(claim)

    assert len(evidence) == 1
    assert "DDG fallback" in evidence[0].text


def test_web_retriever_failure_is_not_cached(tmp_path):
    class FailingSession:
        def get(self, *args, **kwargs):
            raise requests.exceptions.Timeout("Connection timed out")

    cache_dir = tmp_path / "fail_cache"
    retriever = WebRetriever(
        top_k=2,
        cache_dir=str(cache_dir),
        http_session=FailingSession(),
    )
    # Ensure DDG also returns empty
    retriever._search_duckduckgo = lambda q, l: []

    claim = Claim(claim_id="c0", text="Timeout query", start_char=0, end_char=13)
    res = retriever.retrieve(claim)
    assert res == []

    # Disk cache should NOT contain any file for this failed query
    assert len(list(cache_dir.glob("*.json"))) == 0
    # In-memory cache should also not store empty results
    assert len(retriever._memory_cache) == 0


def test_factory_selection_logic(tmp_path):
    cfg = RetrievalConfig(allow_web_fallback=True, web_max_results=5)

    # 1. When context is given -> FAISSRetriever (pass fake embedder and force_numpy to prevent loading heavy models)
    r1 = get_retriever(cfg, context="Some rich document.", embedder=FakeEmbedder(), force_numpy=True)
    assert isinstance(r1, FAISSRetriever)
    assert len(r1.chunks) >= 1

    # 2. When no context and allow_web_fallback=True -> WebRetriever with web_max_results & tmp_path
    r2 = get_retriever(cfg, context=None, cache_dir=str(tmp_path / "web_cache"))
    assert isinstance(r2, WebRetriever)
    assert r2.top_k == 5

    # 3. When no context and allow_web_fallback=False -> NullRetriever
    cfg_no_web = RetrievalConfig(allow_web_fallback=False)
    r3 = get_retriever(cfg_no_web, context="")
    assert r3.__class__.__name__ == "NullRetriever"
    claim = Claim(claim_id="c0", text="Claim", start_char=0, end_char=5)
    assert r3.retrieve(claim) == []


def test_sentence_transformers_embedder_caches_model_across_instances():
    """Verify SentenceTransformersEmbedder caches the model across instances to avoid memory exhaustion."""
    from unittest.mock import MagicMock, patch
    from src.retrieval.faiss_retriever import SentenceTransformersEmbedder

    SentenceTransformersEmbedder.clear_cache()
    mock_model = MagicMock()

    with patch("sentence_transformers.SentenceTransformer", return_value=mock_model) as mock_st:
        emb1 = SentenceTransformersEmbedder(model_name="test-model")
        _ = emb1._get_model()

        emb2 = SentenceTransformersEmbedder(model_name="test-model")
        _ = emb2._get_model()

        # Should only have called SentenceTransformer once
        assert mock_st.call_count == 1
        assert emb1._get_model() is emb2._get_model()

    SentenceTransformersEmbedder.clear_cache()


def test_web_retriever_builds_query_from_cleaned_claim(tmp_path):
    """Verify WebRetriever strips emojis and bullets when constructing search query."""
    received_query = None

    def fake_search(query: str, limit: int):
        nonlocal received_query
        received_query = query
        return [{"text": "Sample text", "source": "test", "score": 0.9}]

    retriever = WebRetriever(
        custom_search_fn=fake_search,
        cache_dir=str(tmp_path / "web_cache"),
        relevance_threshold=0.8,
    )
    claim = Claim(
        claim_id="c0",
        text="• 🚀 India's Mangalyaan was launched on 5 November 2013.",
        start_char=0,
        end_char=55,
    )
    evidence = retriever.retrieve(claim)

    assert received_query == "India's Mangalyaan was launched on 5 November 2013."
    assert len(evidence) == 1
    assert evidence[0].text == "Sample text"


def test_web_retriever_abstains_when_best_snippet_below_threshold(tmp_path):
    """Verify WebRetriever returns zero evidence (abstains) if best snippet score < relevance_threshold."""
    # Case A: Best snippet is 0.75 < 0.80 -> abstains
    def low_score_search(query: str, limit: int):
        return [
            {"text": "Low score snippet 1", "source": "test1", "score": 0.75},
            {"text": "Low score snippet 2", "source": "test2", "score": 0.60},
        ]

    retriever_low = WebRetriever(
        custom_search_fn=low_score_search,
        cache_dir=str(tmp_path / "web_cache_low"),
        relevance_threshold=0.8,
    )
    claim = Claim(claim_id="c0", text="Mangalyaan launch date", start_char=0, end_char=22)
    ev_low = retriever_low.retrieve(claim)
    assert ev_low == []

    # Case B: Best snippet is 0.85 >= 0.80 -> returns evidence
    def high_score_search(query: str, limit: int):
        return [
            {"text": "High score snippet", "source": "test1", "score": 0.85},
            {"text": "Lower score snippet", "source": "test2", "score": 0.70},
        ]

    retriever_high = WebRetriever(
        custom_search_fn=high_score_search,
        cache_dir=str(tmp_path / "web_cache_high"),
        relevance_threshold=0.8,
    )
    ev_high = retriever_high.retrieve(claim)
    assert len(ev_high) == 1
    assert ev_high[0].score == 0.85


def test_web_retriever_query_includes_main_subject_from_question(tmp_path):
    """Verify WebRetriever prepends main entity from question if claim is a fragment."""
    received_queries = []

    def mock_search(query: str, limit: int):
        received_queries.append(query)
        return [{"text": "Snippet", "source": "test", "score": 0.9}]

    retriever = WebRetriever(
        custom_search_fn=mock_search,
        cache_dir=str(tmp_path / "cache_subj"),
        relevance_threshold=0.8,
    )

    claim = Claim(
        claim_id="c0",
        text="Launch: 5 November 2013",
        decontextualized_text="Mangalyaan launch: 5 November 2013",
        start_char=0,
        end_char=23,
    )
    retriever.retrieve(claim, question="when did the mangalayana happened?")

    assert len(received_queries) == 1
    # Query must contain the main entity from the question/decontextualized text
    assert "Mangalyaan" in received_queries[0]


def test_content_relevance_drops_irrelevant_snippets_and_abstains():
    """Verify content-based relevance drops irrelevant snippets (e.g. November 5, Voyager 2)."""
    retriever = WebRetriever(relevance_threshold=0.8)

    # Claim about Mangalyaan mission ending
    claim = Claim(
        claim_id="c4",
        text="Mission ended: September 2022, after losing communication with the spacecraft.",
        decontextualized_text="Mangalyaan Mission ended: September 2022, after losing communication with the spacecraft.",
        start_char=0,
        end_char=80,
    )

    # Completely irrelevant snippets from real run (Voyager 2, Voyager 1, Artemis I)
    irrelevant_snippets = [
        Evidence(
            text="Voyager 2: Voyager 2 is a space probe launched by NASA on August 20, 1977, as a part of the Voyager program.",
            source="wikipedia: Voyager 2",
            score=1.0,
        ),
        Evidence(
            text="Voyager 1: Voyager 1 is a space probe launched by NASA on September 5, 1977, as part of the Voyager program.",
            source="wikipedia: Voyager 1",
            score=1.0,
        ),
        Evidence(
            text="Artemis I: Artemis I (November 16 – December 11, 2022), formerly Exploration Mission-1, was an uncrewed Moon-orbiting mission.",
            source="wikipedia: Artemis I",
            score=1.0,
        ),
    ]

    filtered = retriever._score_and_filter_evidence(claim, irrelevant_snippets)
    # Must drop all irrelevant snippets and abstain (zero evidence)
    assert filtered == []



