"""Web and Wikipedia evidence retriever with caching and resilience."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import requests

from src.models import Claim, Evidence
from src.retrieval.base import BaseRetriever
from src.utils.rate_limiter import with_retry
from src.utils.text_utils import (
    COMMON_STOPWORDS,
    clean_claim_text,
    compute_content_relevance,
    extract_entities,
    extract_main_subject,
    split_into_sentences,
    strip_emojis_and_bullets,
)

logger = logging.getLogger(__name__)


def get_ddgs_class():
    """Import DDGS, using `ddgs` package."""
    try:
        from ddgs import DDGS
        return DDGS
    except ImportError:
        pass
    try:
        from duckduckgo_search import DDGS
        return DDGS
    except ImportError:
        return None


class WebRetriever(BaseRetriever):
    """Retriever for open-domain evidence via Wikipedia intro extracts and DuckDuckGo."""

    def __init__(
        self,
        top_k: int = 3,
        timeout: float = 10.0,
        cache_dir: Optional[str] = ".cache/web_retrieval",
        custom_search_fn: Optional[Callable[[str, int], List[Dict[str, str]]]] = None,
        http_session: Optional[Any] = None,
        relevance_threshold: float = 0.8,
        embedder: Optional[Any] = None,
        recompute_scores: bool = False,
    ) -> None:
        super().__init__(top_k=top_k)
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.custom_search_fn = custom_search_fn
        self.http_session = http_session or requests.Session()
        self.relevance_threshold = relevance_threshold
        self._embedder = embedder
        self.recompute_scores = recompute_scores
        self._memory_cache: Dict[str, List[Evidence]] = {}
        self.article_cache_dir = Path(".cache/wikipedia_articles")
        self.article_cache_dir.mkdir(parents=True, exist_ok=True)

        # Wikipedia-first entity fact checking response state
        self._current_entity: Optional[str] = None
        self._response_sentences: List[Dict[str, Any]] = []
        self._response_embeddings_norm: Optional[np.ndarray] = None

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _find_cached_article(self, slug_or_title: str) -> Optional[Dict[str, Any]]:
        """Look for a cached full Wikipedia article JSON on disk in cache or test fixtures."""
        norm_slug = re.sub(r"[^\w\-]", "_", slug_or_title.strip().lower())
        search_dirs = [self.article_cache_dir, Path("tests/fixtures/wikipedia_articles")]
        for d in search_dirs:
            if not d.exists():
                continue
            cand = d / f"{norm_slug}.json"
            if cand.exists():
                try:
                    with open(cand, "r", encoding="utf-8") as fp:
                        return json.load(fp)
                except Exception:
                    pass
            for f in d.glob("*.json"):
                stem = f.stem.lower()
                if norm_slug in stem or stem in norm_slug:
                    try:
                        with open(f, "r", encoding="utf-8") as fp:
                            return json.load(fp)
                    except Exception:
                        pass
        return None

    @with_retry(max_retries=2, initial_delay=0.5, backoff_factor=1.5)
    def _fetch_full_wikipedia_article(self, title: str) -> Optional[Dict[str, Any]]:
        """Fetch full plain-text Wikipedia article by title, following redirects and caching."""
        cached = self._find_cached_article(title)
        if cached:
            return cached

        endpoint = "https://en.wikipedia.org/w/api.php"
        headers = {
            "User-Agent": "HallucinationDetector/1.0 (academic research; contact@hallucination-detect.local)"
        }
        fetch_params = {
            "action": "query",
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": 1,
            "titles": title,
            "redirects": 1,
            "format": "json",
        }
        try:
            resp = self.http_session.get(endpoint, params=fetch_params, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            if not pages:
                return None
            page = list(pages.values())[0]
            if "missing" in page:
                return None
            p_title = page.get("title", title)
            p_url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{p_title.replace(' ', '_')}"
            p_extract = page.get("extract", "").strip()
            article_data = {
                "title": p_title,
                "url": p_url,
                "extract": p_extract,
            }
            slug = re.sub(r"[^\w\-]", "_", p_title.lower())
            cache_file = self.article_cache_dir / f"{slug}.json"
            try:
                with open(cache_file, "w", encoding="utf-8") as fp:
                    json.dump(article_data, fp)
            except Exception as e:
                logger.warning("Failed to write article cache for %s: %s", slug, e)
            return article_data
        except Exception as e:
            logger.info("Wikipedia full article fetch failed for '%s': %s", title, e)
            return None

    def _search_wikipedia_titles(self, query: str, limit: int = 3) -> List[str]:
        """Search Wikipedia API for candidate article titles (checks local cache first)."""
        # 1. Match local cached articles if offline
        matched_local: List[str] = []
        q_tokens = [tok.lower() for tok in re.findall(r"\w+", query) if len(tok) >= 3 and tok.lower() not in COMMON_STOPWORDS]
        for d in [self.article_cache_dir, Path("tests/fixtures/wikipedia_articles")]:
            if not d.exists():
                continue
            for f in sorted(d.glob("*.json")):
                stem = f.stem.lower()
                if any(tok in stem for tok in q_tokens):
                    try:
                        with open(f, "r", encoding="utf-8") as fp:
                            art = json.load(fp)
                            t = art.get("title", f.stem)
                            if t not in matched_local:
                                matched_local.append(t)
                    except Exception:
                        pass
        if matched_local:
            return matched_local[:limit]

        # 2. Network search
        endpoint = "https://en.wikipedia.org/w/api.php"
        headers = {
            "User-Agent": "HallucinationDetector/1.0 (academic research; contact@hallucination-detect.local)"
        }
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": limit,
            "utf8": 1,
        }
        try:
            resp = self.http_session.get(endpoint, params=search_params, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            items = resp.json().get("query", {}).get("search", [])
            return [it["title"] for it in items if "title" in it]
        except Exception as e:
            logger.info("Wikipedia search API failed for '%s': %s", query, e)
            return [query]

    IGNORED_SECTIONS = {
        "external links",
        "references",
        "further reading",
        "see also",
        "notes",
        "sources",
        "bibliography",
        "gallery",
        "footnotes",
        "citations",
    }

    def _parse_article_sentences(self, article: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split plain-text article into individual sentences tagged with section and URL."""
        title = article.get("title", "")
        url = article.get("url", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}")
        extract = article.get("extract", "")
        if not extract:
            return []

        sentences: List[Dict[str, Any]] = []
        curr_section = "Introduction"
        header_re = re.compile(r"^(={2,5})\s*(.+?)\s*\1$")
        current_paras: List[str] = []

        def flush_para():
            nonlocal current_paras, curr_section
            if not current_paras:
                return
            block = " ".join(current_paras).strip()
            current_paras = []
            if not block:
                return
            if curr_section.strip().lower() in self.IGNORED_SECTIONS:
                return
            for s, _, _ in split_into_sentences(block):
                s_clean = s.strip()
                if len(s_clean.split()) >= 4 and not header_re.match(s_clean):
                    sentences.append({
                        "text": s_clean,
                        "section": curr_section,
                        "url": url,
                        "title": title,
                    })

        for line in extract.splitlines():
            line_str = line.strip()
            if not line_str:
                flush_para()
                continue
            h_match = header_re.match(line_str)
            if h_match:
                flush_para()
                curr_section = h_match.group(2).strip()
                continue
            current_paras.append(line_str)
        flush_para()

        return sentences

    def prepare_response(self, question: str = "", response: str = "") -> None:
        """Extract main entity, fetch full plain-text Wikipedia articles (1 main + 1-2 backup), and embed once."""
        entity = extract_main_subject(question=question, response=response)
        if not entity and question:
            clean_q = re.sub(r"[?!.,;:]", "", question).strip()
            entity = clean_q or "Wikipedia"

        if not entity:
            return

        if self._current_entity == entity and self._response_sentences:
            return

        self._current_entity = entity
        self._response_sentences = []
        self._response_embeddings_norm = None

        candidate_titles = self._search_wikipedia_titles(entity, limit=3)
        if entity not in candidate_titles:
            candidate_titles = [entity] + [t for t in candidate_titles if t != entity]

        fetched_articles: List[Dict[str, Any]] = []
        for t in candidate_titles[:3]:
            art = self._fetch_full_wikipedia_article(t)
            if art and art.get("extract"):
                fetched_articles.append(art)

        all_sentences: List[Dict[str, Any]] = []
        for art in fetched_articles:
            all_sentences.extend(self._parse_article_sentences(art))

        self._response_sentences = all_sentences

        if self._response_sentences:
            try:
                embs = self.embedder.encode([s["text"] for s in self._response_sentences])
                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                self._response_embeddings_norm = embs / np.maximum(norms, 1e-9)
            except Exception as e:
                logger.warning("Failed to embed Wikipedia response sentences: %s", e)
                self._response_embeddings_norm = None

    @property
    def embedder(self):
        if self._embedder is None:
            from src.retrieval.faiss_retriever import SentenceTransformersEmbedder
            self._embedder = SentenceTransformersEmbedder()
        return self._embedder

    def _get_cache_key(self, query: str) -> str:
        return hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()

    def _read_disk_cache(self, key: str) -> Optional[List[Evidence]]:
        if not self.cache_dir:
            return None
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        return [Evidence.model_validate(item) for item in data]
            except Exception as e:
                logger.warning("Failed to read disk cache for key %s: %s", key, e)
        return None

    def _write_disk_cache(self, key: str, evidence: List[Evidence]) -> None:
        # Never write empty or failed results to disk cache
        if not self.cache_dir or not evidence:
            return
        cache_file = self.cache_dir / f"{key}.json"
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump([e.model_dump() for e in evidence], f)
        except Exception as e:
            logger.warning("Failed to write disk cache for key %s: %s", key, e)

    @with_retry(max_retries=2, initial_delay=0.5, backoff_factor=1.5)
    def _search_wikipedia(self, query: str, limit: int) -> List[Evidence]:
        """Search Wikipedia, then fetch page intro extracts truncated to ~500 chars."""
        endpoint = "https://en.wikipedia.org/w/api.php"
        headers = {
            "User-Agent": "HallucinationDetector/1.0 (academic research; contact@hallucination-detect.local)"
        }

        # Step 1: Search for top matching article titles
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": limit,
            "utf8": 1,
        }
        resp = self.http_session.get(endpoint, params=search_params, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        search_data = resp.json()

        search_items = search_data.get("query", {}).get("search", [])
        if not search_items:
            return []

        titles = [item["title"] for item in search_items if "title" in item]
        if not titles:
            return []

        # Step 2: Query plain-text intro extracts for the titles
        extract_params = {
            "action": "query",
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "titles": "|".join(titles),
            "format": "json",
            "utf8": 1,
        }
        extract_resp = self.http_session.get(endpoint, params=extract_params, headers=headers, timeout=self.timeout)
        extract_resp.raise_for_status()
        extract_data = extract_resp.json()

        pages = extract_data.get("query", {}).get("pages", {})
        title_to_extract: Dict[str, str] = {}
        for page_id, page_info in pages.items():
            title = page_info.get("title", "")
            raw_extract = page_info.get("extract", "").strip()
            if raw_extract:
                # Truncate to approximately 500 chars
                truncated = raw_extract[:500].rsplit(" ", 1)[0] if len(raw_extract) > 500 else raw_extract
                title_to_extract[title] = truncated

        results: List[Evidence] = []
        for rank, title in enumerate(titles):
            if title in title_to_extract:
                text = f"{title}: {title_to_extract[title]}"
                results.append(
                    Evidence(
                        text=text,
                        source=f"wikipedia: {title}",
                        score=1.0,
                    )
                )

        return results

    def _search_duckduckgo(self, query: str, limit: int) -> List[Evidence]:
        """Fallback search using DuckDuckGo."""
        ddgs_cls = get_ddgs_class()
        if ddgs_cls is None:
            logger.warning("Neither ddgs nor duckduckgo_search is installed.")
            return []

        results: List[Evidence] = []
        try:
            with ddgs_cls(timeout=int(self.timeout)) as ddgs:
                ddg_results = list(ddgs.text(query, max_results=limit))
                for rank, res in enumerate(ddg_results):
                    snippet = res.get("body", "").strip()
                    title = res.get("title", "").strip()
                    if snippet:
                        results.append(
                            Evidence(
                                text=f"{title}: {snippet}",
                                source=f"ddg: {res.get('href', title)}",
                                score=1.0,
                            )
                        )
        except Exception as e:
            logger.warning("DuckDuckGo search error for query '%s': %s", query, e)

        return results

    def _score_and_filter_evidence(self, claim: Claim, raw_evidence: List[Evidence]) -> List[Evidence]:
        """Compute content-based relevance (cosine similarity + entity overlap) and drop low scores."""
        if not raw_evidence:
            return []

        claim_stmt = (
            claim.verification_text
            if hasattr(claim, "verification_text") and claim.verification_text
            else claim.text
        )
        clean_claim = clean_claim_text(claim_stmt).strip()
        claim_ents = extract_entities(clean_claim)

        # Batch encode claim and candidate snippets together for maximum efficiency
        texts_to_encode = [clean_claim] + [ev.text.strip() for ev in raw_evidence]
        try:
            embs = self.embedder.encode(texts_to_encode)
            claim_emb = embs[0]
            claim_norm = float(np.linalg.norm(claim_emb))
            snip_embs = embs[1:]
        except Exception as e:
            logger.warning("Embedder failure in _score_and_filter_evidence: %s", e)
            claim_emb = None
            claim_norm = 0.0
            snip_embs = None

        scored: List[Evidence] = []
        for i, ev in enumerate(raw_evidence):
            clean_snippet = ev.text.strip()
            # Cosine similarity
            if claim_emb is not None and snip_embs is not None and claim_norm > 0:
                s_emb = snip_embs[i]
                s_norm = float(np.linalg.norm(s_emb))
                if s_norm > 0:
                    cos_sim = float(np.dot(claim_emb, s_emb) / (claim_norm * s_norm))
                else:
                    cos_sim = 0.0
            else:
                cos_sim = 0.0

            # Entity overlap
            snip_ents = extract_entities(clean_snippet)
            if claim_ents:
                shared = claim_ents & snip_ents
                entity_overlap = float(len(shared) / len(claim_ents))
            else:
                entity_overlap = 0.0

            total_score = float(cos_sim + entity_overlap)
            scored.append(
                Evidence(
                    text=ev.text,
                    source=ev.source,
                    score=total_score,
                )
            )

        # Drop snippets below relevance threshold
        filtered = [ev for ev in scored if ev.score >= self.relevance_threshold]
        if not filtered:
            logger.info(
                "All candidate snippets fell below relevance threshold (%.2f) for claim '%s'. Abstaining.",
                self.relevance_threshold,
                claim_stmt,
            )
            return []

        filtered.sort(key=lambda ev: ev.score, reverse=True)
        return filtered[: self.top_k]

    def retrieve(self, claim: Claim, question: str = "") -> List[Evidence]:
        """Retrieve evidence for a claim with Wikipedia -> DuckDuckGo fallback and caching."""
        # Build query: include the main entity from the question/first sentence, not only the fragment
        query_base = (
            claim.verification_text
            if hasattr(claim, "verification_text") and claim.verification_text
            else claim.text
        )
        clean_query = clean_claim_text(query_base).strip()

        subject = extract_main_subject(question=question)
        if subject and subject.lower() not in clean_query.lower():
            clean_query = f"{subject} {clean_query}".strip()

        query = clean_query or claim.text.strip()
        if not query:
            return []

        cache_key = self._get_cache_key(query)

        # 1. In-memory cache check
        if cache_key in self._memory_cache:
            cached_mem = self._memory_cache[cache_key]
            is_sentence_level = any(getattr(e, "section", None) is not None for e in cached_mem)
            if not is_sentence_level:
                best_score = max((e.score for e in cached_mem), default=0.0)
                if best_score < self.relevance_threshold:
                    return []
            return cached_mem

        # 2. Disk cache check
        cached_disk = self._read_disk_cache(cache_key)
        if cached_disk:
            is_sentence_level = any(getattr(e, "section", None) is not None for e in cached_disk)
            if not is_sentence_level:
                best_score = max((e.score for e in cached_disk), default=0.0)
                if best_score < self.relevance_threshold:
                    return []
            self._memory_cache[cache_key] = cached_disk
            return cached_disk

        raw_evidence: List[Evidence] = []

        # 3. Custom search function (injected for tests)
        if self.custom_search_fn is not None:
            try:
                raw_results = self.custom_search_fn(query, self.top_k)
                has_explicit_scores = (
                    all("score" in item for item in raw_results) if raw_results else False
                )
                for rank, item in enumerate(raw_results):
                    score_val = float(item.get("score", 1.0)) if "score" in item else 1.0
                    raw_evidence.append(
                        Evidence(
                            text=item.get("text", ""),
                            source=item.get("source", "custom_search"),
                            score=score_val,
                        )
                    )
                # If custom search provided explicit scores and recompute_scores is False, respect them
                if has_explicit_scores and not self.recompute_scores:
                    evidence = [ev for ev in raw_evidence if ev.score >= self.relevance_threshold]
                    evidence.sort(key=lambda ev: ev.score, reverse=True)
                    if not evidence:
                        return []
                    evidence = evidence[: self.top_k]
                    self._memory_cache[cache_key] = evidence
                    self._write_disk_cache(cache_key, evidence)
                    return evidence
            except Exception as e:
                logger.warning("Custom search function failed: %s", e)
                return []
        else:
            # 4. Wikipedia-first entity-level fact checking (full articles -> sentences)
            if not self._response_sentences:
                self.prepare_response(question=question, response=claim.text)

            if self._response_sentences and self._response_embeddings_norm is not None:
                try:
                    c_emb = self.embedder.encode([clean_query])[0]
                    c_norm = c_emb / max(float(np.linalg.norm(c_emb)), 1e-9)
                    sims = np.dot(self._response_embeddings_norm, c_norm)

                    claim_ents = extract_entities(clean_query)
                    composite_scores = []
                    for i, s in enumerate(self._response_sentences):
                        snip_ents = extract_entities(s["text"])
                        overlap = len(claim_ents & snip_ents) / len(claim_ents) if claim_ents else 0.0
                        composite_scores.append(float(sims[i]) + float(overlap))

                    top_indices = np.argsort(composite_scores)[::-1][: self.top_k]
                    evidence = [
                        Evidence(
                            text=self._response_sentences[ti]["text"],
                            source=self._response_sentences[ti]["url"],
                            score=float(sims[ti]),
                            section=self._response_sentences[ti].get("section"),
                            url=self._response_sentences[ti].get("url"),
                        )
                        for ti in top_indices
                    ]
                    if evidence:
                        self._memory_cache[cache_key] = evidence
                        self._write_disk_cache(cache_key, evidence)
                        return evidence
                except Exception as e:
                    logger.warning("Wikipedia-first sentence retrieval failed: %s", e)

            # 5. Fallback: Wikipedia intro search + DuckDuckGo
            try:
                raw_evidence = self._search_wikipedia(query, self.top_k)
            except Exception as wiki_err:
                logger.warning("Wikipedia API failed for '%s': %s", query, wiki_err)
                raw_evidence = []

            if not raw_evidence:
                logger.info("Wikipedia returned empty for '%s'; attempting DuckDuckGo fallback.", query)
                try:
                    raw_evidence = self._search_duckduckgo(query, self.top_k)
                except Exception as ddg_err:
                    logger.warning("DuckDuckGo search failed: %s", ddg_err)
                    raw_evidence = []

        # Content-based relevance scoring and filtering
        evidence = self._score_and_filter_evidence(claim, raw_evidence)
        if not evidence:
            return []

        # Only cache non-empty, successful results
        self._memory_cache[cache_key] = evidence
        self._write_disk_cache(cache_key, evidence)

        return evidence
