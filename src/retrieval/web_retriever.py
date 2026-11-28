"""Web and Wikipedia evidence retriever with caching and resilience."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import requests

from src.models import Claim, Evidence
from src.retrieval.base import BaseRetriever
from src.utils.rate_limiter import with_retry
from src.utils.text_utils import strip_emojis_and_bullets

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
    ) -> None:
        super().__init__(top_k=top_k)
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.custom_search_fn = custom_search_fn
        self.http_session = http_session or requests.Session()
        self.relevance_threshold = relevance_threshold
        self._memory_cache: Dict[str, List[Evidence]] = {}

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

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
                        score=max(0.1, 1.0 - (rank * 0.15)),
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
                                score=max(0.1, 0.9 - (rank * 0.15)),
                            )
                        )
        except Exception as e:
            logger.warning("DuckDuckGo search error for query '%s': %s", query, e)

        return results

    def retrieve(self, claim: Claim, question: str = "") -> List[Evidence]:
        """Retrieve evidence for a claim with Wikipedia -> DuckDuckGo fallback and caching."""
        # Build query from cleaned claim text
        clean_text = strip_emojis_and_bullets(claim.text).strip()
        query = clean_text or claim.text.strip()
        if not query:
            return []

        cache_key = self._get_cache_key(query)

        # 1. In-memory cache check
        if cache_key in self._memory_cache:
            cached_mem = self._memory_cache[cache_key]
            best_score = max((e.score for e in cached_mem), default=0.0)
            if best_score < self.relevance_threshold:
                return []
            return cached_mem

        # 2. Disk cache check
        cached_disk = self._read_disk_cache(cache_key)
        if cached_disk:
            best_score = max((e.score for e in cached_disk), default=0.0)
            if best_score < self.relevance_threshold:
                return []
            self._memory_cache[cache_key] = cached_disk
            return cached_disk

        evidence: List[Evidence] = []

        # 3. Custom search function (injected for tests)
        if self.custom_search_fn is not None:
            try:
                raw_results = self.custom_search_fn(query, self.top_k)
                for rank, item in enumerate(raw_results):
                    evidence.append(
                        Evidence(
                            text=item.get("text", ""),
                            source=item.get("source", "custom_search"),
                            score=float(item.get("score", 1.0 - rank * 0.1)),
                        )
                    )
            except Exception as e:
                logger.warning("Custom search function failed: %s", e)
                return []
        else:
            # 4. Wikipedia search + intro extracts
            try:
                evidence = self._search_wikipedia(query, self.top_k)
            except Exception as wiki_err:
                logger.warning("Wikipedia API failed for '%s': %s", query, wiki_err)
                evidence = []

            # 5. Fallback to DuckDuckGo if Wikipedia returned nothing or failed
            if not evidence:
                logger.info("Wikipedia returned empty for '%s'; attempting DuckDuckGo fallback.", query)
                try:
                    evidence = self._search_duckduckgo(query, self.top_k)
                except Exception as ddg_err:
                    logger.warning("DuckDuckGo search failed: %s", ddg_err)
                    evidence = []

        # Abstain (zero evidence) when the best snippet is below the relevance threshold
        if evidence:
            best_score = max((e.score for e in evidence), default=0.0)
            if best_score < self.relevance_threshold:
                logger.info(
                    "Best evidence snippet score (%.2f) below relevance threshold (%.2f) for query '%s'. Abstaining.",
                    best_score,
                    self.relevance_threshold,
                    query,
                )
                return []

        # Only cache non-empty, successful results
        if evidence:
            self._memory_cache[cache_key] = evidence
            self._write_disk_cache(cache_key, evidence)

        return evidence
