"""Web search tool.

Uses Tavily when TAVILY_API_KEY is set (better results, built for AI
agents). Otherwise falls back to DuckDuckGo, which needs no API key,
so the project runs for free out of the box.

Both backends return the same shape:
    [{"title": str, "url": str, "snippet": str}, ...]
"""

from __future__ import annotations

import os
import re


def _clean_query(query: str) -> str:
    """One clean search string: no repr garbage, no runaway length."""
    query = re.sub(r"\s+", " ", str(query or "")).strip()
    query = query.strip("[]{}\"'")
    return query[:200].strip()


def search_web(query: str, max_results: int = 4) -> list[dict]:
    """Search the web and return a list of {title, url, snippet} dicts."""
    query = _clean_query(query)
    if not query:
        return []
    if os.getenv("TAVILY_API_KEY"):
        results = _search_tavily(query, max_results)
    else:
        results = _search_duckduckgo(query, max_results)
    return [r for r in results if r.get("url") and r.get("title")]


def _search_tavily(query: str, max_results: int) -> list[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query=query, max_results=max_results)
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in response.get("results", [])
    ]


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS  # package renamed from duckduckgo-search
    except ImportError:
        from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        try:
            # India-English results suit this project's topics.
            results = ddgs.text(query, region="in-en", max_results=max_results)
        except TypeError:
            results = ddgs.text(query, max_results=max_results)
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("href", "") or item.get("url", ""),
            "snippet": item.get("body", "") or item.get("snippet", ""),
        }
        for item in (results or [])
    ]
