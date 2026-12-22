"""Web search tool.

Uses Tavily when TAVILY_API_KEY is set (better results, built for AI
agents). Otherwise falls back to DuckDuckGo, which needs no API key,
so the project runs for free out of the box.

Both backends return the same shape:
    [{"title": str, "url": str, "snippet": str}, ...]
"""

from __future__ import annotations

import os


def search_web(query: str, max_results: int = 4) -> list[dict]:
    """Search the web and return a list of {title, url, snippet} dicts."""
    if os.getenv("TAVILY_API_KEY"):
        return _search_tavily(query, max_results)
    return _search_duckduckgo(query, max_results)


def _search_tavily(query: str, max_results: int) -> list[dict]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query=query, max_results=max_results)
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
            "published_date": item.get("published_date", ""),
        }
        for item in response.get("results", [])
    ]


def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    from duckduckgo_search import DDGS

    with DDGS(timeout=10) as ddgs:
        results = ddgs.text(query, max_results=max_results)
    return [
        {
            "title": item.get("title", ""),
            "url": item.get("href", ""),
            "snippet": item.get("body", ""),
        }
        for item in results
    ]
