"""Web search tool.

Uses Tavily when TAVILY_API_KEY is set (better results, built for AI
agents). Otherwise falls back to DuckDuckGo, which needs no API key,
so the project runs for free out of the box.

Both backends return the same shape:
    [{"title": str, "url": str, "snippet": str}, ...]
"""

from __future__ import annotations

import html as html_lib
import os
import re
import urllib.parse
import urllib.request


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
    # Search must never crash the pipeline: a timeout/blocked backend
    # returns [] and the critic then asks for a revision instead.
    try:
        if os.getenv("TAVILY_API_KEY"):
            results = _search_tavily(query, max_results)
        else:
            results = _search_duckduckgo(query, max_results)
    except Exception:
        results = []
    results = [r for r in results if _valid_url(r.get("url", "")) and r.get("title")]
    if not results:
        try:
            results = _search_duckduckgo_lite(query, max_results)
        except Exception:
            results = []
    return [r for r in results if _valid_url(r.get("url", "")) and r.get("title")]


def _valid_url(url: str) -> bool:
    """Real http(s) URL only — drops '/go/v1/...' redirect junk that
    some search backends return instead of the target page."""
    parsed = urllib.parse.urlparse(str(url or ""))
    return parsed.scheme in ("http", "https") and "." in parsed.netloc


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


def _search_duckduckgo_lite(query: str, max_results: int) -> list[dict]:
    """No-key fallback via DuckDuckGo's Lite HTML page (stdlib only).

    The ddgs library aggregates several engines and can time out or
    return nothing depending on network/IP; Lite is one plain page.
    """
    url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote_plus(query)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(request, timeout=20).read().decode(
        "utf-8", "ignore"
    )
    links = re.findall(
        r'<a[^>]+href="([^"]+)"[^>]*class=.result-link.[^>]*>(.*?)</a>',
        page,
        re.DOTALL,
    )
    snippets = re.findall(
        r"class=.result-snippet.>(.*?)</td>", page, re.DOTALL
    )

    def clean(fragment: str) -> str:
        text = re.sub(r"<[^>]+>", " ", fragment)
        return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()

    results = []
    for index, (href, title) in enumerate(links[:max_results]):
        href = html_lib.unescape(href)
        parsed = urllib.parse.urlparse(
            href if href.startswith("http") else "https:" + href
        )
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        results.append(
            {
                "title": clean(title),
                "url": target or href,
                "snippet": clean(snippets[index]) if index < len(snippets) else "",
            }
        )
    return results
