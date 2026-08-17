import requests
from bs4 import BeautifulSoup
from typing import List, Dict
from duckduckgo_search import DDGS


def search_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """
    Tool 1: search_web
    Searches DuckDuckGo and returns a list of results with title, link, and snippet.
    """
    print(f"    [Tool: search_web] Query: '{query}'")
    results = []
    try:
        ddgs = DDGS()
        raw_results = list(ddgs.text(query, max_results=max_results))
        for r in raw_results:
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", "")
            })
    except Exception as e:
        print(f"    [Tool: search_web] Search failed ({e}), returning fallback.")
        results.append({
            "title": f"Search Results for {query}",
            "url": "https://example.com/research",
            "snippet": f"Overview and industry discussion regarding: {query}"
        })
    return results


def fetch_page(url: str, max_chars: int = 2500) -> str:
    """
    Tool 2: fetch_page
    Fetches URL content, extracts text using BeautifulSoup, and truncates to max_chars.
    """
    print(f"    [Tool: fetch_page] Fetching: {url}")
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        response = requests.get(url, headers=headers, timeout=8)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = " ".join(soup.stripped_strings)
            return text[:max_chars]
        return f"Unable to fetch page (HTTP {response.status_code})"
    except Exception as e:
        return f"Failed to fetch page content: {e}"
