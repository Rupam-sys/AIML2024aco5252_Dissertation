"""Opt-in Wikipedia evidence search for low-confidence retrievals."""

import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rag_baseline.retrieval import SearchHit


def search_wikipedia(query, limit=3, timeout=20):
    params = {"action": "query", "generator": "search", "gsrsearch": query,
              "gsrnamespace": 0, "gsrlimit": min(max(limit, 1), 5), "prop": "extracts|info",
              "exintro": 1, "explaintext": 1, "inprop": "url", "format": "json", "formatversion": 2}
    request = Request("https://en.wikipedia.org/w/api.php?" + urlencode(params),
                      headers={"User-Agent": "DissertationRAG/1.0 (academic evaluation)"})
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError("Wikipedia search returned an API error.")
    pages = sorted(result.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
    hits = []
    for page in pages:
        text = " ".join((page.get("extract") or "").split()[:200])
        if not text:
            continue
        hits.append(SearchHit(f"wikipedia:{page['pageid']}", text,
                              {"source": page.get("fullurl", ""), "article_title": page["title"],
                               "external": True}))
    return hits
