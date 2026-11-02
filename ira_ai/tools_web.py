"""Two real web tools, free and keyless: Wikipedia and DuckDuckGo.

Why these two and not a search API: they need no key, no account and no card, so the tool surface
stays free and the money rule is never in question. Wikipedia gives a full extract for a topic;
DuckDuckGo gives a one-paragraph abstract for a fact question. Between them they cover most of what
"look it up" means, and both return a citation URL so an answer can carry its source.

Stdlib only — `urllib`, not `requests` — so the tool layer adds no dependency to a repo whose
dependency list is a promise.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request

from .tools import Tool, ToolResult
from .privacy import Dest, classify_text, may_share

UA = "ira-ai-model/0.1 (personal research agent; contact via repo)"
TIMEOUT = 12
MAX_RESPONSE_BYTES = 2_000_000
MAX_QUERY_CHARS = 512
MAX_EXTRACT_CHARS = 20_000


def _get_json(url: str) -> ToolResult:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as fh:
            raw = fh.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            return ToolResult(False, error="response exceeded the 2 MB safety limit", retryable=False)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return ToolResult(False, error=f"invalid JSON response: {exc}", retryable=False)
        if not isinstance(payload, dict):
            return ToolResult(False, error="unexpected response shape: expected a JSON object",
                              retryable=False)
        return ToolResult(True, data=payload)
    except urllib.error.HTTPError as e:
        return ToolResult(False, error=f"http {e.code}", retryable=e.code in (429, 500, 502, 503))
    except urllib.error.URLError as e:
        return ToolResult(False, error=f"network: {e.reason}", retryable=True)
    except OSError as e:
        return ToolResult(False, error=f"{type(e).__name__}: {e}", retryable=True)


def wikipedia(query: str, chars: int = 900) -> ToolResult:
    """Search Wikipedia, then return the plain-text extract of the best title."""
    # An empty query is not a search that found nothing — it is a search that should never be sent.
    # Refusing it here saves a pointless request and gives the caller a message it can act on.
    if not isinstance(query, str) or not query.strip():
        return ToolResult(False, error="empty query: nothing to search for")
    if len(query) > MAX_QUERY_CHARS:
        return ToolResult(False, error=f"query exceeds {MAX_QUERY_CHARS} characters")
    privacy = may_share(data=classify_text(query), dest=Dest.EXTERNAL_SERVICE)
    if not privacy.allowed:
        return ToolResult(False, error=f"blocked by privacy policy: {privacy.why}",
                          retryable=False, meta={"rejected_by": "privacy"})
    if not isinstance(chars, int) or isinstance(chars, bool) or not 1 <= chars <= MAX_EXTRACT_CHARS:
        return ToolResult(False, error=f"chars must be an integer between 1 and {MAX_EXTRACT_CHARS}")
    q = urllib.parse.quote(query.strip())
    search = _get_json("https://en.wikipedia.org/w/api.php?action=query&list=search"
                       f"&srsearch={q}&srlimit=1&format=json&srprop=snippet")
    if not search.ok:
        return search
    hits = (search.data.get("query") or {}).get("search") or []
    if not hits:
        return ToolResult(True, data={"title": "", "extract": "", "url": ""},
                          meta={"empty": True, "note": "no article matched"})
    title = hits[0]["title"]
    page = _get_json("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
                     "&explaintext=1&exsectionformat=plain&redirects=1&format=json&titles="
                     + urllib.parse.quote(title))
    if not page.ok:
        return page
    pages = (page.data.get("query") or {}).get("pages") or {}
    extract = ""
    for _, p in pages.items():
        extract = (p.get("extract") or "").strip()
        break
    return ToolResult(True, data={"title": title, "extract": extract[:chars],
                                  "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))},
                      meta={"chars": len(extract)})


def duckduckgo(query: str) -> ToolResult:
    """Instant-answer abstract. Short, and often exactly the sentence you wanted."""
    if not isinstance(query, str) or not query.strip():
        return ToolResult(False, error="empty query: nothing to search for")
    if len(query) > MAX_QUERY_CHARS:
        return ToolResult(False, error=f"query exceeds {MAX_QUERY_CHARS} characters")
    privacy = may_share(data=classify_text(query), dest=Dest.EXTERNAL_SERVICE)
    if not privacy.allowed:
        return ToolResult(False, error=f"blocked by privacy policy: {privacy.why}",
                          retryable=False, meta={"rejected_by": "privacy"})
    q = urllib.parse.quote(query.strip())
    r = _get_json(f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1")
    if not r.ok:
        return r
    d = r.data
    text = (d.get("AbstractText") or "").strip()
    url = d.get("AbstractURL") or ""
    if not text:
        topics = d.get("RelatedTopics") or []
        for t in topics:
            if isinstance(t, dict) and t.get("Text"):
                text = t["Text"]
                url = url or t.get("FirstURL", "")
                break
    return ToolResult(True, data={"text": text, "url": url, "heading": d.get("Heading") or ""},
                      meta={"empty": not bool(text)})


WEB_TOOLS = [
    Tool("web_search", "Look up a topic on Wikipedia and return a plain-text extract with its URL.",
         wikipedia, requires=("query",)),
    Tool("instant_answer", "Look up a short factual answer via DuckDuckGo's instant answers.",
         duckduckgo, requires=("query",)),
]


def registry():
    from .tools import ToolRegistry
    reg = ToolRegistry()
    for t in WEB_TOOLS:
        reg.add(t)
    return reg
