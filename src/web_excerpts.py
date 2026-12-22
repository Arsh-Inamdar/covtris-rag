"""Extract relevant readable passages from public search results."""
from __future__ import annotations

import re
import urllib.request
from html.parser import HTMLParser


class _Blocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.active = []
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header"):
            self.skip += 1
        if not self.skip and tag in ("p", "li", "h1", "h2", "h3", "h4"):
            if not self.active:
                self.parts = []
            self.active.append(tag)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header") and self.skip:
            self.skip -= 1
        if self.active and tag == self.active[-1]:
            self.active.pop()
            if not self.active:
                value = " ".join(" ".join(self.parts).split())
                if len(value) >= 18 or (tag.startswith("h") and len(value) >= 3):
                    self.blocks.append(value)

    def handle_data(self, data):
        if self.active and not self.skip:
            self.parts.append(data)


def page_excerpt(url: str, query: str, timeout: int = 5) -> str:
    if not url.startswith(("https://", "http://")):
        return ""
    request = urllib.request.Request(url, headers={"User-Agent": "COVTRIS-Research/1.0", "Accept": "text/html"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if "html" not in response.headers.get("Content-Type", "").lower():
                return ""
            raw = response.read(300000).decode("utf-8", errors="replace")
        parser = _Blocks()
        parser.feed(raw)
    except (OSError, ValueError):
        return ""
    terms = set(re.findall(r"[a-z0-9]{4,}", query.lower()))
    terms -= {"search", "explain", "examples", "with", "them"}
    blocks = parser.blocks
    if not blocks or not terms:
        return ""
    scores = [len(terms & set(re.findall(r"[a-z0-9]{4,}", b.lower()))) for b in blocks]
    if not max(scores, default=0):
        return ""
    best = max(range(len(blocks)), key=lambda i: scores[i])
    start = max(0, best - 1)
    result = []
    for block in blocks[start:]:
        if sum(map(len, result)) + len(block) > 6000:
            break
        result.append(block)
    return "\n".join(result)
