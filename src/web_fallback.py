"""100% free, zero-API-key Universal Open-Web Search with query reranking & diagnostics."""

from __future__ import annotations

import concurrent.futures
import html
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

from src.retriever import LegalChunk, RetrievedEvidence, content_keywords


RawFetcher = Callable[[str, int], str]
HTML_TAG_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>|<[^>]+>", re.DOTALL | re.IGNORECASE)
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
YEAR_RE = re.compile(r"\b(?:19\d{2}|20[0-3]\d)\b")
INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"(?:^|\s)system\s+prompt\s*:", re.IGNORECASE),
    re.compile(r"<\|im_start\|>|\[INST\]", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an)\b", re.IGNORECASE),
    re.compile(r"###\s*override", re.IGNORECASE),
)
HIGH_AUTHORITY_DOMAINS = (".gov", ".edu", "rdap.org", "gdpr-info.eu", "nist.gov", "owasp.org", "rfc-editor.org", "who.int", "cdc.gov", "iana.org")
REFERENCE_DOMAINS = (
    "wikipedia.org",
    "wikidata.org",
    "openalex.org",
    "arxiv.org",
    "github.com",
    "federalregister.gov",
    "linkedin.com",
    "scholar.google.com",
    "orcid.org",
    "ieee.org",
    "acm.org",
    "huggingface.co",
    "pypi.org",
    "npmjs.com",
    "docs.python.org",
    "developer.mozilla.org",
    "w3.org",
    "ietf.org",
    "britannica.com",
)
LOW_TRUST_DOMAINS = ("reddit.com", "quora.com", "medium.com", "substack.com", "blogspot.", "wordpress.")
DOMAIN_REG_QUERY_RE = re.compile(
    r"\b(?:whois|rdap|register(?:ed)?|registration|registrar|domain\s+age|nameserver|expir(?:e|es|ation)|creat(?:ed|ion)\s+date)\b",
    re.IGNORECASE,
)
DOMAIN_NAME_RE = re.compile(r"\b([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z]{2,})+)\b", re.IGNORECASE)
NON_DOMAIN_EXTS = {".pdf", ".txt", ".md", ".json", ".csv", ".py", ".exe", ".docx", ".doc", ".xml", ".html"}
WEB_QUERY_NOISE_WORDS = {
    "who", "what", "when", "where", "why", "how", "which", "does", "was", "were", "is", "are",
    "exact", "specific", "actual", "current", "currently", "apply", "applies", "many", "much",
    "please", "write", "word", "words", "definition", "defination", "define", "meaning", "mean", "means", "stands", "stand",
    "domain", "registered", "registration", "website", "site", "info", "information", "details",
    "find", "check", "tell", "give", "about", "explain", "date", "owner", "registrar",
    "anyone", "someone", "person", "people", "profile", "profiles", "account", "accounts",
    "named", "name", "called", "try", "again",
    "located", "location", "living", "live", "lives", "residing",
    "search", "searching", "web", "internet", "online", "google", "lookup",
}


def default_raw_fetcher(url: str, timeout_sec: int) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "COVTRIS-RAG-Research/1.0 (zero-key-academic-client)",
            "Accept": "application/json, application/rss+xml, application/xml, text/xml;q=0.9",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_html(raw: str) -> str:
    unescaped = html.unescape(raw or "")
    stripped = HTML_TAG_RE.sub(" ", ZERO_WIDTH_RE.sub("", unescaped))
    return re.sub(r"\s+", " ", stripped).strip()


def sanitize_web_text(raw: str) -> tuple[str, bool]:
    """Sanitize web snippets and reject prompt-injection payloads (CertaGate-inspired filter)."""
    clean = _clean_html(raw)
    for pat in INJECTION_PATTERNS:
        if pat.search(clean):
            return clean, False
    return clean, True


def compute_web_credibility(record: "WebSourceRecord") -> float:
    """Compute multi-factor credibility kappa(w) = 0.50*authority + 0.25*date + 0.25*density."""
    url_low = (record.url or "").lower()
    if record.authority_tier == "authoritative" or any(dom in url_low for dom in HIGH_AUTHORITY_DOMAINS):
        authority = 1.0
    elif any(dom in url_low for dom in LOW_TRUST_DOMAINS):
        authority = 0.15
    elif any(dom in url_low for dom in REFERENCE_DOMAINS) or record.provider in (
        "Wikipedia", "Wikidata", "OpenAlex", "arXiv", "FederalRegister", "GitHubUsers"
    ):
        authority = 0.80
    elif ".org" in url_low:
        authority = 0.60
    else:
        authority = 0.45

    date_presence = 1.0 if YEAR_RE.search(record.chunk.text or "") else 0.0
    word_count = len(re.findall(r"\b\w+\b", record.chunk.text or ""))
    text_density = min(1.0, word_count / 60.0)
    return round(0.50 * authority + 0.25 * date_presence + 0.25 * text_density, 4)


def _corroborate_records(records: List["WebSourceRecord"]) -> List["WebSourceRecord"]:
    """Keep lower-credibility web hits only when peer-corroborated (Jaccard >= 0.10) when >= 2 hits exist."""
    if len(records) < 2:
        return records
    kw_sets = [content_keywords(f"{r.chunk.title} {r.chunk.text}") for r in records]
    kept: List[WebSourceRecord] = []
    for i, rec in enumerate(records):
        cred = compute_web_credibility(rec)
        if cred >= 0.42:
            kept.append(rec)
            continue
        corroborated = False
        for j in range(len(records)):
            if i == j:
                continue
            union = kw_sets[i] | kw_sets[j]
            jacc = (len(kw_sets[i] & kw_sets[j]) / len(union)) if union else 0.0
            if jacc >= 0.10:
                corroborated = True
                break
        if corroborated:
            kept.append(rec)
    return kept or records[:1]


@dataclass(frozen=True)
class WebSourceRecord:
    chunk: LegalChunk
    url: str
    provider: str
    authority_tier: str = "reference"  # "authoritative", "reference", "snippet"


@dataclass(frozen=True)
class ProviderTrace:
    provider: str
    url: str
    status: str  # "ok", "empty", "error"
    results_count: int
    latency_ms: float
    error: str = ""


@dataclass(frozen=True)
class WebFallbackReport:
    query_used: str
    total_hits: int
    traces: List[ProviderTrace]
    rejection_reason: str = ""

    def to_dict(self) -> Dict:
        return {
            "query_used": self.query_used,
            "total_hits": self.total_hits,
            "traces": [asdict(t) for t in self.traces],
            "rejection_reason": self.rejection_reason,
        }


def is_domain_registration_query(query: str) -> bool:
    return bool(DOMAIN_REG_QUERY_RE.search(query or "") and extract_domain_name(query))


def extract_domain_name(query: str) -> Optional[str]:
    for match in DOMAIN_NAME_RE.findall(query or ""):
        cand = match.lower().rstrip(".")
        if any(cand.endswith(ext) for ext in NON_DOMAIN_EXTS):
            continue
        return cand
    return None


def _reconstruct_openalex_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not isinstance(inv_index, dict) or not inv_index:
        return ""
    max_pos = 0
    for positions in inv_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    words = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for pos in positions:
            if 0 <= pos < len(words):
                words[pos] = word
    return " ".join(w for w in words if w).strip()


def _web_relevance_score(record: WebSourceRecord, query: str) -> float:
    raw_q_kw = content_keywords(query)
    q_kw = {k for k in raw_q_kw if k not in WEB_QUERY_NOISE_WORDS} or raw_q_kw
    compact_q = re.sub(r"[^a-z0-9]", "", " ".join(sorted(q_kw)) if q_kw else query.lower())
    full_compact_q = re.sub(r"[^a-z0-9]", "", query.lower())
    title_low = record.chunk.title.lower()
    text_low = record.chunk.text.lower()
    compact_title = re.sub(r"[^a-z0-9]", "", title_low)
    compact_text = re.sub(r"[^a-z0-9]", "", text_low)
    doc_kw = content_keywords(f"{record.chunk.title} {record.chunk.text}")
    matched_kw = q_kw & doc_kw
    overlap = len(matched_kw) / max(len(q_kw), 1) if q_kw else 0.0
    title_bonus = 0.0
    if (
        (full_compact_q and (full_compact_q in compact_title or full_compact_q in compact_text))
        or (compact_q and len(compact_title) >= 5 and (compact_q in compact_title or compact_title in compact_q))
    ):
        title_bonus += 0.55

    # Domain registration strict guard: only authoritative RDAP records matching the domain score non-zero
    target_domain = extract_domain_name(query)
    if DOMAIN_REG_QUERY_RE.search(query or "") and target_domain:
        if record.provider != "RDAP" or target_domain not in text_low:
            return 0.0
        return 1.25

    # Reject completely off-topic or single-incidental-word weak snippets
    if not matched_kw and title_bonus == 0.0:
        return 0.0
    if len(q_kw) >= 2 and len(matched_kw) < 2 and title_bonus == 0.0:
        return 0.0
    if overlap < 0.34 and title_bonus == 0.0:
        return 0.0
    if record.provider == "BingWebRSS" and len(q_kw) >= 3 and overlap < 0.55 and title_bonus == 0.0:
        return 0.0
    if len(record.chunk.text.strip()) < 35 and title_bonus == 0.0:
        return 0.0

    authority_bonus = (
        0.30
        if record.authority_tier == "authoritative"
        else (0.15 if record.provider in ("Wikipedia", "Wikidata", "FederalRegister", "OpenAlex", "arXiv") else 0.0)
    )
    return overlap + title_bonus + authority_bonus


class FreeWebFallback:
    """Queries free official JSON/RSS/XML endpoints across general web, news, science, tech & law."""

    def __init__(
        self,
        timeout_sec: int = 8,
        max_results: int = 6,
        fetcher: Optional[RawFetcher] = None,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.max_results = max_results
        self.fetcher = fetcher or default_raw_fetcher

    def search_dated_news(self, query: str) -> tuple[List[RetrievedEvidence], Dict[str, str]]:
        """Return dated news records for an explicit current-officeholder check."""
        records, _ = self._search_google_news_rss(query)
        evidence = [RetrievedEvidence(r.chunk, 1.0, "web_fallback") for r in records[:self.max_results]]
        return evidence, {r.chunk.chunk_id: r.url for r in records[:self.max_results]}

    def _fetch_json(self, provider: str, url: str) -> tuple[Optional[Dict | List], ProviderTrace]:
        t0 = time.perf_counter()
        try:
            raw = self.fetcher(url, self.timeout_sec)
            data = json.loads(raw) if isinstance(raw, str) else raw
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if not isinstance(data, (dict, list)):
                return None, ProviderTrace(provider, url, "empty", 0, elapsed, "Non-JSON payload")
            return data, ProviderTrace(provider, url, "ok", 0, elapsed)
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return None, ProviderTrace(provider, url, "error", 0, elapsed, f"{type(exc).__name__}: {exc}")

    def _fetch_text(self, provider: str, url: str) -> tuple[Optional[str], ProviderTrace]:
        t0 = time.perf_counter()
        try:
            raw = self.fetcher(url, self.timeout_sec)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if not raw or not isinstance(raw, str):
                return None, ProviderTrace(provider, url, "empty", 0, elapsed, "Empty response")
            return raw, ProviderTrace(provider, url, "ok", 0, elapsed)
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return None, ProviderTrace(provider, url, "error", 0, elapsed, f"{type(exc).__name__}: {exc}")

    def _search_rdap_domain(self, domain: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        """Query authoritative RDAP registry service (https://rdap.org) for domain registration metadata."""
        clean_domain = domain.strip().lower().rstrip(".")
        url = f"https://rdap.org/domain/{urllib.parse.quote(clean_domain)}"
        data, trace = self._fetch_json("RDAP", url)
        if not isinstance(data, dict) or not (data.get("ldhName") or data.get("events")):
            return [], ProviderTrace("RDAP", url, trace.status if trace.status == "error" else "empty", 0, trace.latency_ms, trace.error)

        ldh_name = str(data.get("ldhName") or clean_domain).lower()
        statuses = ", ".join(str(s) for s in data.get("status", [])[:4]) or "unknown"
        events_map: Dict[str, str] = {}
        for ev in data.get("events", []):
            if isinstance(ev, dict) and ev.get("eventAction") and ev.get("eventDate"):
                events_map[str(ev["eventAction"]).lower()] = str(ev["eventDate"])

        registrar_name = ""
        for ent in data.get("entities", []):
            if not isinstance(ent, dict):
                continue
            roles = [str(r).lower() for r in ent.get("roles", [])]
            if "registrar" in roles:
                vcard = ent.get("vcardArray")
                if isinstance(vcard, list) and len(vcard) >= 2 and isinstance(vcard[1], list):
                    for item in vcard[1]:
                        if isinstance(item, list) and len(item) >= 4 and item[0] == "fn":
                            registrar_name = str(item[3]).strip()
                            break
                if not registrar_name and ent.get("handle"):
                    registrar_name = f"Handle {ent['handle']}"

        nameservers = [
            str(ns.get("ldhName", "")).lower()
            for ns in data.get("nameservers", [])
            if isinstance(ns, dict) and ns.get("ldhName")
        ][:4]
        self_url = url
        for lnk in data.get("links", []):
            if isinstance(lnk, dict) and lnk.get("rel") == "self" and lnk.get("href"):
                self_url = str(lnk["href"])
                break

        facts = [f"Authoritative RDAP record for domain {ldh_name}."]
        if events_map.get("registration"):
            facts.append(f"Registration date: {events_map['registration']}.")
        if events_map.get("expiration"):
            facts.append(f"Expiration date: {events_map['expiration']}.")
        if events_map.get("last changed"):
            facts.append(f"Last updated: {events_map['last changed']}.")
        if registrar_name:
            facts.append(f"Registrar: {registrar_name}.")
        facts.append(f"Registry status: {statuses}.")
        if nameservers:
            facts.append(f"Nameservers: {', '.join(nameservers)}.")

        if len(facts) <= 2 and not events_map:
            return [], ProviderTrace("RDAP", url, "empty", 0, trace.latency_ms, "Incomplete RDAP response")

        rec = WebSourceRecord(
            chunk=LegalChunk(
                chunk_id="web_rdap_1",
                article=f"Web:RDAP ({ldh_name})",
                title=f"RDAP Registration Record ({ldh_name})",
                clause_type="authoritative_registration",
                text=" ".join(facts),
            ),
            url=self_url,
            provider="RDAP",
            authority_tier="authoritative",
        )
        return [rec], ProviderTrace("RDAP", url, "ok", 1, trace.latency_ms)

    def _search_wikipedia(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        search_url = (
            "https://en.wikipedia.org/w/api.php"
            f"?action=query&list=search&srsearch={encoded}&srlimit=2&format=json&utf8=1"
        )
        data, trace = self._fetch_json("Wikipedia", search_url)
        hits: List[str] = []
        if isinstance(data, dict):
            hits = [str(h.get("title", "")).strip() for h in data.get("query", {}).get("search", [])[:2]]

        # Fallback: Wikipedia OpenSearch + space-collapsed variant ("mr beast" -> "MrBeast")
        if not [h for h in hits if h]:
            compact = re.sub(r"\s+", "", query)
            title_case = " ".join(w.capitalize() for w in query.split())
            for candidate_q in (query, title_case, compact):
                if not candidate_q:
                    continue
                os_url = (
                    "https://en.wikipedia.org/w/api.php"
                    f"?action=opensearch&search={urllib.parse.quote(candidate_q)}&limit=2&format=json"
                )
                os_data, _ = self._fetch_json("WikipediaOpenSearch", os_url)
                if isinstance(os_data, list) and len(os_data) >= 2 and isinstance(os_data[1], list):
                    hits = [str(t).strip() for t in os_data[1][:2] if str(t).strip()]
                    if hits:
                        break

        # Direct Wikipedia REST summary fallback if search endpoints returned empty
        if not [h for h in hits if h]:
            for slug_candidate in (
                "_".join(w.capitalize() for w in query.split()),
                "".join(w.capitalize() for w in query.split()),
            ):
                if not slug_candidate:
                    continue
                rest_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(slug_candidate)}"
                rest_data, _ = self._fetch_json("WikipediaSummary", rest_url)
                if isinstance(rest_data, dict) and rest_data.get("extract") and rest_data.get("type") != "disambiguation":
                    title = str(rest_data.get("title") or slug_candidate).strip()
                    slug = urllib.parse.quote(title.replace(" ", "_"))
                    return [
                        WebSourceRecord(
                            chunk=LegalChunk(
                                chunk_id="web_wiki_1",
                                article=f"Web:Wikipedia ({title})",
                                title=title,
                                clause_type="web_fallback",
                                text=str(rest_data["extract"])[:1600],
                            ),
                            url=f"https://en.wikipedia.org/wiki/{slug}",
                            provider="Wikipedia",
                        )
                    ], ProviderTrace("Wikipedia", rest_url, "ok", 1, trace.latency_ms)

        records: List[WebSourceRecord] = []
        for idx, title in enumerate([h for h in hits if h][:2], start=1):
            page_url = (
                "https://en.wikipedia.org/w/api.php"
                f"?action=query&prop=extracts&exchars=1600&explaintext=1&titles={urllib.parse.quote(title)}&format=json"
            )
            page_data, _ = self._fetch_json("WikipediaPage", page_url)
            extract = ""
            if isinstance(page_data, dict):
                pages = page_data.get("query", {}).get("pages", {})
                for p in pages.values():
                    extract = str(p.get("extract", "")).strip()
                    if extract:
                        break
            if not extract:
                continue
            slug = urllib.parse.quote(title.replace(" ", "_"))
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_wiki_{idx}",
                        article=f"Web:Wikipedia ({title})",
                        title=title,
                        clause_type="web_fallback",
                        text=extract[:1600],
                    ),
                    url=f"https://en.wikipedia.org/wiki/{slug}",
                    provider="Wikipedia",
                )
            )
        status = "ok" if records else ("error" if trace.status == "error" else "empty")
        return records, ProviderTrace("Wikipedia", search_url, status, len(records), trace.latency_ms, trace.error)

    def _search_wikidata(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        url = (
            "https://www.wikidata.org/w/api.php"
            f"?action=wbsearchentities&search={encoded}&language=en&limit=2&format=json&type=item"
        )
        data, trace = self._fetch_json("Wikidata", url)
        if not isinstance(data, dict):
            return [], trace
        records: List[WebSourceRecord] = []
        for idx, item in enumerate(data.get("search", [])[:2], start=1):
            label = str(item.get("label") or "").strip()
            desc = str(item.get("description") or "").strip()
            qid = str(item.get("id") or "").strip()
            if not label or not desc:
                continue
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_wikidata_{idx}",
                        article=f"Web:Wikidata ({label})",
                        title=label,
                        clause_type="web_fallback",
                        text=f"{label} ({qid}): {desc}",
                    ),
                    url=str(item.get("concepturi") or f"https://www.wikidata.org/wiki/{qid}"),
                    provider="Wikidata",
                )
            )
        status = "ok" if records else "empty"
        return records, ProviderTrace("Wikidata", url, status, len(records), trace.latency_ms, trace.error)

    def _search_google_news_rss(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
        xml_text, trace = self._fetch_text("GoogleNewsRSS", rss_url)
        if not xml_text:
            return [], trace
        records: List[WebSourceRecord] = []
        try:
            root = ET.fromstring(xml_text)
            items = root.findall(".//item")
            for idx, item in enumerate(items[:2], start=1):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                desc_clean = _clean_html(item.findtext("description") or "")
                source_el = item.find("source")
                source_name = (source_el.text or "News") if source_el is not None and source_el.text else "News"
                if not title:
                    continue
                summary = f"{title} — {desc_clean} (Source: {source_name}; Published: {pub_date})"
                records.append(
                    WebSourceRecord(
                        chunk=LegalChunk(
                            chunk_id=f"web_news_{idx}",
                            article=f"Web:News ({source_name})",
                            title=title[:120],
                            clause_type="web_fallback",
                            text=summary[:1400],
                        ),
                        url=link or "https://news.google.com",
                        provider="GoogleNewsRSS",
                    )
                )
            status = "ok" if records else "empty"
            return records, ProviderTrace("GoogleNewsRSS", rss_url, status, len(records), trace.latency_ms)
        except ET.ParseError as exc:
            return [], ProviderTrace("GoogleNewsRSS", rss_url, "error", 0, trace.latency_ms, f"XML ParseError: {exc}")

    def _search_github_users(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        gh_platform_noise = {
            "linkedin", "account", "accounts", "profile", "profiles", "social",
            "media", "handle", "username", "github", "try", "again", "user", "users",
        }
        words = [
            w
            for w in re.findall(r"[A-Za-z0-9\-_]+", query or "")
            if len(w) > 1 and w.lower() not in gh_platform_noise
        ]
        search_q = " ".join(words) or query
        encoded = urllib.parse.quote(search_q)
        url = f"https://api.github.com/search/users?q={encoded}&per_page=5"
        data, trace = self._fetch_json("GitHubUsers", url)
        items = data.get("items", []) if isinstance(data, dict) else []
        if not items and len(words) >= 3:
            for cand_q in (" ".join(words[:2]), " ".join(words[-2:])):
                fallback_url = f"https://api.github.com/search/users?q={urllib.parse.quote(cand_q)}&per_page=5"
                fb_data, fb_trace = self._fetch_json("GitHubUsers", fallback_url)
                if isinstance(fb_data, dict) and fb_data.get("items"):
                    data = fb_data
                    items = fb_data.get("items", [])
                    trace = fb_trace
                    url = fallback_url
                    break
        if not isinstance(data, dict):
            return [], trace
        records: List[WebSourceRecord] = []
        for idx, user in enumerate(items[:5], start=1):
            login = str(user.get("login") or "").strip()
            html_url = str(user.get("html_url") or f"https://github.com/{login}").strip()
            if not login:
                continue
            profile, _ = self._fetch_json("GitHubProfile", f"https://api.github.com/users/{urllib.parse.quote(login)}")
            if isinstance(profile, dict):
                name = str(profile.get("name") or login).strip()
                bio = str(profile.get("bio") or "").strip()
                company = str(profile.get("company") or "").strip()
                location = str(profile.get("location") or "").strip()
                blog = str(profile.get("blog") or "").strip()
                repos = profile.get("public_repos", 0)
                details = [f"GitHub profile: {name} (@{login})"]
                if bio:
                    details.append(f"Bio: {bio}")
                if company:
                    details.append(f"Affiliation: {company}")
                if location:
                    details.append(f"Location: {location}")
                if blog:
                    details.append(f"Website: {blog}")
                details.append(f"Public repositories: {repos}")
                text = "; ".join(details)
                title = f"{name} (@{login}) — GitHub"
            else:
                text = f"GitHub user @{login} ({html_url})"
                title = f"GitHub User @{login}"
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_github_{idx}",
                        article=f"Web:GitHub (@{login})",
                        title=title[:120],
                        clause_type="web_fallback",
                        text=text[:1200],
                    ),
                    url=html_url,
                    provider="GitHubUsers",
                )
            )
        status = "ok" if records else "empty"
        return records, ProviderTrace("GitHubUsers", url, status, len(records), trace.latency_ms, trace.error)

    def _search_openalex(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        url = f"https://api.openalex.org/works?search={encoded}&per_page=2"
        data, trace = self._fetch_json("OpenAlex", url)
        if not isinstance(data, dict):
            return [], trace
        records: List[WebSourceRecord] = []
        for idx, work in enumerate(data.get("results", [])[:2], start=1):
            title = str(work.get("title") or "").strip()
            year = work.get("publication_year") or ""
            abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            link = str(work.get("doi") or work.get("id") or "https://openalex.org").strip()
            if not title:
                continue
            body = abstract[:1200] if abstract else f"Scholarly work ({year}): {title}"
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_openalex_{idx}",
                        article=f"Web:OpenAlex ({year})",
                        title=title[:120],
                        clause_type="web_fallback",
                        text=body,
                    ),
                    url=link,
                    provider="OpenAlex",
                )
            )
        status = "ok" if records else "empty"
        return records, ProviderTrace("OpenAlex", url, status, len(records), trace.latency_ms)

    def _search_duckduckgo(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        url = f"https://api.duckduckgo.com/?q={encoded}&format=json&no_html=1&skip_disambig=1"
        data, trace = self._fetch_json("DuckDuckGoIA", url)
        if not isinstance(data, dict):
            return [], trace
        abstract = str(data.get("AbstractText", "")).strip()
        heading = str(data.get("Heading", "")).strip() or query[:60]
        abs_url = str(data.get("AbstractURL", "")).strip()
        if not abstract:
            return [], ProviderTrace("DuckDuckGoIA", url, "empty", 0, trace.latency_ms)
        rec = WebSourceRecord(
            chunk=LegalChunk(
                chunk_id="web_ddg_1",
                article=f"Web:DuckDuckGo ({heading})",
                title=heading,
                clause_type="web_fallback",
                text=abstract[:1400],
            ),
            url=abs_url or "https://duckduckgo.com",
            provider="DuckDuckGoIA",
        )
        return [rec], ProviderTrace("DuckDuckGoIA", url, "ok", 1, trace.latency_ms)

    def _search_federal_register(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        url = f"https://www.federalregister.gov/api/v1/documents.json?conditions[term]={encoded}&per_page=2"
        data, trace = self._fetch_json("FederalRegister", url)
        if not isinstance(data, dict):
            return [], trace
        records: List[WebSourceRecord] = []
        for idx, doc in enumerate(data.get("results", [])[:2], start=1):
            title = str(doc.get("title") or "").strip()
            abstract = str(doc.get("abstract") or doc.get("excerpts") or "").strip()
            html_url = str(doc.get("html_url") or "https://www.federalregister.gov").strip()
            if not title or not abstract:
                continue
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_fedreg_{idx}",
                        article=f"Web:FederalRegister ({doc.get('document_number', idx)})",
                        title=title,
                        clause_type="web_fallback",
                        text=abstract[:1400],
                    ),
                    url=html_url,
                    provider="FederalRegister",
                )
            )
        status = "ok" if records else "empty"
        return records, ProviderTrace("FederalRegister", url, status, len(records), trace.latency_ms)

    def _search_arxiv(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        encoded = urllib.parse.quote(query)
        url = f"https://export.arxiv.org/api/query?search_query=all:{encoded}&start=0&max_results=2"
        xml_text, trace = self._fetch_text("arXiv", url)
        if not xml_text:
            return [], trace
        records: List[WebSourceRecord] = []
        try:
            root = ET.fromstring(xml_text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for idx, entry in enumerate(root.findall("atom:entry", ns)[:2], start=1):
                title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
                summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
                link = (entry.findtext("atom:id", "", ns) or "https://arxiv.org").strip()
                if not title or not summary:
                    continue
                records.append(
                    WebSourceRecord(
                        chunk=LegalChunk(
                            chunk_id=f"web_arxiv_{idx}",
                            article=f"Web:arXiv ({title[:40]})",
                            title=title[:120],
                            clause_type="web_fallback",
                            text=summary[:1400],
                        ),
                        url=link,
                        provider="arXiv",
                    )
                )
            status = "ok" if records else "empty"
            return records, ProviderTrace("arXiv", url, status, len(records), trace.latency_ms)
        except ET.ParseError as exc:
            return [], ProviderTrace("arXiv", url, "error", 0, trace.latency_ms, f"XML ParseError: {exc}")

    @staticmethod
    def _decode_ddg_url(raw_href: str) -> str:
        href = html.unescape((raw_href or "").strip())
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://duckduckgo.com" + href
        parsed = urllib.parse.urlparse(href)
        if "duckduckgo.com" in (parsed.netloc or "").lower() and parsed.path.startswith("/l/"):
            qs = urllib.parse.parse_qs(parsed.query)
            uddg = qs.get("uddg")
            if uddg and uddg[0]:
                return urllib.parse.unquote(uddg[0]).strip()
        return href

    @staticmethod
    def _authority_tier_for_url(target_url: str) -> str:
        low = (target_url or "").lower()
        if any(dom in low for dom in HIGH_AUTHORITY_DOMAINS):
            return "authoritative"
        if any(dom in low for dom in REFERENCE_DOMAINS):
            return "reference"
        return "snippet"

    def _search_bing_rss(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        """General live web search via Bing RSS feed."""
        encoded = urllib.parse.quote_plus(query)
        rss_url = f"https://www.bing.com/search?q={encoded}&format=rss"
        xml_text, trace = self._fetch_text("BingWebRSS", rss_url)
        if not xml_text or xml_text.lstrip().startswith("{"):
            return [], ProviderTrace("BingWebRSS", rss_url, "empty" if xml_text else trace.status, 0, trace.latency_ms, trace.error)
        records: List[WebSourceRecord] = []
        try:
            root = ET.fromstring(xml_text)
            for idx, item in enumerate(root.findall(".//item")[:5], start=1):
                title = _clean_html(item.findtext("title") or "")
                link = (item.findtext("link") or "").strip()
                desc = _clean_html(item.findtext("description") or "")
                if not title or not link.startswith(("http://", "https://")):
                    continue
                host = (urllib.parse.urlparse(link).netloc or "").lower().removeprefix("www.")
                body = f"{title} — {desc} (URL: {link})" if desc else f"{title} (URL: {link})"
                records.append(
                    WebSourceRecord(
                        chunk=LegalChunk(
                            chunk_id=f"web_bing_{idx}",
                            article=f"Web:Bing ({host or 'web'})",
                            title=title[:120],
                            clause_type="web_fallback",
                            text=body[:1400],
                        ),
                        url=link,
                        provider="BingWebRSS",
                        authority_tier=self._authority_tier_for_url(link),
                    )
                )
            status = "ok" if records else "empty"
            return records, ProviderTrace("BingWebRSS", rss_url, status, len(records), trace.latency_ms)
        except ET.ParseError as exc:
            return [], ProviderTrace("BingWebRSS", rss_url, "error", 0, trace.latency_ms, f"XML ParseError: {exc}")

    def _search_duckduckgo_html(self, query: str) -> tuple[List[WebSourceRecord], ProviderTrace]:
        """General open-web HTML search via zero-key DuckDuckGo HTML endpoint."""
        encoded = urllib.parse.quote_plus(query)
        url = f"https://html.duckduckgo.com/html/?q={encoded}"
        raw_html, trace = self._fetch_text("DuckDuckGoWeb", url)
        if not raw_html:
            return [], trace
        stripped = raw_html.lstrip()
        if stripped.startswith("{") or "challenge-form" in stripped or "anomaly-modal" in stripped:
            return [], ProviderTrace("DuckDuckGoWeb", url, "empty", 0, trace.latency_ms)

        anchor_pat = re.compile(
            r'<a[^>]*class=["\'][^"\']*result__a[^"\']*["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        snippet_pat = re.compile(
            r'class=["\'][^"\']*result__snippet[^"\']*["\'][^>]*>(.*?)</(?:a|div|span)>',
            re.IGNORECASE | re.DOTALL,
        )
        matches = list(anchor_pat.finditer(raw_html))
        records: List[WebSourceRecord] = []
        for idx, m in enumerate(matches[:4]):
            target_url = self._decode_ddg_url(m.group(1))
            if not target_url.startswith(("http://", "https://")):
                continue
            title = _clean_html(m.group(2))
            if not title:
                continue
            next_start = matches[idx + 1].start() if idx + 1 < len(matches) else min(len(raw_html), m.end() + 2400)
            block = raw_html[m.end() : next_start]
            snip_m = snippet_pat.search(block)
            snippet = _clean_html(snip_m.group(1)) if snip_m else ""
            host = (urllib.parse.urlparse(target_url).netloc or "").lower().removeprefix("www.")
            tier = self._authority_tier_for_url(target_url)
            body = f"{title} — {snippet} (URL: {target_url})" if snippet else f"{title} (URL: {target_url})"
            records.append(
                WebSourceRecord(
                    chunk=LegalChunk(
                        chunk_id=f"web_ddghtml_{len(records) + 1}",
                        article=f"Web:Search ({host or 'web'})",
                        title=title[:120],
                        clause_type="web_fallback",
                        text=body[:1400],
                    ),
                    url=target_url,
                    provider="DuckDuckGoWeb",
                    authority_tier=tier,
                )
            )
            if len(records) >= 3:
                break
        status = "ok" if records else "empty"
        return records, ProviderTrace("DuckDuckGoWeb", url, status, len(records), trace.latency_ms)

    def search_with_report(
        self, query: str, relevance_query: Optional[str] = None
    ) -> tuple[List[RetrievedEvidence], Dict[str, str], WebFallbackReport]:
        """Search free universal web/entity/RDAP/research endpoints and filter weak or off-topic sources."""
        rel_query = (relevance_query or query).strip() or query
        records: List[WebSourceRecord] = []
        traces: List[ProviderTrace] = []
        rejection_reason = ""

        target_domain = extract_domain_name(rel_query) or extract_domain_name(query)
        if (is_domain_registration_query(rel_query) or is_domain_registration_query(query)) and target_domain:
            recs, tr = self._search_rdap_domain(target_domain)
            traces.append(tr)
            records.extend(recs)
            if not recs:
                rejection_reason = (
                    f"Authoritative domain-registration lookup (RDAP) for '{target_domain}' "
                    "returned no verified record."
                )
        else:
            primary_fns = [
                self._search_bing_rss, self._search_duckduckgo_html,
                self._search_wikipedia, self._search_duckduckgo, self._search_wikidata,
            ]
            # A person-search request may name another profile platform while
            # GitHub still provides a useful public identity match.
            if re.search(r"\b(?:github|linkedin)\b", rel_query, re.I):
                primary_fns.append(self._search_github_users)
            if re.search(r"\b(?:latest|news|today|recent|current|202[0-9])\b", rel_query, re.I):
                primary_fns.append(self._search_google_news_rss)
            research_query = bool(re.search(r"\b(?:paper|papers|study|studies|research|scholarly|journal|arxiv)\b", rel_query, re.I))
            us_rules_query = bool(re.search(r"\b(?:federal register|US regulation|U.S. regulation)\b", rel_query, re.I))
            if research_query:
                primary_fns.append(self._search_openalex)
            overall_budget = min(max(float(self.timeout_sec) * 1.8, 3.0), 14.0)
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(primary_fns))
            try:
                future_to_idx = {executor.submit(fn, query): idx for idx, fn in enumerate(primary_fns)}
                done_futs, not_done = concurrent.futures.wait(future_to_idx.keys(), timeout=overall_budget)
                ordered_results: Dict[int, tuple[List[WebSourceRecord], ProviderTrace]] = {}
                for fut in done_futs:
                    idx = future_to_idx[fut]
                    try:
                        ordered_results[idx] = fut.result()
                    except Exception as exc:
                        pname = primary_fns[idx].__name__.replace("_search_", "")
                        ordered_results[idx] = (
                            [],
                            ProviderTrace(pname, "", "error", 0, round(overall_budget * 1000.0, 1), str(exc)),
                        )
                for idx in sorted(ordered_results.keys()):
                    recs, tr = ordered_results[idx]
                    traces.append(tr)
                    records.extend(recs)
                for fut in not_done:
                    fut.cancel()
                    idx = future_to_idx[fut]
                    pname = primary_fns[idx].__name__.replace("_search_", "")
                    traces.append(
                        ProviderTrace(pname, "", "error", 0, round(overall_budget * 1000.0, 1), "Timed out")
                    )
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

            if len(records) < self.max_results and (research_query or us_rules_query):
                secondary_fns = ([self._search_arxiv] if research_query else []) + ([self._search_federal_register] if us_rules_query else [])
                sec_budget = min(overall_budget, 3.5)
                sec_exec = concurrent.futures.ThreadPoolExecutor(max_workers=len(secondary_fns))
                try:
                    sec_futs = {sec_exec.submit(fn, query): idx for idx, fn in enumerate(secondary_fns)}
                    done_sec, not_done_sec = concurrent.futures.wait(sec_futs.keys(), timeout=sec_budget)
                    sec_ordered: Dict[int, tuple[List[WebSourceRecord], ProviderTrace]] = {}
                    for fut in done_sec:
                        idx = sec_futs[fut]
                        try:
                            sec_ordered[idx] = fut.result()
                        except Exception as exc:
                            pname = secondary_fns[idx].__name__.replace("_search_", "")
                            sec_ordered[idx] = (
                                [],
                                ProviderTrace(pname, "", "error", 0, round(overall_budget * 1000.0, 1), str(exc)),
                            )
                    for idx in sorted(sec_ordered.keys()):
                        recs, tr = sec_ordered[idx]
                        traces.append(tr)
                        records.extend(recs)
                    for fut in not_done_sec:
                        fut.cancel()
                finally:
                    sec_exec.shutdown(wait=False, cancel_futures=True)

        safe_records: List[WebSourceRecord] = []
        rejected_unsafe = False
        for rec in records:
            clean_txt, is_safe = sanitize_web_text(rec.chunk.text)
            if not is_safe:
                rejected_unsafe = True
                continue
            cred = compute_web_credibility(rec)
            if cred < 0.35 and rec.provider != "RDAP":
                continue
            cleaned_rec = WebSourceRecord(
                chunk=LegalChunk(
                    chunk_id=rec.chunk.chunk_id,
                    article=rec.chunk.article,
                    title=rec.chunk.title,
                    clause_type=rec.chunk.clause_type,
                    text=clean_txt,
                ),
                url=rec.url,
                provider=rec.provider,
                authority_tier=rec.authority_tier,
            )
            safe_records.append(cleaned_rec)

        scored = [
            (rec, _web_relevance_score(rec, rel_query))
            for rec in safe_records
        ]
        # Drop weak/off-topic records below relevance gate
        relevant = [(rec, sc) for rec, sc in scored if sc > 0.0]
        if rejected_unsafe and not relevant and not rejection_reason:
            rejection_reason = "Web search results were rejected by prompt-injection and credibility sanitization filters."
        elif not records and not rejection_reason and traces and all(t.status == "error" for t in traces):
            rejection_reason = "Live web search endpoints were unreachable or timed out."
        elif records and not relevant and not rejection_reason:
            rejection_reason = "Search results were too weak or off-topic to verify the claim."
        ranked_raw = [
            rec
            for rec, _ in sorted(relevant, key=lambda item: item[1], reverse=True)
        ]
        ranked = _corroborate_records(ranked_raw)[: self.max_results]
        # Expand a few public web results when search snippets omit the requested detail.
        if self.fetcher is default_raw_fetcher:
            from src.web_excerpts import page_excerpt
            from dataclasses import replace
            candidates = [(i, rec) for i, rec in enumerate(ranked[:3])
                          if rec.provider in ("BingWebRSS", "DuckDuckGoWeb", "Wikipedia")]
            expanded = list(ranked)
            if candidates:
                pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates))
                futures = {pool.submit(page_excerpt, rec.url, rel_query, min(self.timeout_sec, 5)): (i, rec)
                           for i, rec in candidates}
                done, pending = concurrent.futures.wait(futures, timeout=min(self.timeout_sec, 5) + 1)
                for future in done:
                    i, rec = futures[future]
                    try:
                        clean, accepted = sanitize_web_text(future.result())
                        if accepted and clean:
                            expanded[i] = replace(rec, chunk=replace(rec.chunk, text=rec.chunk.text[:250] + " " + clean))
                    except (OSError, ValueError):
                        pass
                for future in pending:
                    future.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
            ranked = expanded
            query_terms = content_keywords(rel_query) - WEB_QUERY_NOISE_WORDS
            ranked.sort(key=lambda rec: _web_relevance_score(rec, rel_query) +
                        0.18 * len(query_terms & content_keywords(rec.chunk.title)), reverse=True)

        evidence = [
            RetrievedEvidence(
                chunk=rec.chunk,
                score=round(max(0.03, _web_relevance_score(rec, rel_query)), 4),
                polarity="web_fallback",
            )
            for rec in ranked
        ]
        url_map = {rec.chunk.chunk_id: rec.url for rec in ranked}
        report = WebFallbackReport(
            query_used=query,
            total_hits=len(ranked),
            traces=traces,
            rejection_reason=rejection_reason,
        )
        return evidence, url_map, report

    def search(self, query: str) -> tuple[List[RetrievedEvidence], Dict[str, str]]:
        evidence, url_map, _ = self.search_with_report(query)
        return evidence, url_map
