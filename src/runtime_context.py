"""Runtime context and conservative checks for time-sensitive questions."""
from __future__ import annotations

from datetime import datetime
import re

from src.retriever import content_keywords

LIVE_CUE = re.compile(
    r"\b(?:currently|today|right now|latest|newest|trending|this (?:week|month|year)|"
    r"up[- ]to[- ]date|as of now|current (?:status|price|news|trends|ranking|standings|date|"
    r"president|prime minister|ceo|chief executive|owner|leader|mayor|governor|minister|"
    r"chair(?:man|person)?|director|monarch|head of state|head of government|version|"
    r"population|weather|exchange rate|stock price|election results))\b", re.I
)
CURRENT_ROLE_QUESTION = re.compile(
    r"^\s*(?:who(?:\s+is|'s|s)|name)\s+(?:the\s+)?(?:president|prime minister|ceo|"
    r"chief executive(?: officer)?|mayor|governor|head of state|head of government)\s+of\b", re.I
)
ROLE_OR_VERSION = re.compile(
    r"\b(?:president|prime minister|ceo|chief executive(?: officer)?|mayor|governor|"
    r"head of state|head of government|version)\b", re.I
)
DATE_QUESTION = re.compile(
    r"^\s*(?:please\s+)?(?:what(?: is|'s|s) (?:the )?(?:current (?:local )?date|date today|today's date|date)|"
    r"what day is (?:it|today))\s*[?!.]*\s*$", re.I
)
DATE_CORRECTION = re.compile(
    r"\b(?:now|today|actually|it.s|it is)\b.*\b20\d{2}\b|\b20\d{2}\b.*\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I
)
IGNORE = set("current currently latest newest today now right trending trend trends week month year "
             "date time tell list online search web internet find live december january february march "
             "april may june july august september october november".split())
TREND_QUERY_RE = re.compile(
    r"\b(?:trend(?:ing|s)?|rank(?:ed|ing|ings)?|most[- ]played|top\s+\d+)\b", re.I
)
TREND_SIGNAL_RE = re.compile(
    r"\b(?:trend(?:ing|s)?|rank(?:ed|ing|ings)?|most[- ]played|top\s+\d+|"
    r"concurrent\s+(?:players|users)|monthly\s+active\s+(?:players|users)|"
    r"daily\s+active\s+(?:players|users)|players?\s+online)\b",
    re.I,
)


def local_now() -> datetime:
    return datetime.now().astimezone()


def date_context() -> str:
    now = local_now()
    return (f"Current local date: {now:%Y-%m-%d (%A)}. Time zone: {now.tzname()}. "
            "Use this date for relative time. Never assume a training cutoff is today's date.")


def is_live_request(query: str) -> bool:
    return bool(LIVE_CUE.search(query or "") or CURRENT_ROLE_QUESTION.search(query or ""))


def date_answer(query: str) -> str | None:
    if DATE_QUESTION.fullmatch(query or ""):
        return f"The current local date is {local_now():%A, %B %d, %Y}."
    return None


def correction_request(query: str, history: list[dict]) -> str | None:
    if not DATE_CORRECTION.search(query or "") or not re.search(
        r"\b(?:now|today|actually|what are you|wrong|telling)\b", query, re.I
    ):
        return None
    for message in reversed(history or []):
        if message.get("role") == "user":
            previous = str(message.get("content", "")).strip()
            if is_live_request(previous):
                return previous
            break
    return None


def relevant_live_source(query: str, item) -> bool:
    def terms(text: str) -> set[str]:
        return {
            (word[:-1] if word.endswith("s") and len(word) > 4 else word)
            for word in content_keywords(text)
            if word not in IGNORE and not word.isdigit()
        }
    requested = terms(query)
    if not requested:
        return False
    raw_source = (item.chunk.title or "") + " " + (item.chunk.text or "")
    source = terms(raw_source)
    role = ROLE_OR_VERSION.search(query or "")
    if role and is_live_request(query):
        title = item.chunk.title or ""
        role_pattern = re.compile(r"\b" + re.escape(role.group()) + r"\b", re.I)
        # A page about a deputy or former officeholder can mention the office
        # repeatedly without establishing who currently holds it.
        if re.search(r"\b(?:deputy|former|acting)\s+" + re.escape(role.group()) + r"\b", title, re.I):
            return False
        current_year = str(local_now().year)
        statements = re.split(r"(?<=[.!?])\s+|[\r\n]+", raw_source)
        current_statement = any(
            role_pattern.search(statement) and (
                re.search(r"\b(?:current|currently|incumbent|latest)\b", statement, re.I)
                or re.search(r"\b" + current_year + r"\b", statement)
            ) for statement in statements
        )
        if not current_statement:
            return False
    if TREND_QUERY_RE.search(query) or re.search(r"\blatest news\b", query, re.I):
        years = re.findall(r"\b20\d{2}\b", query)
        required_year = years[-1] if years else str(local_now().year)
        if not re.search(r"\b" + required_year + r"\b", raw_source):
            return False
        now = local_now()
        year_is_current = required_year == str(now.year)
        month = rf"(?:{re.escape(now.strftime('%B'))}|{re.escape(now.strftime('%b'))})"
        if year_is_current:
            current_period = re.compile(
                rf"(?:\b{month}\s+(?:\d{{1,2}}(?:st|nd|rd|th)?[,]?\s+)?{required_year}\b|"
                rf"\b\d{{1,2}}\s+{month}[.,]?\s+{required_year}\b|"
                rf"\b{required_year}-{now.month:02d}-\d{{1,2}}\b)",
                re.I,
            )
        else:
            current_period = re.compile(rf"\b{required_year}\b")
        statements = re.split(r"(?<=[.!?])\s+|[\r\n;]+", raw_source)
        if not any(
            current_period.search(statement) and TREND_SIGNAL_RE.search(statement)
            for statement in statements
        ):
            return False
    return len(requested & source) >= min(2, len(requested))
