"""Runtime context and conservative checks for time-sensitive questions."""
from __future__ import annotations

from datetime import datetime
import re

from src.retriever import content_keywords

LIVE_CUE = re.compile(
    r"\b(?:currently|today|right now|latest|newest|trending|this (?:week|month|year)|"
    r"up[- ]to[- ]date|as of now|current (?:status|price|news|trends|ranking|standings|date))\b", re.I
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


def local_now() -> datetime:
    return datetime.now().astimezone()


def date_context() -> str:
    now = local_now()
    return (f"Current local date: {now:%Y-%m-%d (%A)}. Time zone: {now.tzname()}. "
            "Use this date for relative time. Never assume a training cutoff is today's date.")


def is_live_request(query: str) -> bool:
    return bool(LIVE_CUE.search(query or ""))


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
    if re.search(r"\b(?:trending|trends|latest news)\b", query, re.I):
        years = re.findall(r"\b20\d{2}\b", query)
        required_year = years[-1] if years else str(local_now().year)
        if not re.search(r"\b" + required_year + r"\b", raw_source):
            return False
        if not re.search(r"\b(?:trend(?:ing|s)?|popular|rank(?:ed|ing|ings)?|charts?|most played|players|top)\b",
                         raw_source, re.I):
            return False
    return len(requested & source) >= min(2, len(requested))
