"""Small, bounded helpers for carrying chat context into follow-up RAG queries."""

from __future__ import annotations

import re
from typing import Any, Dict, Sequence


FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:it|that|this|they|them|these|those|same|previous|earlier|above|continue|"
    r"each|both|expand|elaborate|more\s+detail|your\s+answer|you\s+said)\b",
    re.IGNORECASE,
)
ANSWER_REPAIR_RE = re.compile(
    r"\b(?:short|brief|incomplete|cut\s+off|unfinished|too\s+little)\b|"
    r"\b(?:finish|complete|expand|continue)\s+(?:it|that|the\s+answer|your\s+answer)\b|"
    r"\bwhy\b.{0,90}\b(?:answer|reply|response)\b.{0,40}\b(?:short|brief|incomplete)\b|"
    r"\bwhy\s+(?:did|have)\s+you\s+give\b",
    re.IGNORECASE,
)
CONVERSATION_HISTORY_QUERY_RE = re.compile(
    r"\b(?:what|which)\s+(?:was|were|is|are)\s+(?:(?:my|the)\s+)?"
    r"(?:first|second|third|fourth|fifth|sixth|last|previous|earlier|next)\s+(?:question|query|request|message)\b|"
    r"\bwhat\s+did\s+i\s+ask\b|\bwhat\s+have\s+i\s+asked\b|"
    r"\bwhat\s+(?:did|have)\s+we\s+discuss(?:ed)?\b|"
    r"\b(?:chat|conversation)\s+history\b",
    re.IGNORECASE,
)
MULTI_PART_RE = re.compile(
    r"\b(?:each|both|compare|comparison|contrast|difference|differences|versus|vs\.?|"
    r"pros\s+and\s+cons|advantages\s+and\s+disadvantages|and\s+what|what\s+does\s+each|"
    r"explain\s+each|step\s+by\s+step)\b",
    re.IGNORECASE,
)
SOCIAL_GREETING_PHRASES = {
    "hi", "hello", "hey", "hey there", "hi there", "hello there",
    "good morning", "good afternoon", "good evening", "good night",
    "how are you", "how are you doing", "how is it going", "how s it going",
    "what is up", "what s up", "thanks", "thank you", "thanks a lot",
    "thank you so much", "many thanks", "bye", "goodbye", "see you",
    "see you later", "take care", "nice to meet you",
}


def is_social_message(query: str) -> bool:
    """Identify pure greetings/thanks so they can bypass retrieval and verification."""
    normalized = re.sub(r"[^a-z\s]", " ", (query or "").lower())
    normalized = re.sub(r"\bhow s\b", "how is", normalized)
    normalized = re.sub(r"\bwhat s\b", "what is", normalized)
    normalized = re.sub(r"\bwhats\b", "what is", normalized)
    normalized = re.sub(r"\bhows\b", "how is", normalized)
    normalized = " ".join(normalized.split())
    if normalized in SOCIAL_GREETING_PHRASES:
        return True

    # Common short greeting + check-in combinations, while avoiding interception
    # of a real question that happens to begin with "hi" or "hello".
    greeting_prefixes = ("hi ", "hey ", "hello ", "hi there ", "hey there ", "hello there ")
    tails = {"how are you", "how are you doing", "what is up", "how is it going"}
    return any(normalized.startswith(prefix) and normalized[len(prefix):] in tails for prefix in greeting_prefixes)


def is_answer_repair_query(query: str) -> bool:
    text = query or ""
    return bool(
        re.search(r"\b(?:why did you (?:stop|quit)|you (?:stopped|cut off)|"
                  r"(?:answer|response|reply) (?:was|is|got) (?:cut off|incomplete|short|brief)|"
                  r"(?:finish|complete|continue|expand) (?:your |the )?(?:answer|response|reply)|"
                  r"(?:continue|expand) (?:it|that)|why did you give (?:a |such a )?short)\b",
                  text, re.IGNORECASE)
        or re.fullmatch(r"\s*(?:more detail|explain more|continue|finish it)\s*[.!?]*", text, re.IGNORECASE)
    )


def is_contextual_shorthand(query: str) -> bool:
    """Identify a follow-up that needs the preceding topic to be intelligible."""
    return bool(re.search(
        r"\b(?:define|explain|describe|give|show|compare|elaborate on)\s+"
        r"(?:all (?:three|four|five|of them)|each(?: one| of them)?|them|those|these|it|that)\b",
        query or "", re.IGNORECASE,
    ))


def resolve_request_with_history(query: str, messages: Sequence[Dict[str, Any]] | None) -> str | None:
    if not messages or not (is_answer_repair_query(query) or is_contextual_shorthand(query)):
        return None
    topic = ""
    for message in messages:
        if str(message.get("role", "")).lower() != "user":
            continue
        content = str(message.get("content", "")).strip()
        if not content or is_social_message(content) or is_answer_repair_query(content):
            continue
        if topic and is_contextual_shorthand(content):
            topic = f"{topic}\nFollow-up request: {content}"[:1800]
        else:
            topic = content[:1200]
    if not topic:
        return None
    return topic if is_answer_repair_query(query) else f"{topic}\nFollow-up request: {query}"[:2200]


def is_conversation_history_query(query: str) -> bool:
    """Detect questions whose answer should come from this chat, not the document corpus."""
    return bool(CONVERSATION_HISTORY_QUERY_RE.search(query or ""))


def answer_exact_history_query(query: str, messages: Sequence[Dict[str, Any]] | None) -> str | None:
    """Resolve explicit ordinal lookups against the user's actual messages."""
    match = re.search(
        r"\b(?:what|which)\s+(?:was|were|is|are)\s+(?:(?:my|the)\s+)?"
        r"(first|second|third|fourth|fifth|sixth|last|previous)\s+(question|query|request|message)\b",
        query or "", re.IGNORECASE,
    )
    if not match:
        return None
    ordinal, kind = (part.lower() for part in match.groups())
    turns = [
        str(message.get("content", "")).strip()
        for message in (messages or [])
        if str(message.get("role", "")).lower() == "user" and str(message.get("content", "")).strip()
    ]
    selected = turns if kind == "message" else [turn for turn in turns if not is_social_message(turn)]
    numbers = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
    index = len(selected) if ordinal in {"last", "previous"} else numbers[ordinal]
    if index < 1 or index > len(selected):
        label = ("user message" if len(selected) == 1 else "user messages") if kind == "message" else (
            "substantive request" if len(selected) == 1 else "substantive requests"
        )
        response = f"I can see {len(selected)} earlier {label} in this chat, so I can't identify your {ordinal} {kind}."
        if kind != "message" and 0 < index <= len(turns):
            response += f' Your {ordinal} user message was “{turns[index - 1]}”'
        return response
    if kind != "message" and 0 < index <= len(turns) and turns[index - 1] != selected[index - 1]:
        return (
            f'Your {ordinal} user message was “{turns[index - 1]}”. '
            f'Your {ordinal} substantive {kind} was “{selected[index - 1]}”'
        )
    return f'Your {ordinal} {kind} was “{selected[index - 1]}”'


_CONTEXT_STOP_WORDS = {
    "about", "after", "again", "also", "answer", "can", "could", "describe", "does",
    "each", "explain", "for", "from", "give", "how", "into", "more", "please", "same",
    "should", "tell", "that", "the", "their", "them", "then", "there", "these", "this",
    "those", "what", "when", "where", "which", "who", "why", "with", "would",
}


def is_contextual_followup(query: str, messages: Sequence[Dict[str, Any]] | None = None) -> bool:
    if is_answer_repair_query(query) or bool(FOLLOWUP_CUE_RE.search(query or "")):
        return True

    def topic_terms(text: str) -> set[str]:
        terms = {
            token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text)
            if token.lower() not in _CONTEXT_STOP_WORDS
        }
        for token in list(terms):
            if token.endswith("s") and len(token) > 4 and token not in {"chess", "class", "news", "analysis"}:
                terms.add(token[:-1])
        return terms

    query_terms = topic_terms(query or "")
    if not query_terms or not messages:
        return False
    recent_text = " ".join(
        str(message.get("content", ""))
        for message in list(messages)[-4:]
        if str(message.get("role", "")).lower() in {"user", "assistant"}
    )
    recent_terms = topic_terms(recent_text)
    # A short topical continuation such as "explain the special moves" may omit
    # pronouns entirely; shared topic terms in the last few turns catch that case.
    shared_terms = query_terms & recent_terms
    return len(shared_terms) >= (1 if len(query_terms) <= 5 else 2)


def is_multi_part_query(query: str) -> bool:
    text = query or ""
    return text.count("?") > 1 or bool(MULTI_PART_RE.search(text))


def previous_user_request(messages: Sequence[Dict[str, Any]] | None) -> str:
    for message in reversed(messages or []):
        if str(message.get("role", "")).lower() != "user":
            continue
        content = str(message.get("content", "")).strip()
        if content and not is_answer_repair_query(content):
            return content[:1200]
    return ""


def format_conversation_history(
    messages: Sequence[Dict[str, Any]] | None,
    max_messages: int = 4,
    max_chars: int = 2600,
) -> str:
    """Format only recent user/assistant text; omit stored evidence and internal fields."""
    selected = [
        (str(message.get("role", "")).lower(), str(message.get("content", "")).strip())
        for message in (messages or [])
        if str(message.get("role", "")).lower() in {"user", "assistant"}
        and str(message.get("content", "")).strip()
    ][-max_messages:]
    lines: list[str] = []
    for role, content in selected:
        if len(content) > 900:
            content = content[:897].rstrip() + "..."
        lines.append(f"{role.title()}: {content}")
    rendered = "\n".join(lines)
    if len(rendered) <= max_chars:
        return rendered
    return rendered[-max_chars:]


def format_user_turn_history(
    messages: Sequence[Dict[str, Any]] | None,
    max_turns: int = 12,
    max_chars: int = 6000,
    query: str = "",
) -> str:
    """Render prior user turns in order for precise chat-history questions."""
    all_turns = [
        (idx, str(message.get("content", "")).strip())
        for idx, message in enumerate(
            (m for m in (messages or []) if str(m.get("role", "")).lower() == "user"),
            start=1,
        )
        if str(message.get("content", "")).strip()
    ]
    if not all_turns:
        return "(No earlier user messages are available in this conversation.)"
    ordinal = re.search(r"\b(first|second|third|fourth|fifth|sixth)\b", query or "", re.IGNORECASE)
    ordinal_index = {
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    }
    if ordinal:
        needed = max(6, ordinal_index[ordinal.group(1).lower()] + 3)
        turns = all_turns[: min(max_turns, needed)]
    else:
        turns = all_turns[-max_turns:]
    lines = []
    for idx, content in turns:
        if len(content) > 450:
            content = content[:447].rstrip() + "..."
        lines.append(f"User turn {idx}: {content}")
    rendered = "\n".join(lines)
    if len(rendered) <= max_chars:
        return rendered
    return rendered[-max_chars:]
