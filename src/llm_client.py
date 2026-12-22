"""Zero-dependency LLM and embedding client interfaces for Ollama and offline testing."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
        return True
    return "timed out" in str(exc).lower()


THINK_BLOCK_RE = re.compile(
    r"<(think|thinking|reasoning|scratchpad|analysis)>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_ABBREV_BEFORE_DOT_RE = re.compile(
    r"(?:^|[\s(])(?:\d{1,3}|mr|mrs|ms|dr|prof|st|vs|no|art|sec|u\.s|e\.g|i\.e)$",
    re.IGNORECASE,
)
FINAL_DELIM_RE = re.compile(
    r"(?:^|\n|(?<=[.!?])\s+)\s*(?:\*\*|__)?(?:final\s+answer|final\s+response|approved\s+answer)(?:\*\*|__)?\s*:\s*",
    re.IGNORECASE,
)

META_FIRST_PERSON_PLAN_RE = re.compile(
    r"\b(?:i|we)(?:'(?:ll|m|ve|re)|\s+(?:need|should|must|will|shall|am\s+going|are\s+going|have|ought|want|can\s+now))\s+"
    r"(?:(?:also|definitely|clearly)\s+)?(?:to\s+)?(?:be\s+careful|check|verify|examine|inspect|review|analyze|read|"
    r"determine|state|mention|clarify|emphasize|highlight|offer|suggest|recommend|warn|note|make\s+sure|ensure|"
    r"avoid|craft|draft|format|structure|present|provide|write|answer|respond|focus|ignore|rely|explain|keep|pretend)\b",
    re.IGNORECASE,
)
META_OPENING_DISCOURSE_RE = re.compile(
    r"^(?:(?:okay|ok|alright|hmm+|wait|actually|hold\s+on|now|well|first(?:ly)?|let(?:'s|\s+us|\s+me)|"
    r"to\s+(?:answer|address|respond|summarize)|start\s+(?:immediately|directly)\s+with)\b|"
    r"(?:step|stage)\s+\d+\s*:|step-by-step\s*:|"
    r"(?:output|final|response)\s+structure\s*:|structure\s*:|best\s+approach\s+would\s+be\s*:|"
    r"key\s+limitations\s*(?:&\s*ethics\s+note)?\s*:|key\s+points\s+from\s+the\s+(?:evidence|sources)\s*:|"
    r"(?:thinking|thought)\s+process\s*:|chain\s+of\s+thought\s*:|reasoning\s*:|analysis\s*:|"
    r"draft\s*(?:response|answer)?\s*:|scratchpad\s*:)[\s,:]*",
    re.IGNORECASE,
)
META_SYSTEM_FRAME_RE = re.compile(
    r"\b(?:the\s+user(?:'s\s+(?:question|query|request|prompt)|(?:\s+(?:specifically|just|explicitly))?\s+(?:is|said|asked|asking|asks|wants|claims|requested))|"
    r"user\s+(?:might\s+(?:actually\s+)?(?:want|be\s+asking|need)|seems\s+\w+|did\s+not\s+specify)|"
    r"system\s+prompt|prompt\s+(?:rules?|instructions?)|the\s+instructions?\s+(?:say|says|state|require)|"
    r"(?:my|the)\s+(?:response|answer|task|overview)\s+(?:should|must|will|needs(?:\s+to)?)|output\s+structure|"
    r"final\s+structure\s*:|opening\s+sentence\s+(?:about|stating)|fits\s+within|citation\s+requirement|"
    r"the\s+question\s+(?:seems\s+to\s+be\s+asking|is\s+asking)|"
    r"according\s+to\s+(?:the\s+)?instructions?|"
    r"i\s+(?:do\s+not|don't)\s+have\s+(?:the\s+)?(?:actual\s+)?(?:attached|uploaded)\s+(?:files?|documents?)|"
    r"i\s+(?:need|have)\s+to\s+be\s+careful|"
    r"the\s+most\s+straightforward\s+(?:approach|way)|"
    r"i(?:'ll|\s+will)\s+(?:structure|craft|draft)\s+(?:my\s+)?(?:response|answer)|"
    r"actually\s+rethinking|let\s+me\s+(?:craft|check|re-?read)|"
    r"i\s+should\s+(?:respond|answer|say|mention)|"
    r"i\s+need\s+to\s+answer)\b",
    re.IGNORECASE,
)
META_PLANNING_OUTLINE_RE = re.compile(
    r"(?:^\*(?!\*)[^*\n]{2,90}\*:?"
    r"|(?:^|[.!?]\s+)(?:maybe\s+(?:suggest|mention|try|use|keep)|(?:also\s+)?need\s+to\s+(?:avoid|mention|clarify|state|keep|be\s+transparent)|"
    r"(?:also\s+)?should\s+(?:check|mention|clarify|avoid|state|note)(?:\s+that|\s+spelling|\s+possibility)?|might\s+add\s+(?:a\s+)?note|"
    r"important(?:\s*:|\s+to)\s*(?:must\s+not|emphasize|note|clarify|mention|avoid)|"
    r"better\s+(?:keep|keep\s+it|to\s+keep|avoid|be\s+transparent|not\s+to)|no\s+point\s+pretending|"
    r"this\s+keeps\s+it\s+(?:helpful|grounded|concise|accurate|safe)|this\s+approach\s+avoids\s+fabricated|"
    r"then\s+(?:offer|explain|add|warn|mention|suggest|state|summarize)|"
    r"best\s+approach\s+would\s+be|section\s+for\s+what\s+(?:can|we)|"
    r"let\s+me\s+(?:try\s+writing|draft|write)|let(?:'s|\s+us)\s+(?:write|draft|break|structure)|"
    r"or\s+social\s+media\s+if\s+it(?:'s|\s+is)\s+public)\b"
    r"|(?:→[^→\n]{3,}){2,}"
    r"|\bdefinitely\s+(?:shouldn't|should\s+not)\s+say\b"
    r"|\bpretending\s+to\s+find\b"
    r"|\bstart\s+immediately\s+with\b"
    r"|^i\s+(?:recall|notice\s+the\s+chunk)\b)",
    re.IGNORECASE,
)
META_CONTEXT_INVENTORY_RE = re.compile(
    r"\b(?:(?:looking|checking|scanning|reviewing|examining|analyzing)\s+(?:at|through|over)?\s*(?:(?:each|these|the)\s+)?"
    r"(?:retrieved|provided|live\s+web|above)?\s*(?:evidence|context|passages?|chunks?|snippets?|documents?|sources?|results?|pieces?)|"
    r"we\s+are\s+given\s+(?:a|an|one|the|several|some)\s+(?:live\s+web|retrieved|verified|provided)?\s*(?:source|sources|chunk|chunks|passage|passages|context|evidence)|"
    r"(?:check|verify|inspect|review)\s+(?:each|every|all|the)\s+(?:retrieved|provided)?\s*(?:chunks?|passages?|snippets?|sources?|documents?)|"
    r"(?:check|verify)\s+whether\s+(?:the\s+)?(?:retrieved\s+)?(?:corpus|evidence|context|sources?)\s+(?:covers?|supports?|answers?)|"
    r"(?:none|neither|all|several|both)\s+of\s+the\s+(?:retrieved|provided)?\s*"
    r"(?:evidence|context|passages?|chunks?|snippets?|documents?|sources?|pieces?)\s+"
    r"(?:mention|mentions|contain|contains|discuss|discusses|show|shows|provide|provides|answer|answers|address|addresses))\b",
    re.IGNORECASE,
)
NUMBERED_META_PARA_RE = re.compile(r"^\d+\.\s*\[[^\]]+\]")

WORD_NUMBER_MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1000,
}
WORD_NUMBER_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
}


@dataclass(frozen=True)
class LengthBudgetPlan:
    requested_words: Optional[int]
    needed_output_tokens: int
    needed_num_ctx: int
    target_max_tokens: Optional[int]
    target_num_ctx: int
    effective_output_cap: int
    effective_ctx_cap: int
    feasible: bool
    inability_reason: str = ""


def parse_requested_word_count(query: str) -> Optional[int]:
    """Extract an explicit requested word count (e.g. '2,000 words', '1500-word essay', 'two thousand words')."""
    text = (query or "").strip()
    if not text:
        return None
    range_match = re.search(r"\b(\d[\d,]*)\s*(?:-|to)\s*(\d[\d,]*)\s*[-]?\s*words?\b", text, re.IGNORECASE)
    if range_match:
        hi = int(range_match.group(2).replace(",", ""))
        return hi if hi > 0 else None

    digit_matches = re.findall(r"\b(\d[\d,]*)\s*[-]?\s*words?\b", text, re.IGNORECASE)
    if digit_matches:
        val = max(int(m.replace(",", "")) for m in digit_matches)
        return val if val > 0 else None

    word_match = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty)\s+"
        r"(hundred|thousand)\s*[-]?\s*words?\b",
        text,
        re.IGNORECASE,
    )
    if word_match:
        return WORD_NUMBER_VALUES[word_match.group(1).lower()] * WORD_NUMBER_MULTIPLIERS[word_match.group(2).lower()]
    return None


def plan_requested_length(
    requested_words: Optional[int],
    base_max_tokens: int,
    max_output_tokens_limit: int,
    strict_token_cap: bool,
    base_num_ctx: int,
    max_num_ctx_limit: int,
    prompt_chars: int = 0,
    broad_summary: bool = False,
) -> LengthBudgetPlan:
    """Compute output token and context-window budgets, flagging unachievable length requests explicitly."""
    prompt_tokens_est = max(256, int(prompt_chars / 3.2))
    effective_out_cap = base_max_tokens if strict_token_cap else max(base_max_tokens, max_output_tokens_limit)
    effective_ctx_cap = max(base_num_ctx, max_num_ctx_limit)

    if requested_words is None:
        base_need = 1200 if broad_summary else base_max_tokens
        target_tok = min(base_need, effective_out_cap) if broad_summary else None
        needed_ctx = max(base_num_ctx, prompt_tokens_est + (target_tok or base_max_tokens) + 256)
        return LengthBudgetPlan(
            requested_words=None,
            needed_output_tokens=target_tok or base_max_tokens,
            needed_num_ctx=needed_ctx,
            target_max_tokens=target_tok,
            target_num_ctx=min(needed_ctx, effective_ctx_cap),
            effective_output_cap=effective_out_cap,
            effective_ctx_cap=effective_ctx_cap,
            feasible=True,
        )

    needed_output = int(math.ceil(requested_words * 1.5)) + 160
    needed_ctx = prompt_tokens_est + needed_output + 256
    feasible = (needed_output <= effective_out_cap) and (needed_ctx <= effective_ctx_cap)
    reasons: List[str] = []
    if needed_output > effective_out_cap:
        reasons.append(
            f"requires ~{needed_output} output tokens for {requested_words} words, exceeding the active "
            f"{effective_out_cap}-token output limit"
        )
    if needed_ctx > effective_ctx_cap:
        reasons.append(
            f"requires ~{needed_ctx} total context tokens, exceeding the {effective_ctx_cap}-token num_ctx limit"
        )
    return LengthBudgetPlan(
        requested_words=requested_words,
        needed_output_tokens=needed_output,
        needed_num_ctx=needed_ctx,
        target_max_tokens=min(needed_output, effective_out_cap),
        target_num_ctx=min(max(base_num_ctx, needed_ctx), effective_ctx_cap),
        effective_output_cap=effective_out_cap,
        effective_ctx_cap=effective_ctx_cap,
        feasible=feasible,
        inability_reason="; ".join(reasons),
    )


UNPAIRED_CLOSE_THINK_RE = re.compile(
    r"</(?:think|thinking|reasoning|scratchpad|analysis)>",
    re.IGNORECASE,
)


def strip_thinking(text: str) -> str:
    """Remove Qwen3/LLM XML reasoning tag blocks (<think>, <reasoning>, etc.), including unpaired closing tags."""
    cleaned = THINK_BLOCK_RE.sub("", text or "")
    close_m = UNPAIRED_CLOSE_THINK_RE.search(cleaned)
    if close_m is not None:
        cleaned = cleaned[close_m.end() :]
    return cleaned.strip()


def is_meta_text(segment: str) -> bool:
    """Structural detector for internal planning, prompt narration, and retrieval-inventory meta-text."""
    cleaned = (segment or "").strip()
    if not cleaned:
        return False
    low = cleaned.lower().lstrip()
    if NUMBERED_META_PARA_RE.match(low):
        return True
    if META_OPENING_DISCOURSE_RE.match(low):
        return True
    if META_SYSTEM_FRAME_RE.search(low):
        return True
    if META_PLANNING_OUTLINE_RE.search(cleaned):
        return True
    if META_CONTEXT_INVENTORY_RE.search(low):
        return True
    if META_FIRST_PERSON_PLAN_RE.search(low):
        return True
    return False


def _is_reasoning_paragraph(para: str) -> bool:
    return is_meta_text(para)


def _find_sentence_end(text: str) -> Optional[int]:
    """Locate the end offset of the first real sentence, skipping list prefixes ('1.') and abbreviations."""
    for m in re.finditer(r"[.!?](?:\s+|$)", text):
        punct_idx = m.start()
        if text[punct_idx] == ".":
            prefix = text[:punct_idx]
            if _ABBREV_BEFORE_DOT_RE.search(prefix):
                continue
        return m.end()
    return None


def _split_sentences(text: str) -> List[str]:
    out: List[str] = []
    rest = (text or "").strip()
    while rest:
        end = _find_sentence_end(rest)
        if end is None or end >= len(rest):
            out.append(rest)
            break
        part = rest[:end].strip()
        if part:
            out.append(part)
        rest = rest[end:].strip()
    return out


def _could_still_be_meta_sentence(buf: str) -> bool:
    """Return True while the current sentence buffer has not yet cleared an ending boundary."""
    stripped = buf.lstrip()
    if not stripped:
        return True
    if stripped.startswith("<") and ">" not in stripped and len(stripped) < 16:
        return True
    if len(stripped) < 280 and _find_sentence_end(stripped) is None and "\n" not in stripped:
        return True
    return False


def split_reasoning_and_final_answer(text: str) -> tuple[str, str]:
    """Strip explicit XML thinking blocks and leading meta preambles while keeping the complete RAG answer intact."""
    raw = text or ""
    think_notes: List[str] = []
    for m in re.finditer(r"<(think|thinking|reasoning|scratchpad|analysis)>(.*?)</\1>", raw, re.DOTALL | re.IGNORECASE):
        inner = m.group(2).strip()
        if inner:
            think_notes.append(inner)
    cleaned = strip_thinking(raw)
    if cleaned != raw.strip():
        pre_close = UNPAIRED_CLOSE_THINK_RE.search(THINK_BLOCK_RE.sub("", raw))
        if pre_close is not None and pre_close.group(0):
            prefix_think = THINK_BLOCK_RE.sub("", raw)[: pre_close.start()].strip()
            if prefix_think:
                think_notes.append(prefix_think)
    if not cleaned:
        return "", "\n\n".join(think_notes).strip()

    delim_matches = list(FINAL_DELIM_RE.finditer(cleaned))
    if delim_matches:
        last_m = delim_matches[-1]
        prefix = cleaned[: last_m.start()].strip()
        suffix = cleaned[last_m.end() :].strip()
        prefix_units = [p.strip() for p in re.split(r"\n\s*\n+", prefix) if p.strip()]
        prefix_is_pure_meta = bool(prefix_units) and all(
            all(is_meta_text(s) for s in _split_sentences(p))
            for p in prefix_units
        )
        if suffix and (not prefix or prefix_is_pure_meta):
            notes = list(think_notes) + ([prefix] if prefix else [])
            return suffix, "\n\n".join(notes).strip()
        # Preserve the full answer when substantive content preceded the delimiter; strip only the delimiter label
        if prefix and suffix:
            cleaned = f"{prefix}\n\n{suffix}"
        elif prefix:
            cleaned = prefix

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    removed_meta: List[str] = []

    while len(paragraphs) >= 2 and is_meta_text(paragraphs[0]):
        removed_meta.append(paragraphs.pop(0))

    if paragraphs:
        sents = _split_sentences(paragraphs[0])
        while len(sents) >= 2 and is_meta_text(sents[0]):
            removed_meta.append(sents.pop(0))
        paragraphs[0] = " ".join(sents)

    final_answer = "\n\n".join(p for p in paragraphs if p).strip() or cleaned
    lead_delim = re.match(
        r"^(?:\*\*|__)?(?:final\s+answer|final\s+response|approved\s+answer)(?:\*\*|__)?\s*:\s*",
        final_answer,
        re.IGNORECASE,
    )
    if lead_delim:
        final_answer = final_answer[lead_delim.end() :].strip() or final_answer
    reasoning_parts = list(think_notes) + removed_meta
    return final_answer, "\n\n".join(reasoning_parts).strip()


def stream_clean_answer_tokens(token_iter: Iterator[str], raw_chunks_out: List[str]) -> Iterator[str]:
    """Stream answer tokens while suppressing XML reasoning blocks and meta-text at sentence/paragraph resolution."""
    active_tag: Optional[str] = None
    tag_scan = ""
    buf = ""
    emitted_any = False
    in_meta_list = False
    open_tags = ("think", "thinking", "reasoning", "scratchpad", "analysis")

    def _emit(text: str) -> Optional[str]:
        nonlocal emitted_any
        out = text if emitted_any else text.lstrip("\r\n ")
        if out:
            emitted_any = True
            return out
        return None

    def _pop_complete_unit(text: str) -> Optional[tuple[str, str]]:
        nl2 = text.find("\n\n")
        sent_end = _find_sentence_end(text)
        nl1 = text.find("\n")
        candidates = []
        if nl2 >= 0:
            candidates.append(nl2 + 2)
        elif nl1 >= 0:
            candidates.append(nl1 + 1)
        if sent_end is not None:
            candidates.append(sent_end)
        if not candidates:
            return None
        cut = min(candidates)
        return text[:cut], text[cut:]

    for raw_tok in token_iter:
        if not raw_tok:
            continue
        raw_chunks_out.append(raw_tok)
        tag_scan += raw_tok
        visible_parts: List[str] = []

        while tag_scan:
            if active_tag is not None:
                close_seq = f"</{active_tag}>"
                end_idx = tag_scan.lower().find(close_seq)
                if end_idx >= 0:
                    tag_scan = tag_scan[end_idx + len(close_seq) :]
                    active_tag = None
                else:
                    if len(tag_scan) > len(close_seq) + 4:
                        tag_scan = tag_scan[-(len(close_seq) + 4) :]
                    break
            else:
                low_scan = tag_scan.lower()
                found_pos = -1
                found_tag = ""
                for tname in open_tags:
                    idx = low_scan.find(f"<{tname}>")
                    if idx >= 0 and (found_pos == -1 or idx < found_pos):
                        found_pos = idx
                        found_tag = tname
                if found_pos >= 0:
                    if found_pos > 0:
                        visible_parts.append(tag_scan[:found_pos])
                    tag_scan = tag_scan[found_pos + len(found_tag) + 2 :]
                    active_tag = found_tag
                else:
                    lt_idx = tag_scan.rfind("<")
                    if lt_idx >= 0 and any(f"<{t}>".startswith(low_scan[lt_idx:]) for t in open_tags):
                        if lt_idx > 0:
                            visible_parts.append(tag_scan[:lt_idx])
                        tag_scan = tag_scan[lt_idx:]
                        break
                    visible_parts.append(tag_scan)
                    tag_scan = ""

        piece = "".join(visible_parts)
        if not piece:
            continue

        buf += piece
        while buf:
            delim_m = FINAL_DELIM_RE.search(buf)
            if delim_m is not None:
                before = buf[: delim_m.start()].strip()
                before_is_meta = (not before) or all(is_meta_text(s) for s in _split_sentences(before))
                if not emitted_any and before_is_meta:
                    buf = buf[delim_m.end() :]
                else:
                    sep = "\n\n" if before else ""
                    buf = f"{before}{sep}{buf[delim_m.end() :].lstrip()}"
                continue
            popped = _pop_complete_unit(buf)
            if popped is not None:
                unit, rest = popped
                buf = rest
                unit_stripped = unit.strip()
                if not emitted_any:
                    if in_meta_list:
                        if not unit_stripped:
                            in_meta_list = False
                            continue
                        if re.match(r"^(?:[-*•]|\d+[.)])\s+", unit_stripped):
                            if unit.endswith("\n\n"):
                                in_meta_list = False
                            continue
                        in_meta_list = False
                    if is_meta_text(unit):
                        if unit_stripped.endswith((":", "because:")) and not unit.endswith("\n\n"):
                            in_meta_list = True
                        continue
                if emitted_any and (is_meta_text(unit) or re.search(
                    r"\b(?:step-by-step|let me check|i'll craft|the instructions say|1\.\s*\[|final structure:|"
                    r"best approach would be:|this keeps it helpful|double-checking|should mention that|"
                    r"the user said|the user is asking|the user wants|must not make up)\b",
                    unit.lower(),
                )):
                    continue
                clean_tok = _emit(unit)
                if clean_tok:
                    yield clean_tok
                continue
            if not _could_still_be_meta_sentence(buf) and not is_meta_text(buf):
                if len(buf) >= 280:
                    clean_tok = _emit(buf)
                    buf = ""
                    if clean_tok:
                        yield clean_tok
            break

    if active_tag is None and tag_scan and not tag_scan.lstrip().startswith("<"):
        buf += tag_scan
    if buf:
        delim_m = FINAL_DELIM_RE.search(buf)
        if delim_m is not None:
            before = buf[: delim_m.start()].strip()
            before_is_meta = (not before) or all(is_meta_text(s) for s in _split_sentences(before))
            if not emitted_any and before_is_meta:
                buf = buf[delim_m.end() :]
            else:
                sep = "\n\n" if before else ""
                buf = f"{before}{sep}{buf[delim_m.end() :].lstrip()}"
        if buf and not is_meta_text(buf):
            clean_tok = _emit(buf)
            if clean_tok:
                yield clean_tok
    if not emitted_any:
        fallback_clean, _ = split_reasoning_and_final_answer("".join(raw_chunks_out))
        if fallback_clean and not is_meta_text(fallback_clean):
            yield fallback_clean


def extract_json_object(text: str) -> Dict[str, Any]:
    """Best-effort extraction of a JSON object from model output."""
    cleaned = strip_thinking(text)
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


class LLMBackend(Protocol):
    """Protocol implemented by both live Ollama and deterministic mock backends."""

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        ...

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Iterator[str]:
        ...

    def embed(self, texts: List[str]) -> List[List[float]]:
        ...


class OllamaClient:
    """Pure-stdlib HTTP client for local Ollama chat and embedding endpoints."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        chat_model: str = "qwen3:4b",
        embed_model: str = "nomic-embed-text:latest",
        temperature: float = 0.0,
        max_tokens: int = 512,
        num_ctx: int = 2048,
        keep_alive: str = "10m",
        disable_thinking: bool = True,
        timeout_sec: int = 300,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.disable_thinking = disable_thinking
        self.timeout_sec = timeout_sec
        # Local model requests should reach the local service directly even
        # when the host has a general-purpose HTTP proxy configured.
        host = urllib.parse.urlsplit(self.base_url).hostname
        self._local_opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
                              if host in {"localhost", "127.0.0.1", "::1"} else None)

    def _urlopen(self, request, timeout):
        if self._local_opener is not None:
            return self._local_opener.open(request, timeout=timeout)
        return urllib.request.urlopen(request, timeout=timeout)

    def ping(self, timeout_sec: int = 5) -> List[str]:
        """Verify Ollama is reachable and return available model names."""
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in data.get("models", [])]
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Start Ollama (`ollama serve` or open the Ollama desktop app) and retry."
            ) from exc

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with self._urlopen(req, timeout=self.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if attempt == 0 and exc.code == 500 and "token repeat limit" in body.lower():
                    # A constrained generation can loop at temperature zero.
                    # Retry once with a small sampling temperature.
                    retry_options = dict(payload.get("options") or {})
                    retry_options["temperature"] = max(0.15, float(retry_options.get("temperature", 0)))
                    retry_options["repeat_penalty"] = 1.10
                    data = json.dumps({**payload, "options": retry_options}).encode("utf-8")
                    continue
                raise RuntimeError(f"Ollama HTTP {exc.code} at {url}: {body}") from exc
            except (TimeoutError, socket.timeout, http.client.RemoteDisconnected, ConnectionResetError) as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                raise RuntimeError(
                    f"Ollama request to {url} timed out or reset after {self.timeout_sec}s "
                    f"(increase REQUEST_TIMEOUT_SEC or reduce prompt/token size)."
                ) from exc
            except urllib.error.URLError as exc:
                if _is_timeout_error(exc) and attempt == 0:
                    last_exc = exc
                    continue
                if _is_timeout_error(exc):
                    raise RuntimeError(
                        f"Ollama request to {url} timed out after {self.timeout_sec}s "
                        f"(increase REQUEST_TIMEOUT_SEC or check model load)."
                    ) from exc
                raise RuntimeError(
                    f"Failed to connect to Ollama at {url}. "
                    f"Ensure Ollama is running (`ollama serve`) and models are pulled."
                ) from exc
        raise RuntimeError(f"Ollama request to {url} failed: {last_exc}")

    def _supports_native_thinking(self) -> bool:
        low = (self.chat_model or "").lower()
        return any(tag in low for tag in ("qwen3", "deepseek-r1", "qwq", "gpt-oss"))

    def _build_chat_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        stream: bool,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]:
        # Respect the configured mode on streaming requests too. Previously every
        # Qwen3 stream force-enabled thinking even when DISABLE_THINKING was true,
        # which wasted tokens/latency and could leak planning into the answer.
        use_stream_thinking = bool(
            stream and not json_mode and self._supports_native_thinking() and not self.disable_thinking
        )
        num_predict = max_tokens or self.max_tokens
        ctx = num_ctx or self.num_ctx
        if use_stream_thinking:
            if max_tokens is None:
                num_predict = max(num_predict, 1600)
            ctx = max(ctx, 3072)
        payload: Dict[str, Any] = {
            "model": self.chat_model,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": num_predict,
                "num_ctx": ctx,
                "repeat_penalty": 1.18,
                "repeat_last_n": 128,
                "top_p": 0.9,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if use_stream_thinking:
            payload["think"] = True
        elif self.disable_thinking:
            payload["think"] = False
        if json_mode:
            payload["format"] = "json"
        return payload

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        payload = self._build_chat_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stream=False,
            json_mode=json_mode,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )
        response = self._post_json("/api/chat", payload)
        content = response.get("message", {}).get("content", "")
        return strip_thinking(content)

    def chat_json_schema(self, system_prompt: str, user_prompt: str, schema: dict,
                         max_tokens: int = 800, num_ctx: int = 4096) -> dict:
        """Request a constrained JSON response from Ollama."""
        payload = self._build_chat_payload(system_prompt, user_prompt, stream=False,
                                           max_tokens=max_tokens, num_ctx=num_ctx)
        payload["format"] = schema
        response = self._post_json("/api/chat", payload)
        return extract_json_object(strip_thinking(response.get("message", {}).get("content", "")))

    def generate_structured_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        """Generate the user-facing answer in a single structured response."""
        schema = {"type": "object", "properties": {"answer": {"type": "string"}},
                  "required": ["answer"], "additionalProperties": False}
        try:
            result = self.chat_json_schema(
                system_prompt + "\nReturn the complete user-facing answer in the answer field. Omit drafting notes.",
                user_prompt, schema, max_tokens=max_tokens or self.max_tokens, num_ctx=num_ctx or self.num_ctx,
            )
        except RuntimeError:
            return ""
        value = result.get("answer")
        return value.strip() if isinstance(value, str) else ""

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield incremental answer tokens from Ollama /api/chat."""
        url = f"{self.base_url}/api/chat"
        payload = self._build_chat_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stream=True,
            json_mode=False,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        in_think = False
        emitted_chars = 0
        try:
            with self._urlopen(req, timeout=self.timeout_sec) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    chunk = obj.get("message", {}).get("content", "")
                    if chunk:
                        if "<think>" in chunk:
                            in_think = True
                            chunk = chunk.split("<think>", 1)[0]
                        if "</think>" in chunk:
                            in_think = False
                            chunk = chunk.split("</think>", 1)[-1]
                        if not in_think and chunk:
                            emitted_chars += len(chunk)
                            yield chunk
                    if obj.get("done"):
                        break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "think" in payload and "thinking" in body.lower():
                fallback_payload = dict(payload)
                fallback_payload.pop("think", None)
                req2 = urllib.request.Request(
                    url,
                    data=json.dumps(fallback_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self._urlopen(req2, timeout=self.timeout_sec) as resp2:
                    for raw_line in resp2:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        chunk = obj.get("message", {}).get("content", "")
                        if chunk:
                            emitted_chars += len(chunk)
                            yield chunk
                        if obj.get("done"):
                            break
                return
            raise RuntimeError(f"Ollama stream HTTP {exc.code} at {url}: {body}") from exc
        except (TimeoutError, socket.timeout, http.client.IncompleteRead, http.client.HTTPException) as exc:
            raise RuntimeError(
                f"Ollama stream timed out or was interrupted after {self.timeout_sec}s at {url}."
            ) from exc
        except urllib.error.URLError as exc:
            if _is_timeout_error(exc):
                raise RuntimeError(f"Ollama stream timed out after {self.timeout_sec}s at {url}.") from exc
            raise RuntimeError(f"Failed to stream from Ollama at {url}.") from exc

        # Safety net: if native think=True exhausted num_predict before emitting content, retry once with think=False
        if emitted_chars == 0 and payload.get("think") is True:
            retry_payload = dict(payload)
            retry_payload["think"] = False
            req_retry = urllib.request.Request(
                url,
                data=json.dumps(retry_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._urlopen(req_retry, timeout=self.timeout_sec) as resp_retry:
                for raw_line in resp_retry:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    chunk = obj.get("message", {}).get("content", "")
                    if chunk:
                        yield chunk
                    if obj.get("done"):
                        break

    def embed(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        if not texts:
            return []
        all_vectors: List[List[float]] = []
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            try:
                response = self._post_json(
                    "/api/embed",
                    {"model": self.embed_model, "input": batch, "keep_alive": self.keep_alive},
                )
                embeddings = response.get("embeddings")
                if isinstance(embeddings, list) and len(embeddings) == len(batch):
                    all_vectors.extend(embeddings)
                    continue
            except RuntimeError:
                raise
            except Exception:
                pass

            for text in batch:
                resp = self._post_json(
                    "/api/embeddings",
                    {"model": self.embed_model, "prompt": text, "keep_alive": self.keep_alive},
                )
                all_vectors.append(resp["embedding"])
        return all_vectors


class OpenAICompatibleClient:
    """Zero-dependency client for OpenAI-compatible APIs (Groq, Gemini OpenAI endpoint, Together, etc.)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        chat_model: str,
        embed_model: str = "",
        temperature: float = 0.0,
        max_tokens: int = 640,
        timeout_sec: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.chat_model,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = self._post_json("/chat/completions", payload)
        content = resp["choices"][0]["message"]["content"]
        return strip_thinking(content)

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.chat_model,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    yield delta

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if not self.embed_model:
            return MockLLMClient().embed(texts)
        resp = self._post_json("/embeddings", {"model": self.embed_model, "input": texts})
        return [item["embedding"] for item in resp["data"]]


class MockLLMClient:
    """Deterministic offline backend for unit tests and zero-GPU dry runs."""

    def __init__(
        self,
        chat_handler: Optional[Callable[[str, str, bool], str]] = None,
        embed_dim: int = 64,
        stream_handler: Optional[Callable[[str, str], Iterator[str]]] = None,
    ) -> None:
        self.chat_handler = chat_handler
        self.embed_dim = embed_dim
        self.stream_handler = stream_handler
        self.last_request_options: Dict[str, Any] = {}

    def ping(self) -> bool:
        return True

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        self.last_request_options = {"max_tokens": max_tokens, "num_ctx": num_ctx}
        if self.chat_handler is not None:
            return self.chat_handler(system_prompt, user_prompt, json_mode)
        return json.dumps({"note": "default mock response"}) if json_mode else "Mock response."

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> Iterator[str]:
        self.last_request_options = {"max_tokens": max_tokens, "num_ctx": num_ctx}
        if self.stream_handler is not None:
            yield from self.stream_handler(system_prompt, user_prompt)
            return
        full = self.chat(
            system_prompt,
            user_prompt,
            json_mode=False,
            max_tokens=max_tokens,
            num_ctx=num_ctx,
        )
        for word in full.split(" "):
            yield word + " "

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Deterministic hashed bag-of-words embedding for offline retrieval tests."""
        vectors: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.embed_dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.embed_dim
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors
