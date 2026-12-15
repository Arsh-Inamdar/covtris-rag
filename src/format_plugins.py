"""Free pluggable answer-format, anti-repetition, and structure validation plugins."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Protocol, Tuple


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")
CITATION_TAG_RE = re.compile(r"\[[a-zA-Z0-9_:\-]+\]")


@dataclass(frozen=True)
class FormatIssue:
    plugin: str
    severity: str  # "fixed" | "warning" | "info"
    message: str


@dataclass(frozen=True)
class FormatReport:
    passed: bool
    score: float
    has_structure: bool
    repetition_ratio: float
    repetitions_removed: int
    word_count: int
    plugins_run: List[str] = field(default_factory=list)
    issues: List[FormatIssue] = field(default_factory=list)
    grammar_suggestions: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "has_structure": self.has_structure,
            "repetition_ratio": self.repetition_ratio,
            "repetitions_removed": self.repetitions_removed,
            "word_count": self.word_count,
            "plugins_run": list(self.plugins_run),
            "issues": [asdict(i) for i in self.issues],
            "grammar_suggestions": list(self.grammar_suggestions),
        }


class AnswerFormatPlugin(Protocol):
    name: str

    def check_and_repair(self, text: str, decision: str = "ANSWER") -> Tuple[str, List[FormatIssue]]:
        ...


def _token_set(text: str) -> set[str]:
    stripped = CITATION_TAG_RE.sub("", text.lower())
    return {t for t in WORD_TOKEN_RE.findall(stripped) if len(t) > 2}


def compute_repetition_ratio(text: str) -> float:
    """Measure 4-gram duplication ratio in [0.0, 1.0]; lower is cleaner."""
    tokens = WORD_TOKEN_RE.findall(text.lower())
    if len(tokens) < 12:
        return 0.0
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not grams:
        return 0.0
    unique = len(set(grams))
    return round(max(0.0, 1.0 - (unique / len(grams))), 4)


class RepetitionGuardPlugin:
    """Detect and strip exact or near-duplicate lines and looping sentences."""

    name = "RepetitionGuard"

    @staticmethod
    def _is_near_duplicate(candidate: str, seen_sets: List[set[str]]) -> bool:
        c_norm = re.sub(r"\s+", " ", CITATION_TAG_RE.sub("", candidate.lower())).strip()
        if len(c_norm) < 20:
            return False
        c_tokens = _token_set(candidate)
        if len(c_tokens) < 4:
            return False
        for prev in seen_sets:
            union = c_tokens | prev
            if union and (len(c_tokens & prev) / len(union)) >= 0.80:
                return True
        return False

    def check_and_repair(self, text: str, decision: str = "ANSWER") -> Tuple[str, List[FormatIssue]]:
        if not text.strip() or decision == "ABSTAIN":
            return text, []

        issues: List[FormatIssue] = []
        removed = 0
        seen_exact_lines: set[str] = set()
        seen_token_sets: List[set[str]] = []
        out_paragraphs: List[str] = []

        for raw_para in re.split(r"\n{2,}", text.strip()):
            para = raw_para.strip()
            if not para:
                continue

            lines = para.splitlines()
            if len(lines) > 1 and all(
                re.match(r"^\s*(?:[-*•]|\d+\.|#{1,4}\s)", ln) or not ln.strip() for ln in lines
            ):
                kept_lines: List[str] = []
                for ln in lines:
                    norm_ln = re.sub(r"\s+", " ", ln.strip().lower())
                    if not norm_ln:
                        continue
                    is_bullet = bool(re.match(r"^\s*(?:[-*•]|\d+\.)\s+", ln))
                    if is_bullet and (norm_ln in seen_exact_lines or self._is_near_duplicate(ln, seen_token_sets)):
                        removed += 1
                        continue
                    seen_exact_lines.add(norm_ln)
                    tset = _token_set(ln)
                    if len(tset) >= 4:
                        seen_token_sets.append(tset)
                    kept_lines.append(ln.rstrip())
                if kept_lines:
                    out_paragraphs.append("\n".join(kept_lines))
                continue

            # Prose paragraph: inspect sentences
            sentences = SENTENCE_RE.split(para)
            kept_sents: List[str] = []
            for sent in sentences:
                s_clean = sent.strip()
                if not s_clean:
                    continue
                norm_s = re.sub(r"\s+", " ", CITATION_TAG_RE.sub("", s_clean.lower())).strip()
                if (norm_s in seen_exact_lines and len(norm_s) >= 18) or self._is_near_duplicate(
                    s_clean, seen_token_sets
                ):
                    removed += 1
                    continue
                seen_exact_lines.add(norm_s)
                tset = _token_set(s_clean)
                if len(tset) >= 4:
                    seen_token_sets.append(tset)
                kept_sents.append(s_clean)

            if kept_sents:
                out_paragraphs.append(" ".join(kept_sents))

        repaired = "\n\n".join(out_paragraphs).strip() or text.strip()
        if removed > 0:
            issues.append(
                FormatIssue(
                    plugin=self.name,
                    severity="fixed",
                    message=f"Removed {removed} repetitive line(s) or sentence(s).",
                )
            )
        return repaired, issues


class MarkdownStructurePlugin:
    """Validate & normalize clean conversational Markdown formatting (headings, lists, code fences)."""

    name = "MarkdownStructure"

    def check_and_repair(self, text: str, decision: str = "ANSWER") -> Tuple[str, List[FormatIssue]]:
        if not text.strip():
            return text, [FormatIssue(self.name, "warning", "Empty response text.")]

        issues: List[FormatIssue] = []
        cleaned = text.replace("\r\n", "\n").strip()

        # Balance unclosed Markdown code fences
        if cleaned.count("```") % 2 == 1:
            cleaned += "\n```"
            issues.append(FormatIssue(self.name, "fixed", "Closed unclosed markdown code fence."))

        # Normalize excessive blank lines and ensure spacing before headings
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        cleaned = re.sub(r"([^\n])\n(#{2,4}\s+)", r"\1\n\n\2", cleaned)
        # Ensure bullet items starting with `* ` normalize cleanly to `- `
        cleaned = re.sub(r"^(\s*)\*\s+", r"\1- ", cleaned, flags=re.MULTILINE)

        words = len(WORD_TOKEN_RE.findall(cleaned))
        has_heading = bool(re.search(r"^#{2,4}\s+\S+", cleaned, re.MULTILINE))
        has_bullets = bool(re.search(r"^\s*(?:-|\d+\.)\s+\S+", cleaned, re.MULTILINE))
        if words >= 95 and not (has_heading or has_bullets) and decision == "ANSWER":
            issues.append(
                FormatIssue(
                    plugin=self.name,
                    severity="info",
                    message="Long prose response lacks section headings or bullet points.",
                )
            )
        return cleaned, issues


class LanguageToolFreePlugin:
    """Optional free zero-key public LanguageTool API grammar/style format checker."""

    name = "LanguageToolFree"
    ENDPOINT = "https://api.languagetool.org/v2/check"

    def __init__(self, timeout_sec: float = 4.0) -> None:
        self.timeout_sec = timeout_sec

    def inspect(self, text: str) -> Tuple[List[FormatIssue], List[Dict[str, str]]]:
        snippet = text.strip()[:3000]
        if not snippet:
            return [], []
        payload = urllib.parse.urlencode({"text": snippet, "language": "en-US"}).encode("utf-8")
        req = urllib.request.Request(
            self.ENDPOINT,
            data=payload,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "COVTRIS-RAG-FormatPlugin/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return [
                FormatIssue(self.name, "info", f"External LanguageTool check unavailable ({type(exc).__name__}).")
            ], []

        matches = data.get("matches", [])[:6]
        suggestions: List[Dict[str, str]] = []
        for m in matches:
            repls = [str(r.get("value", "")) for r in m.get("replacements", [])[:3] if r.get("value")]
            suggestions.append(
                {
                    "rule": str(m.get("rule", {}).get("id", "")),
                    "message": str(m.get("message", "")),
                    "replacements": ", ".join(repls),
                }
            )
        issues = [
            FormatIssue(
                plugin=self.name,
                severity="info",
                message=f"LanguageTool flagged {len(suggestions)} style/grammar note(s).",
            )
        ] if suggestions else []
        return issues, suggestions


def run_answer_format_plugins(
    answer: str,
    decision: str = "ANSWER",
    enable_external_languagetool: bool = False,
) -> Tuple[str, FormatReport]:
    """Run registered answer-format checker & anti-repetition plugins cleanly."""
    plugins_run: List[str] = []
    all_issues: List[FormatIssue] = []
    current = answer

    rep_plugin = RepetitionGuardPlugin()
    current, rep_issues = rep_plugin.check_and_repair(current, decision=decision)
    plugins_run.append(rep_plugin.name)
    all_issues.extend(rep_issues)

    md_plugin = MarkdownStructurePlugin()
    current, md_issues = md_plugin.check_and_repair(current, decision=decision)
    plugins_run.append(md_plugin.name)
    all_issues.extend(md_issues)

    grammar_notes: List[Dict[str, str]] = []
    if enable_external_languagetool and decision != "ABSTAIN":
        lt_plugin = LanguageToolFreePlugin()
        lt_issues, grammar_notes = lt_plugin.inspect(current)
        plugins_run.append(lt_plugin.name)
        all_issues.extend(lt_issues)

    rep_removed = sum(
        int(m.group(1))
        for iss in rep_issues
        for m in [re.search(r"Removed\s+(\d+)", iss.message)]
        if m
    )
    rep_ratio = compute_repetition_ratio(current)
    word_count = len(WORD_TOKEN_RE.findall(current))
    has_structure = bool(
        re.search(r"^#{2,4}\s+\S+", current, re.MULTILINE)
        or re.search(r"^\s*(?:-|\d+\.)\s+\S+", current, re.MULTILINE)
    )

    score = 1.0 - min(0.45, rep_ratio * 1.4)
    if any(i.severity == "warning" for i in all_issues):
        score -= 0.25
    if word_count >= 95 and not has_structure and decision == "ANSWER":
        score -= 0.12
    score = round(max(0.0, min(1.0, score)), 3)

    passed = score >= 0.70 and not any(i.severity == "warning" for i in all_issues)
    report = FormatReport(
        passed=passed,
        score=score,
        has_structure=has_structure,
        repetition_ratio=rep_ratio,
        repetitions_removed=rep_removed,
        word_count=word_count,
        plugins_run=plugins_run,
        issues=all_issues,
        grammar_suggestions=grammar_notes,
    )
    return current, report
