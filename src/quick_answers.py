"""Deterministic responses for assistant identity and bounded arithmetic."""

from __future__ import annotations

import ast
import operator
import re
from decimal import Decimal, localcontext
from fractions import Fraction


def is_identity_question(query: str) -> bool:
    text = re.sub(r"[^a-z\s]", " ", (query or "").lower())
    text = " ".join(text.split())
    text = re.sub(r"^(?:(?:ok|okay|hi|hello|please)\s+)+", "", text)
    return bool(re.fullmatch(
        r"(?:(?:(?:can|could|would|will) you (?:please )?)?(?:tell me|say) )?"
        r"(?:what(?: is| s|s) your name|your name|who are you|what model are you(?: using)?)"
        r"(?: please)?", text
    ))


def identity_answer(model: str) -> str:
    return f"I'm COVTRIS, an AI research assistant. This workspace is using {model or 'the configured local model'}."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}
_NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"


def _evaluate(expression: str) -> Fraction:
    tree = ast.parse(expression, mode="eval")
    if len(list(ast.walk(tree))) > 50:
        raise ValueError("Expression is too long")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right) > 12):
                raise ValueError("Exponent is outside the supported range")
            value = _OPS[type(node.op)](left, int(right) if isinstance(node.op, ast.Pow) else right)
        else:
            raise ValueError("Unsupported expression")
        if value.numerator.bit_length() > 256 or value.denominator.bit_length() > 256:
            raise ValueError("Result is outside the supported range")
        return value

    return visit(tree.body)


def _display(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    with localcontext() as context:
        context.prec = 14
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
    return f"{value.numerator}/{value.denominator} (approximately {decimal})"


def try_calculate(query: str) -> str | None:
    """Calculate only complete arithmetic requests using a restricted grammar."""
    text = (query or "").strip().lower().rstrip("?.!").strip()
    if len(text) > 220:
        return None
    text = re.sub(r"^(?:(?:ok|okay|please)\s+)+", "", text)
    text = re.sub(r"^(?:what(?:\s+is|\s+are)?|calculate|compute|solve)\s+", "", text)
    if not re.search(r"\d", text):
        return None
    replacements = (
        (r"\b(?:and\s+)?then\s+(?:the\s+)?(?:answer|result)(?:\s+is|\s+to\s+be|s)?\s*", " THEN "),
        (r"\b(?:divided\s+by|over)\b", "/"),
        (r"\b(?:multiplied\s+by|times)\b", "*"),
        (r"\bplus\b", "+"), (r"\bminus\b", "-"),
        (r"\b(?:and\s+)?then\b", " THEN "),
        (r"\b(?:the\s+)?(?:answer|result)(?:\s+is|\s+to\s+be|s)?\s*", ""),
        (r"(?:\bpercent|%)\s+of\b", "/100 *"),
        (r"\bpercent\b|%", "/100"),
        (r"×", "*"), (r"÷", "/"), (r"\^", "**"),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)
    parts = [part.strip() for part in text.split(" THEN ") if part.strip()]
    if not parts:
        return None
    try:
        if len(parts) == 1:
            if not re.fullmatch(r"[\d\s.+*/()\-]+", parts[0]) or not re.search(r"[+*/\-]", parts[0]):
                return None
            return f"{parts[0]} = {_display(_evaluate(parts[0]))}."
        value = _evaluate(parts[0]) if re.fullmatch(r"[\d\s.+*/()\-]+", parts[0]) else None
        if value is None:
            return None
        steps = [f"{parts[0]} = {_display(value)}"]
        for part in parts[1:]:
            if re.fullmatch(_NUMBER + r"\s*/100", part):
                value *= _evaluate(part)
                steps.append(f"Take {part.split('/')[0].strip()}% of the result = {_display(value)}")
            elif re.fullmatch(r"[*/+\-]\s*" + _NUMBER, part):
                value = _evaluate(f"({value.numerator}/{value.denominator}){part}")
                steps.append(f"Apply {part} = {_display(value)}")
            else:
                return None
        return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1)) + f"\n\nResult: {_display(value)}."
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
