"""Explain the workspace controls using the running application's configuration."""
from __future__ import annotations

import re


def workspace_settings_answer(query: str, state) -> str | None:
    text = query or ""
    workspace = re.search(r"\bworkspace\s+(?:settings?|configuration|setup)\b|\bsettings?\s+of\s+(?:the\s+)?workspace\b", text, re.I)
    features = re.search(r"\b(?:context tokens|output tokens|local folder|workspace name|save settings|web search by default)\b", text, re.I)
    if not workspace or not (features or re.search(r"\b(?:how|what|best|better|recommend|configure|change|set|mean|setting)\b", text, re.I)):
        return None
    saved = getattr(state, "workspace_settings", {}) or {}
    cfg = state.config
    context = int(saved.get("context_tokens", cfg.num_ctx))
    output = int(saved.get("output_tokens", cfg.max_output_tokens_limit))
    web = bool(saved.get("web_enabled", getattr(cfg, "enable_web_fallback", True)))
    return (
        "For COVTRIS Workspace settings, I recommend starting with **8,192 context tokens** and "
        "**2,048 maximum output tokens** for Qwen3:4b. These are starting values to measure on your device.\n\n"
        f"- **Workspace name:** Choose any convenient label. It does not affect answer quality.\n"
        f"- **Absolute local folder:** Choose a writable folder with enough free space. Existing data is not moved automatically.\n"
        f"- **Context tokens:** More space for conversation and retrieved passages uses more memory. Saved value: **{context:,}**.\n"
        f"- **Maximum output tokens:** Sets a ceiling, not a guaranteed answer length. Saved value: **{output:,}**.\n"
        f"- **Web search by default:** {'On' if web else 'Off'}. Enable it for current information and check the cited sources.\n\n"
        "For longer documents, try 16,384 context and 4,096 output if memory permits. Save and restart "
        "the server if required. Larger limits alone will not fix irrelevant sources or outdated answers."
    )
