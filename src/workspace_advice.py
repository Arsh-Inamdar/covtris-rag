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
    model = getattr(getattr(state, "backend", None), "chat_model", cfg.chat_model)
    base_output = min(int(getattr(cfg, "max_tokens", output)), output)
    name = str(saved.get("name", "My workspace"))
    return (
        f"For **{name}**, the active model is **{model}**. These are the settings loaded by the running server:\n\n"
        f"- **Workspace name:** {name}. This is a label and does not change answer quality.\n"
        f"- **Absolute local folder:** Choose a writable folder with enough free space. Existing data is not moved automatically.\n"
        f"- **Context tokens:** The active limit is **{context:,}**. It covers the prompt, conversation, and retrieved passages; higher values can use more memory and time.\n"
        f"- **Maximum output tokens:** The active ceiling is **{output:,}**. The current base response budget is **{base_output:,} tokens**; the answer planner may adjust it for the request, but the ceiling does not force a longer answer.\n"
        f"- **Web search by default:** {'On' if web else 'Off'}. Enable it for current information and check the cited sources.\n\n"
        f"Your current **{context:,} context / {output:,} output ceiling** is a reasonable starting point for {model}; there is no universal best setting. Keep it unless you see slow responses or memory errors. To get a longer answer, ask for the detail or word count you need and make sure the output ceiling can support it. For current facts, web search must find relevant, recent sources; otherwise COVTRIS should say it could not verify them. Settings changes take effect after the server restarts."
    )
