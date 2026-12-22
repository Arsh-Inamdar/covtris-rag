"""Explain the workspace controls using the running application's configuration."""
from __future__ import annotations

from pathlib import Path
import re

from src.workspace import load_settings


def workspace_settings_answer(query: str, state, history: list[dict] | None = None) -> str | None:
    text = query or ""
    workspace = re.search(
        r"\bworkspace\s+(?:settings?|configuration|setup)\b|\bsettings?\s+of\s+(?:the\s+)?workspace\b",
        text, re.I,
    )
    fields = re.search(r"\b(?:context tokens|output tokens|local folder|workspace name|save settings|web search by default)\b", text, re.I)
    if not workspace and fields:
        for turn in reversed(history or []):
            if turn.get("role") == "user":
                previous = str(turn.get("content", ""))
                workspace = re.search(r"\bworkspace\s+(?:settings?|configuration|setup)\b", previous, re.I)
                break
    if not workspace or not (fields or re.search(
        r"\b(?:how|what|best|better|recommend|configure|change|set|mean|setting)\b", text, re.I
    )):
        return None

    saved = getattr(state, "workspace_settings", {}) or {}
    cfg = state.config
    context = int(cfg.num_ctx)
    output = int(cfg.max_output_tokens_limit)
    web = bool(cfg.enable_web_fallback)
    model = getattr(getattr(state, "backend", None), "chat_model", cfg.chat_model)
    base_output = min(int(cfg.max_tokens), output)
    name = str(saved.get("name", "My workspace"))
    folder = getattr(state, "workspace_folder", None) or saved.get("folder")
    if folder is None:
        folder = Path(cfg.chat_db_path).resolve().parent
    pending = ""
    settings_path = getattr(state, "settings_path", None)
    if settings_path:
        try:
            latest = load_settings(Path(settings_path))
            if latest and latest != saved:
                pending = "\n\nNew settings have been saved. Restart the server to apply them; the values above describe this running session."
        except (OSError, ValueError, TypeError):
            pending = "\n\nThe saved settings could not be read. Check the workspace settings before restarting."

    return (
        f"For **{name}**, the active model is **{model}**. These are the settings loaded by the running server.\n\n"
        f"- **Workspace name:** {name}. This is a label and does not change answer quality.\n"
        f"- **Absolute local folder:** `{folder}`. Choose a writable folder with enough free space. Existing data is not moved automatically.\n"
        f"- **Context tokens:** **{context:,}**. This covers the prompt, conversation and retrieved passages. Higher values can use more memory and time.\n"
        f"- **Maximum output tokens:** **{output:,}**. The current base response budget is **{base_output:,} tokens**. The answer planner may adjust it for the request, but the ceiling does not force a longer answer.\n"
        f"- **Web search by default:** **{'On' if web else 'Off'}**. Enable it for current facts and check the cited sources.\n\n"
        f"Your current **{context:,} context / {output:,} output ceiling** is a starting point for {model}. "
        "If responses are slow or memory is limited, reduce the context first. For long documents, increase it only if the model and device can support it. "
        "Ask for the detail or word count you need. Settings changes take effect after the server restarts."
        + pending
    )
