"""Export Markdown-like answers and summaries to local document formats."""
from __future__ import annotations

import io
import re
from pathlib import Path
from xml.sax.saxutils import escape

MIME_TYPES = {
    "md": "text/markdown; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _lines(text: str):
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)", line)
        level = len(heading.group(1)) if heading else 0
        value = heading.group(2) if heading else line
        value = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), value)
        value = re.sub(r"^[*-]\s+", "• ", value)
        yield level, value


def export_document(text: str, fmt: str) -> bytes:
    if fmt == "md":
        return text.encode("utf-8")
    buffer = io.BytesIO()
    if fmt == "docx":
        from docx import Document
        doc = Document()
        for level, line in _lines(text):
            if level:
                doc.add_heading(line, level=min(level, 4))
            else:
                doc.add_paragraph(line)
        doc.save(buffer)
    elif fmt == "pdf":
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        styles = getSampleStyleSheet()
        font = Path("C:/Windows/Fonts/arial.ttf")
        if font.exists():
            if "CovtrisArial" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("CovtrisArial", str(font)))
            for style in styles.byName.values():
                style.fontName = "CovtrisArial"
        story = []
        for level, line in _lines(text):
            style = styles["Heading1" if level == 1 else "Heading2" if level else "BodyText"]
            story.extend([Paragraph(escape(line), style), Spacer(1, 5)])
        SimpleDocTemplate(buffer).build(story or [Paragraph(" ", styles["BodyText"])])
    else:
        raise ValueError("Choose Markdown, Word or PDF.")
    return buffer.getvalue()
