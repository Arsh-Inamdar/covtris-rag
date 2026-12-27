"""Regenerate manuscript figures from the recorded Kaggle CSV files."""

import csv
import math
from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
INK = HexColor("#203447")
TEAL = HexColor("#247e78")
PALE = HexColor("#a8c8c6")
GRID = HexColor("#d9e3e6")


def rows(run, filename):
    path = ROOT / "reports" / "artifacts" / f"{run}-2026-12-22" / filename
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def start(name, size):
    return canvas.Canvas(str(OUT / name), pagesize=size, pageCompression=1)


def label(c, x, y, value, size=9, align="left"):
    c.setFillColor(INK)
    c.setFont("Helvetica", size)
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, value)


def box(c, x, y, w, h, value):
    c.setFillColor(HexColor("#eef5f4"))
    c.setStrokeColor(TEAL)
    c.roundRect(x, y, w, h, 5, fill=1, stroke=1)
    label(c, x + w / 2, y + h / 2 - 3, value, 9, "center")


def arrow(c, x1, y1, x2, y2):
    c.setStrokeColor(INK)
    c.setFillColor(INK)
    c.line(x1, y1, x2, y2)
    angle = math.atan2(y2 - y1, x2 - x1)
    path = c.beginPath()
    path.moveTo(x2, y2)
    for offset in (-0.5, 0.5):
        path.lineTo(x2 - 5 * math.cos(angle + offset), y2 - 5 * math.sin(angle + offset))
    path.close()
    c.drawPath(path, fill=1, stroke=0)


def architecture():
    c = start("architecture.pdf", (270, 150))
    box(c, 100, 125, 70, 20, "Question")
    box(c, 8, 92, 100, 20, "Support search")
    box(c, 162, 92, 100, 20, "Counter search")
    arrow(c, 113, 125, 66, 112)
    arrow(c, 157, 125, 204, 112)
    box(c, 82, 57, 106, 20, "Rank and select")
    arrow(c, 66, 92, 105, 77)
    arrow(c, 204, 92, 165, 77)
    box(c, 82, 29, 106, 20, "Check coverage")
    arrow(c, 135, 57, 135, 49)
    label(c, 135, 9, "Answer, correct premise or abstain", 9, "center")
    arrow(c, 135, 29, 135, 19)
    c.save()


def comparison():
    validation = {r["system"]: float(r["accuracy"]) for r in rows("validation", "combined_metrics.csv")}
    test = {r["system"]: float(r["accuracy"]) for r in rows("test", "combined_metrics.csv")}
    systems = [("Model only", "B0-LLMOnly"), ("FVA style", "FVA-RAG"),
               ("No decomposition", "A1-NoDecomposition"), ("No counter search", "A2-NoCounterEvidence"),
               ("No coverage", "A3-NoCoverage"), ("No claim audit", "A4-NoClaimAudit"),
               ("COVTRIS-RAG", "P1-COVTRIS-RAG")]
    c = start("validation_test.pdf", (470, 235))
    c.setFillColor(PALE)
    c.rect(205, 218, 10, 8, fill=1, stroke=0)
    label(c, 220, 218, "Validation (30)")
    c.setFillColor(TEAL)
    c.rect(325, 218, 10, 8, fill=1, stroke=0)
    label(c, 340, 218, "Test (48)")
    for tick in range(0, 101, 20):
        x = 120 + 3.1 * tick
        c.setStrokeColor(GRID)
        c.line(x, 25, x, 207)
        label(c, x, 11, f"{tick}%", 8, "center")
    for i, (name, key) in enumerate(systems):
        y = 190 - i * 25
        label(c, 113, y - 4, name, 9, "right")
        for value, offset, color in ((validation[key], 2, PALE), (test[key], -8, TEAL)):
            c.setFillColor(color)
            c.rect(120, y + offset, 310 * value, 7, fill=1, stroke=0)
    c.save()


def decisions():
    data = {r["system"]: round(float(r["accuracy"]) * int(r["queries"]))
            for r in rows("test", "combined_metrics.csv")}
    systems = [("BaselineRAG", "BaselineRAG"), ("FVA style", "FVA-RAG"),
               ("No coverage", "A3-NoCoverage"), ("COVTRIS-RAG", "P1-COVTRIS-RAG")]
    c = start("decisions.pdf", (270, 132))
    for i, (name, key) in enumerate(systems):
        y = 105 - i * 28
        label(c, 86, y + 3, name, 8, "right")
        c.setFillColor(TEAL)
        c.rect(92, y, data[key] * 3, 12, fill=1, stroke=0)
        label(c, 97 + data[key] * 3, y + 3, str(data[key]), 8)
    c.save()


def confusion():
    data = {r["expected"]: r for r in rows("test", "combined_confusion_matrices.csv")
            if r["system"] == "P1-COVTRIS-RAG"}
    classes = ["ANSWER", "REFUTE_PREMISE", "ABSTAIN"]
    names = ["Answer", "Refute", "Abstain"]
    c = start("confusion.pdf", (270, 150))
    label(c, 170, 135, "Predicted", 9, "center")
    for j, name in enumerate(names):
        label(c, 101 + j * 54, 119, name, 8, "center")
    for i, expected in enumerate(classes):
        y = 83 - i * 32
        label(c, 70, y + 10, names[i], 9, "right")
        for j, predicted in enumerate(classes):
            value = int(data[expected][predicted])
            c.setFillColor(PALE if i == j else HexColor("#eef1f3"))
            c.rect(76 + j * 54, y, 51, 29, fill=1, stroke=0)
            label(c, 101 + j * 54, y + 10, str(value), 10, "center")
    c.save()


if __name__ == "__main__":
    architecture()
    comparison()
    decisions()
    confusion()
