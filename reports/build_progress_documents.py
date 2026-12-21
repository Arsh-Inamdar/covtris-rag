"""Build styled DOCX and PDF versions of the progress report and working paper."""

from pathlib import Path
import re

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ROOT / "reports" / "COVTRIS_RAG_Progress_Report_2026-12-16.md",
    ROOT / "paper" / "COVTRIS_RAG_Temporary_Research_Paper_2026-12-16.md",
]


def shade(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    node = OxmlElement("w:shd")
    node.set(qn("w:fill"), fill)
    props.append(node)


def inline_docx(paragraph, text):
    pattern = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)")
    pos = 0
    for match in pattern.finditer(text):
        if match.start() > pos:
            paragraph.add_run(text[pos:match.start()])
        token = match.group()
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2]); run.bold = True
        elif token.startswith("*"):
            run = paragraph.add_run(token[1:-1]); run.italic = True
        else:
            run = paragraph.add_run(token[1:-1]); run.font.name = "Consolas"; run.font.size = Pt(9)
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def parse_source(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0].removeprefix("# ").strip()
    subtitle = lines[1].removeprefix("## ").strip()
    body = lines[2:]
    while body and not body[0].strip(): body.pop(0)
    if body and body[0].startswith("**"):
        meta = body.pop(0).replace("**", "").strip()
        while body and not body[0].strip(): body.pop(0)
    else:
        meta = ""
    return title, subtitle, meta, body


def set_doc_defaults(doc):
    section = doc.sections[0]
    section.top_margin = Inches(.72); section.bottom_margin = Inches(.67)
    section.left_margin = Inches(.82); section.right_margin = Inches(.82)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"; normal.font.size = Pt(10)
    normal.font.color.rgb = RGBColor(42, 52, 64)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size, color in [("Title",27,(20,48,68)),("Subtitle",13,(22,126,133)),
                              ("Heading 1",16,(20,72,88)),("Heading 2",12,(18,119,128))]:
        style=doc.styles[name]; style.font.name="Arial"; style.font.size=Pt(size)
        style.font.color.rgb=RGBColor(*color); style.font.bold=name!="Subtitle"
    header=section.header.paragraphs[0]
    header.text="COVTRIS-RAG  |  WORKING DOCUMENT"; header.runs[0].font.size=Pt(8)
    header.runs[0].font.bold=True; header.runs[0].font.color.rgb=RGBColor(22,126,133)
    footer=section.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Page ")
    field=OxmlElement("w:fldSimple"); field.set(qn("w:instr"),"PAGE"); footer._p.append(field)


def add_cover(doc, title, subtitle, meta, is_paper):
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(95); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(title); r.bold=True; r.font.size=Pt(28); r.font.color.rgb=RGBColor(20,48,68)
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(subtitle); r.font.size=Pt(14); r.font.color.rgb=RGBColor(22,126,133)
    p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(28); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run(meta or "16 December 2026"); r.font.size=Pt(10); r.font.color.rgb=RGBColor(90,100,110)
    if is_paper:
        p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(58); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        r=p.add_run("Prepared from repository state and recorded pilot artifacts.\nPreliminary findings only; no final performance claim is made.")
        r.italic=True; r.font.size=Pt(10); r.font.color.rgb=RGBColor(75,88,100)
    doc.add_page_break()


def add_table_docx(doc, lines):
    rows=[]
    for line in lines:
        cells=[c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?",c) for c in cells): continue
        rows.append(cells)
    if not rows: return
    n=max(map(len,rows)); table=doc.add_table(rows=1,cols=n); table.style="Table Grid"
    table.alignment=WD_TABLE_ALIGNMENT.CENTER
    for j,text in enumerate(rows[0]):
        c=table.rows[0].cells[j]; c.text=text; shade(c,"174C5A")
        for run in c.paragraphs[0].runs: run.bold=True; run.font.color.rgb=RGBColor(255,255,255); run.font.size=Pt(8.5)
    for i,row in enumerate(rows[1:]):
        cells=table.add_row().cells
        for j in range(n):
            text=row[j] if j<len(row) else ""; cells[j].text=text
            if i%2: shade(cells[j],"EDF4F5")
            for p in cells[j].paragraphs:
                p.paragraph_format.space_after=Pt(1)
                for run in p.runs: run.font.size=Pt(8.3)
    doc.add_paragraph()


def build_docx(path):
    title, subtitle, meta, lines=parse_source(path)
    doc=Document(); set_doc_defaults(doc)
    if "Progress_Report" in path.name:
        normal=doc.styles["Normal"]; normal.font.size=Pt(9.5)
        normal.paragraph_format.space_after=Pt(4); normal.paragraph_format.line_spacing=1.08
    add_cover(doc,title,subtitle,meta,"Temporary" in title or "Temporary" in meta)
    i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line=="<!-- PAGE BREAK -->": doc.add_page_break(); i+=1; continue
        if line.startswith("|"):
            tbl=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i]); i+=1
            add_table_docx(doc,tbl); continue
        if line.startswith("### "):
            doc.add_heading(line[4:],level=2); i+=1; continue
        if line.startswith("## "):
            doc.add_heading(line[3:],level=1); i+=1; continue
        if line.startswith(">"):
            chunks=[]
            while i<len(lines) and lines[i].strip().startswith(">"):
                chunks.append(lines[i].strip().lstrip("> ")); i+=1
            p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.22); p.paragraph_format.right_indent=Inches(.18)
            p.paragraph_format.space_before=Pt(4); p.paragraph_format.space_after=Pt(8)
            inline_docx(p," ".join(chunks))
            for r in p.runs: r.italic=True; r.font.color.rgb=RGBColor(30,82,91)
            continue
        if line.startswith("- "):
            while i<len(lines) and lines[i].strip().startswith("- "):
                p=doc.add_paragraph(style="List Bullet"); inline_docx(p,lines[i].strip()[2:]); p.paragraph_format.space_after=Pt(3); i+=1
            continue
        if re.match(r"\d+\. ",line):
            while i<len(lines) and re.match(r"\s*\d+\. ",lines[i]):
                item=re.sub(r"^\s*\d+\. ","",lines[i]); p=doc.add_paragraph(style="List Number"); inline_docx(p,item); p.paragraph_format.space_after=Pt(3); i+=1
            continue
        chunks=[line]; i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(("#","|",">","- ")) and not re.match(r"\s*\d+\. ",lines[i]):
            chunks.append(lines[i].strip()); i+=1
        p=doc.add_paragraph(); inline_docx(p," ".join(chunks))
    out=path.with_suffix(".docx"); doc.save(out); return out


def pdf_markup(text):
    text=text.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
    text=re.sub(r"\*\*(.+?)\*\*",r"<b>\1</b>",text)
    text=re.sub(r"\*(.+?)\*",r"<i>\1</i>",text)
    text=re.sub(r"`(.+?)`",r"<font name='Courier'>\1</font>",text)
    return text


def pdf_styles():
    return {
        "body":ParagraphStyle("body",fontName="ArialDoc",fontSize=9.2,leading=12.8,textColor=colors.HexColor("#2A3440"),spaceAfter=6),
        "h1":ParagraphStyle("h1",fontName="ArialDoc-Bold",fontSize=15,leading=18,textColor=colors.HexColor("#144858"),spaceBefore=12,spaceAfter=5,keepWithNext=True),
        "h2":ParagraphStyle("h2",fontName="ArialDoc-Bold",fontSize=11.5,leading=14,textColor=colors.HexColor("#127780"),spaceBefore=8,spaceAfter=4,keepWithNext=True),
        "quote":ParagraphStyle("quote",fontName="ArialDoc",fontSize=9.1,leading=12.6,textColor=colors.HexColor("#1E525B"),leftIndent=14,rightIndent=10,spaceBefore=5,spaceAfter=8),
        "cell":ParagraphStyle("cell",fontName="ArialDoc",fontSize=7.25,leading=9.1,textColor=colors.HexColor("#28343E"),spaceAfter=0),
        "cellhead":ParagraphStyle("cellhead",fontName="ArialDoc-Bold",fontSize=7.5,leading=9,textColor=colors.white,spaceAfter=0),
    }


def pdf_table(lines, styles):
    rows=[]
    for line in lines:
        cells=[c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?",c) for c in cells): continue
        rows.append(cells)
    if not rows: return Spacer(1,1)
    n=len(rows[0]); widths=[7.0*inch/n]*n
    if n==2: widths=[1.65*inch,5.35*inch]
    if n==3: widths=[1.1*inch,2.45*inch,3.45*inch]
    data=[]
    for i,row in enumerate(rows):
        sty=styles["cellhead"] if i==0 else styles["cell"]
        data.append([Paragraph(pdf_markup(x),sty) for x in row])
    table=Table(data,colWidths=widths,repeatRows=1,hAlign="LEFT")
    cmds=[("BACKGROUND",(0,0),(-1,0),colors.HexColor("#174C5A")),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#CBD7DA")),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),5),("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]
    for i in range(2,len(rows),2): cmds.append(("BACKGROUND",(0,i),(-1,i),colors.HexColor("#EDF4F5")))
    table.setStyle(TableStyle(cmds)); return table


def page_decor(canvas, doc):
    w,h=letter; canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8E2E5")); canvas.setLineWidth(.5); canvas.line(.78*inch,h-.52*inch,w-.78*inch,h-.52*inch)
    canvas.setFont("ArialDoc-Bold",7.5); canvas.setFillColor(colors.HexColor("#167E85")); canvas.drawString(.82*inch,h-.42*inch,"COVTRIS-RAG  |  WORKING DOCUMENT")
    canvas.setFont("ArialDoc",7.5); canvas.setFillColor(colors.HexColor("#65727D")); canvas.drawRightString(w-.82*inch,.4*inch,f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(path):
    title,subtitle,meta,lines=parse_source(path); styles=pdf_styles()
    if "Progress_Report" in path.name:
        styles["body"].fontSize=8.9; styles["body"].leading=11.3; styles["body"].spaceAfter=3.5
    title_style=ParagraphStyle("title",fontName="ArialDoc-Bold",fontSize=25,leading=30,textColor=colors.HexColor("#143044"),alignment=TA_CENTER)
    sub_style=ParagraphStyle("sub",fontName="ArialDoc",fontSize=13,leading=17,textColor=colors.HexColor("#167E85"),alignment=TA_CENTER)
    date_style=ParagraphStyle("date",fontName="ArialDoc",fontSize=9.5,leading=13,textColor=colors.HexColor("#5A646E"),alignment=TA_CENTER)
    story=[Spacer(1,1.55*inch),Paragraph(pdf_markup(title),title_style),Spacer(1,.18*inch),Paragraph(pdf_markup(subtitle),sub_style),Spacer(1,.32*inch),Paragraph(pdf_markup(meta),date_style)]
    if "Temporary" in title or "Temporary" in meta:
        story += [Spacer(1,.85*inch),Paragraph("Prepared from repository state and recorded pilot artifacts.<br/>Preliminary findings only; no final performance claim is made.",date_style)]
    story.append(PageBreak()); i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line=="<!-- PAGE BREAK -->": story.append(PageBreak()); i+=1; continue
        if line.startswith("|"):
            tbl=[]
            while i<len(lines) and lines[i].strip().startswith("|"): tbl.append(lines[i]); i+=1
            story.extend([pdf_table(tbl,styles),Spacer(1,7)]); continue
        if line.startswith("### "): story.append(Paragraph(pdf_markup(line[4:]),styles["h2"])); i+=1; continue
        if line.startswith("## "): story.append(Paragraph(pdf_markup(line[3:]),styles["h1"])); i+=1; continue
        if line.startswith(">"):
            chunks=[]
            while i<len(lines) and lines[i].strip().startswith(">"):
                chunks.append(lines[i].strip().lstrip("> ")); i+=1
            story.append(Paragraph(pdf_markup(" ".join(chunks)),styles["quote"])); continue
        if line.startswith("- ") or re.match(r"\d+\. ",line):
            numbered=bool(re.match(r"\d+\. ",line)); items=[]
            while i<len(lines) and (lines[i].strip().startswith("- ") if not numbered else bool(re.match(r"\s*\d+\. ",lines[i]))):
                item=re.sub(r"^\s*(?:- |\d+\. )","",lines[i].strip())
                items.append(ListItem(Paragraph(pdf_markup(item),styles["body"]),leftIndent=9)); i+=1
            story.append(ListFlowable(items,bulletType="1" if numbered else "bullet",leftIndent=17,bulletFontName="ArialDoc",bulletFontSize=8,spaceAfter=5)); continue
        chunks=[line]; i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(("#","|",">","- ")) and not re.match(r"\s*\d+\. ",lines[i]):
            chunks.append(lines[i].strip()); i+=1
        story.append(Paragraph(pdf_markup(" ".join(chunks)),styles["body"]))
    out=path.with_suffix(".pdf")
    doc=SimpleDocTemplate(str(out),pagesize=letter,rightMargin=.78*inch,leftMargin=.78*inch,topMargin=.68*inch,bottomMargin=.62*inch,title=title,author="COVTRIS-RAG project")
    doc.build(story,onFirstPage=page_decor,onLaterPages=page_decor)
    return out


font_dir=Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("ArialDoc",str(font_dir/"arial.ttf")))
pdfmetrics.registerFont(TTFont("ArialDoc-Bold",str(font_dir/"arialbd.ttf")))
for source in SOURCES:
    print(build_docx(source))
    print(build_pdf(source))
