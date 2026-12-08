"""Markdown -> PDF converter (reportlab) for the final deliverables (copy of reports/md2pdf.py + TOC, title, callouts).

Supports: # / ## / ### / #### headings, paragraphs, **bold**, *italic*, `code`, bullet and numbered lists,
pipe tables, fenced code blocks, images ![caption](path) (path relative to the markdown file), '---' rules,
and a page break marker '<!-- pagebreak -->'. Unicode via DejaVu fonts.

    python reports/md2pdf.py input.md output.pdf "Title for the header"
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle, HRFlowable)

FD = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FD + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FD + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FD + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FD + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFont(TTFont("DVM", FD + "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

ss = getSampleStyleSheet()
INK = colors.HexColor("#191919")
ACC = colors.HexColor("#257de0")
S = {
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.4, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=17, leading=21, spaceBefore=10, spaceAfter=8, textColor=INK),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=13, leading=16, spaceBefore=10, spaceAfter=5, textColor=ACC),
    "h3": ParagraphStyle("h3", fontName="DV-B", fontSize=11, leading=14, spaceBefore=7, spaceAfter=3, textColor=INK),
    "h4": ParagraphStyle("h4", fontName="DV-B", fontSize=10, leading=13, spaceBefore=5, spaceAfter=2, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.4, leading=9.2, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="DV-B", fontSize=7.4, leading=9.2, textColor=INK),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=7.6, leading=9.6, backColor=colors.HexColor("#f4f4f4"),
                           borderPadding=4, spaceAfter=6),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.2, leading=10.5, textColor=colors.HexColor("#555555"), spaceAfter=8),
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=22, leading=27, spaceAfter=10, textColor=INK),
}


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r'<font name="DVM" size="8.4">\1</font>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<font color="#257de0">\1</font>', t)
    return t


def table(lines, width):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    rows = [r for i, r in enumerate(rows) if not (i == 1 and all(re.fullmatch(r":?-{2,}:?", c or "--") for c in r))]
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    # a header cell "‖" marks an empty spacer (gap) column: no borders, no background
    gap = {j for j in range(n) if rows[0][j] == "‖"}
    rows = [["" if j in gap else c for j, c in enumerate(r)] for r in rows]
    data = [[Paragraph(inline(c), S["cellh"] if i == 0 else S["cell"]) for c in r] for i, r in enumerate(rows)]
    # column weight: longest unbreakable token (numbers must not wrap) and a share of the longest cell
    tok = [max((len(w) for r in rows for w in r[j].replace("±", "± ").split()), default=1) for j in range(n)]
    lens = [max(len(r[j]) for r in rows) for j in range(n)]
    wts = [1.2 if j in gap else max(tok[j] + 1.5, 0.5 * min(lens[j], 48)) for j in range(n)]
    tot = sum(wts)
    cw = [width * w / tot for w in wts]
    t = Table(data, colWidths=cw, repeatRows=1)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for j in range(n):
        if j not in gap:
            st += [("GRID", (j, 0), (j, -1), 0.3, colors.HexColor("#cccccc")), ("BACKGROUND", (j, 0), (j, 0), colors.HexColor("#eaf2fc"))]
    t.setStyle(TableStyle(st))
    return t


def make_toc():
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc0", fontName="DV-B", fontSize=9.6, leading=13, leftIndent=0, firstLineIndent=0),
                       ParagraphStyle("toc1", fontName="DV", fontSize=8.6, leading=11, leftIndent=14, firstLineIndent=0)]
    return toc


def convert(md_path: Path, pdf_path: Path, header: str, author: str = ""):
    md_path, pdf_path = Path(md_path), Path(pdf_path)
    base = md_path.parent
    W = A4[0] - 3.6 * cm
    story = []
    lines = md_path.read_text().splitlines()
    i = 0
    para = []

    def flush():
        if para:
            story.append(Paragraph(inline(" ".join(para)), S["body"])); para.clear()

    while i < len(lines):
        l = lines[i]
        s = l.strip()
        if s.startswith("```"):
            flush(); j = i + 1; buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(lines[j]); j += 1
            story.append(Preformatted("\n".join(buf), S["code"])); i = j + 1; continue
        if s == "<!-- keep -->":  # start a new page only if less than ~11 cm is left
            flush(); story.append(CondPageBreak(11 * cm)); i += 1; continue
        if s == "<!-- pagebreak -->":
            flush(); story.append(PageBreak()); i += 1; continue
        if s == "<!-- toc -->":
            flush(); story.append(Paragraph("Contents", S["h1"])); story.append(make_toc()); i += 1; continue
        if s.startswith("<!-- title:"):
            flush(); story.append(Spacer(1, 3.5 * cm))
            story.append(Paragraph(inline(s[len("<!-- title:"):-3].strip()), S["title"])); i += 1; continue
        if s.startswith("> "):
            flush(); j = i; buf = []
            while j < len(lines) and lines[j].strip().startswith(">"):
                buf.append(lines[j].strip()[1:].strip()); j += 1
            # new paragraph at an empty '>' line or at a line starting with '**Why'
            groups = []
            for bl in buf:
                if not groups or not bl or bl.startswith("**Why"):
                    groups.append([])
                if bl:
                    groups[-1].append(bl)
            cell = [Paragraph(inline(" ".join(g)), S["body"]) for g in groups if g]
            story.append(Table([[cell]], colWidths=[A4[0] - 3.6 * cm],
                               style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef4fc")),
                                                 ("LINEBEFORE", (0, 0), (0, -1), 2.5, ACC),
                                                 ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                                                 ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)])))
            story.append(Spacer(1, 6)); i = j; continue
        if s.startswith("<!--"):
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            flush()
            lvl = len(m.group(1))
            story.append(Paragraph(inline(m.group(2)), S[f"h{lvl}"])); i += 1; continue
        if s == "---":
            flush(); story.append(HRFlowable(width="100%", color=colors.HexColor("#dddddd"), spaceBefore=4, spaceAfter=6)); i += 1; continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)
        if m:
            flush()
            p = (base / m.group(2)).resolve()
            if p.exists():
                from reportlab.lib.utils import ImageReader
                iw, ih = ImageReader(str(p)).getSize()
                w = min(W, iw * 0.5); h = ih * w / iw
                if h > 20 * cm:
                    h = 20 * cm; w = iw * h / ih
                story.append(KeepTogether([Image(str(p), width=w, height=h), Paragraph(inline(m.group(1)), S["cap"])]))
            else:
                story.append(Paragraph(f"[missing figure: {html.escape(m.group(2))}]", S["cap"]))
            i += 1; continue
        if s.startswith("|"):
            flush(); j = i; buf = []
            while j < len(lines) and lines[j].strip().startswith("|"):
                buf.append(lines[j]); j += 1
            story.append(table(buf, W)); story.append(Spacer(1, 6)); i = j; continue
        m = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", l)
        if m:
            flush(); j = i; items = []; numbered = m.group(2)[0].isdigit()
            while j < len(lines):
                mm = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", lines[j])
                if mm:
                    items.append([mm.group(3), len(mm.group(1))]); j += 1
                elif lines[j].startswith("  ") and lines[j].strip() and items:
                    items[-1][0] += " " + lines[j].strip(); j += 1
                else:
                    break
            lf = ListFlowable([ListItem(Paragraph(inline(t), S["body"]), leftIndent=12 + ind * 4) for t, ind in items],
                              bulletType="1" if numbered else "bullet", start=m.group(2)[:-1] if numbered else "•",
                              bulletFontName="DV", bulletFontSize=8, leftIndent=12)
            story.append(lf); i = j; continue
        if not s:
            flush(); i += 1; continue
        para.append(s); i += 1
    flush()

    def deco(c, d):
        c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.HexColor("#777777"))
        c.drawString(1.8 * cm, 1.1 * cm, header)
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {d.page}")
        c.restoreState()

    class Doc(SimpleDocTemplate):
        def afterFlowable(self, fl):
            if isinstance(fl, Paragraph) and fl.style.name in ("h2", "h3"):
                lvl = 0 if fl.style.name == "h2" else 1
                key = f"h{id(fl)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(fl.getPlainText(), key, level=lvl, closed=lvl > 0)
                self.notify("TOCEntry", (lvl, fl.getPlainText(), self.page, key))

    doc = Doc(str(pdf_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
              bottomMargin=1.8 * cm, title=header, author=author)
    doc.multiBuild(story, onFirstPage=deco, onLaterPages=deco)
    print("wrote", pdf_path)


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
