"""Build the project study document: study/study_document.md -> PROJECT_STUDY_DOCUMENT.pdf and .docx.

PDF via md2pdf_final (reportlab). DOCX via a small Markdown -> HTML conversion (images embedded as data URIs) and
LibreOffice (`soffice --headless --convert-to docx`).

    python final_deliverables/build/build_study.py [--project /home/lokesh/DAIC-WOZ-Depression]
"""
from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_report import expand  # noqa: E402
from md2pdf_final import convert  # noqa: E402


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    return t


def md_to_html(md: str, title: str) -> str:
    out, lines, i, para = [], md.splitlines(), 0, []

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>"); para.clear()

    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("```"):
            flush(); j = i + 1; buf = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                buf.append(html.escape(lines[j])); j += 1
            out.append("<pre style='font-family:Consolas,monospace;font-size:8.5pt;background:#f4f4f4'>" + "\n".join(buf) + "</pre>")
            i = j + 1; continue
        if s.startswith("<!-- title:"):
            flush(); out.append(f"<h1 style='font-size:22pt'>{inline(s[len('<!-- title:'):-3].strip())}</h1>"); i += 1; continue
        if s == "<!-- pagebreak -->":
            flush(); out.append("<p style='page-break-before:always'></p>"); i += 1; continue
        if s.startswith("<!--"):
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            flush(); lv = len(m.group(1)); out.append(f"<h{lv}>{inline(m.group(2))}</h{lv}>"); i += 1; continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", s)
        if m:
            flush(); p = Path(m.group(2))
            b64 = base64.b64encode(p.read_bytes()).decode()
            out.append(f"<p><img src='data:image/png;base64,{b64}' width='620'/></p><p><i>{inline(m.group(1))}</i></p>")
            i += 1; continue
        if s.startswith("> "):
            flush(); buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip()); i += 1
            out.append(f"<p style='background:#eef4fc;border-left:3px solid #257de0;padding:6px'>{inline(' '.join(buf))}</p>")
            continue
        if s.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            rows = [r for k, r in enumerate(rows) if not (k == 1 and all(re.fullmatch(r":?-{2,}:?", c or "--") for c in r))]
            gap = {j for j, c in enumerate(rows[0]) if c == "‖"}   # spacer (gap) column: no borders
            n = max(len(r) for r in rows)
            rows = [r + [""] * (n - len(r)) for r in rows]
            # explicit column widths (same rule as the PDF converter): numbers must not wrap
            plain = lambda c: re.sub(r"[*`]", "", c)
            tok = [max((len(w) for r in rows for w in plain(r[j]).split()), default=1) for j in range(n)]
            lens = [max(len(plain(r[j])) for r in rows) for j in range(n)]
            wts = [1.2 if j in gap else max(tok[j] + 1.5, 0.5 * min(lens[j], 48)) for j in range(n)]
            pct = [max(1, round(100 * w / sum(wts))) for w in wts]
            t = ["<table width='100%' cellspacing='0' cellpadding='2' style='border-collapse:collapse;font-size:8pt;width:100%'>"]
            t.append("<colgroup>" + "".join(f"<col width='{p}%'>" for p in pct) + "</colgroup>")
            for k, r in enumerate(rows):
                tag = "th" if k == 0 else "td"
                cells = []
                for j, c in enumerate(r):
                    wd = f" width='{pct[j]}%'" if k == 0 else ""
                    if j in gap:
                        cells.append(f"<{tag}{wd} style='border:none'>&nbsp;</{tag}>")
                    else:
                        bg = "background:#eaf2fc;" if k == 0 else ""
                        cells.append(f"<{tag}{wd} style='{bg}border:1px solid #999999;padding:1px 3px'><p style='margin:0'>{inline(c)}</p></{tag}>")
                t.append("<tr>" + "".join(cells) + "</tr>")
            out.append("".join(t) + "</table>"); continue
        m = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", lines[i])
        if m:
            flush(); numbered = m.group(2)[0].isdigit(); items = []
            while i < len(lines):
                mm = re.match(r"^(\s*)([*-]|\d+\.)\s+(.*)", lines[i])
                if mm:
                    items.append(mm.group(3)); i += 1
                elif lines[i].startswith("  ") and lines[i].strip() and items:
                    items[-1] += " " + lines[i].strip(); i += 1
                else:
                    break
            tg = "ol" if numbered else "ul"
            start = f" start='{m.group(2)[:-1]}'" if numbered else ""
            out.append(f"<{tg}{start}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tg}>"); continue
        if not s:
            flush(); i += 1; continue
        para.append(s); i += 1
    flush()
    return ("<!doctype html><html><head><meta charset='utf-8'><title>" + html.escape(title) + "</title>"
            "<style>body{font-family:Calibri,'DejaVu Sans',sans-serif;font-size:10.5pt} h2{color:#257de0} td,th{padding:1px 3px;line-height:1.0} td p,th p{margin:0}</style></head><body>"
            + "\n".join(out) + "</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/home/lokesh/DAIC-WOZ-Depression")
    a = ap.parse_args()
    root = Path(a.project)
    md = expand((HERE / "study" / "study_document.md").read_text(), root)
    missing = [p for p in re.findall(r"\]\(([^)]+\.png)\)", md) if not Path(p).exists()]
    if missing:
        sys.exit(f"missing figures: {missing}")
    title = "Project study document — privacy-aware speech-based depression detection on DAIC-WOZ"
    out_md = HERE / "PROJECT_STUDY_DOCUMENT.md"
    out_md.write_text(md)
    convert(out_md, HERE.parent / "PROJECT_STUDY_DOCUMENT.pdf", title)
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        h = Path(td) / "PROJECT_STUDY_DOCUMENT.html"
        h.write_text(md_to_html(md, title))
        subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)],
                       check=True, capture_output=True, timeout=600)
        shutil.copy(Path(td) / "PROJECT_STUDY_DOCUMENT.docx", HERE.parent / "PROJECT_STUDY_DOCUMENT.docx")
    print("wrote", HERE.parent / "PROJECT_STUDY_DOCUMENT.docx")


if __name__ == "__main__":
    main()
