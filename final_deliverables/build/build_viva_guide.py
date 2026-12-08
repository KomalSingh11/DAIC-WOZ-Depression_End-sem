"""Viva study guide for Study A (end-sem slides, sample_2) -> PDF + editable DOCX.

Lines of the form  $$ <latex math> $$  in viva_guide.md are typeset with matplotlib mathtext (Computer Modern)
and embedded as images, so the formulas look the same in the PDF and in Word.

    python final_deliverables/build/build_presentation_script.py   # makes script_slides/sNN.png
    python final_deliverables/build/build_viva_guide.py
"""
import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import mathtext, rcParams  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from md2pdf_final import convert  # noqa: E402
from build_study import md_to_html  # noqa: E402

rcParams["mathtext.fontset"] = "cm"
OUT = HERE.parent / "end_sem_slides" / "sample_2"
FORM = HERE / "formulas"
FORM.mkdir(exist_ok=True)


def render_formulas(md: str) -> str:
    out, bad = [], []
    for line in md.splitlines():
        m = re.fullmatch(r"\s*\$\$(.+)\$\$\s*", line)
        if not m:
            out.append(line); continue
        tex = m.group(1).strip()
        png = FORM / (hashlib.md5(tex.encode()).hexdigest()[:12] + ".png")
        try:
            mathtext.math_to_image(f"${tex}$", str(png), prop=FontProperties(size=11), dpi=170)
            out.append(f"![]({png})")
        except Exception as e:  # report every formula that mathtext cannot typeset
            bad.append((tex, str(e).splitlines()[0]))
            out.append(f"`{tex}`")
    for tex, err in bad:
        print("FORMULA FAILED:", tex, "->", err)
    print(f"{sum(1 for l in out if l.startswith('![](' + str(FORM)))} formulas typeset, {len(bad)} failed")
    return "\n".join(out)


md = render_formulas((HERE / "viva_guide.md").read_text())
rendered = HERE / "viva_guide_rendered.md"
rendered.write_text(md)
title = "Viva Study Guide - Study A (End-Semester BTP)"
convert(rendered, OUT / "VIVA_STUDY_GUIDE.pdf", title)

with tempfile.TemporaryDirectory(dir=HERE) as td:
    h = Path(td) / "VIVA_STUDY_GUIDE.html"
    md_abs = md.replace("](script_slides/", f"]({HERE}/script_slides/").replace("](figures/", f"]({HERE}/figures/")
    h.write_text(md_to_html(md_abs, title))
    subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)],
                   check=True, capture_output=True, timeout=600)
    shutil.copy(Path(td) / "VIVA_STUDY_GUIDE.docx", OUT / "VIVA_STUDY_GUIDE.docx")
print("wrote", OUT / "VIVA_STUDY_GUIDE.pdf", "and .docx")
