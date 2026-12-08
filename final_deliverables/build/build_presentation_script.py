"""Presentation script (speaker notes) for end_sem_slides/sample_2 -> PDF + editable DOCX.

    python final_deliverables/build/endsem_sample2.py              # preview PDF (slide pictures come from it)
    python final_deliverables/build/build_presentation_script.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from md2pdf_final import convert  # noqa: E402
from build_study import md_to_html  # noqa: E402

OUT = HERE.parent / "end_sem_slides" / "sample_2"
SL = HERE / "script_slides"
SL.mkdir(exist_ok=True)
subprocess.run(["pdftoppm", "-r", "90", "-png", str(OUT / "sample_2_preview.pdf"), str(SL / "t")], check=True)
for f in SL.glob("t-*.png"):
    f.replace(SL / f"s{f.stem.split('-')[1]}.png")

md_path = HERE / "presentation_script.md"
title = "Presentation Script - End-Semester BTP Slides (sample_2)"
convert(md_path, OUT / "PRESENTATION_SCRIPT.pdf", title)

with tempfile.TemporaryDirectory(dir=HERE) as td:
    h = Path(td) / "PRESENTATION_SCRIPT.html"
    html = md_to_html(md_path.read_text().replace("](script_slides/", f"]({SL}/"), title)
    h.write_text(html)
    subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)],
                   check=True, capture_output=True, timeout=600)
    shutil.copy(Path(td) / "PRESENTATION_SCRIPT.docx", OUT / "PRESENTATION_SCRIPT.docx")
print("wrote", OUT / "PRESENTATION_SCRIPT.pdf", "and .docx")
