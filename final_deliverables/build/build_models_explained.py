"""'How our models work' (Study A) -> PDF + editable DOCX.

    python final_deliverables/build/build_models_explained.py
    -> final_deliverables/end_sem_slides/MODELS_EXPLAINED.pdf / .docx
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

OUT = HERE.parent / "end_sem_slides"
md_path = HERE / "models_explained.md"
title = "How Our Models Work - Study A"
convert(md_path, OUT / "MODELS_EXPLAINED.pdf", title)
with tempfile.TemporaryDirectory(dir=HERE) as td:
    h = Path(td) / "MODELS_EXPLAINED.html"
    h.write_text(md_to_html(md_path.read_text().replace("](figures/", f"]({HERE}/figures/"), title))
    subprocess.run(["soffice", "--headless", "--convert-to", "docx:MS Word 2007 XML", "--outdir", td, str(h)],
                   check=True, capture_output=True, timeout=600)
    shutil.copy(Path(td) / "MODELS_EXPLAINED.docx", OUT / "MODELS_EXPLAINED.docx")
print("wrote", OUT / "MODELS_EXPLAINED.pdf", "and .docx")
