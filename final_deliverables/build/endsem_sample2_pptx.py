"""PowerPoint version of the sample_2 preview: one full-slide image per page (16:9).

    python final_deliverables/build/endsem_sample2.py         # preview PDF first
    python final_deliverables/build/endsem_sample2_pptx.py    # -> end_sem_slides/sample_2/sample_2_preview.pptx
"""
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu

OUT = Path(__file__).resolve().parent.parent / "end_sem_slides" / "sample_2"
prs = Presentation()
prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 13.333 x 7.5 in (16:9)
with tempfile.TemporaryDirectory() as td:
    subprocess.run(["pdftoppm", "-r", "220", "-png", str(OUT / "sample_2_preview.pdf"), f"{td}/p"], check=True)
    for png in sorted(Path(td).glob("p-*.png")):
        s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        s.shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "sample_2_preview.pptx")
print("wrote", OUT / "sample_2_preview.pptx", len(prs.slides), "slides")
