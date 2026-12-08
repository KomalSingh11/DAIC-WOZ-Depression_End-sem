"""Preview of the sample_7 slide: slide 14 'Differences from the Paper and Why (Study A)' without the last row.

    python final_deliverables/build/endsem_sample7.py -> end_sem_slides/sample_7/sample_7_preview.pdf + .png + .pptx, main.tex
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_7"').replace("sample_2_preview.pdf", "sample_7_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 24").replace("__file__", repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_7"
fig = OUT / "figures"
if fig.exists() and not any(fig.iterdir()):
    fig.rmdir()
for old in OUT.glob("slide-*.png"):
    old.unlink()

t = page("Differences from the Paper and Why (Study A)", n=14)
rows = [["Difference", "Why"], ["Speaker encoder", "authors' GE2E model is not public &#8594; used Resemblyzer"],
        ["Training settings", "optimiser, learning rate, epochs and model choice not reported"],
        ["Segment count", "cutting rule not described: 13 364 vs 13 386"], ["Depression results", "our models learn the speakers, not depression"],
        ["F1(D) only in paper", "can be high for a useless model &#8594; we added UAR"]]
cw = [3.6 * 28.35, 9.2 * 28.35]
table(rows, cw, (W - sum(cw)) / 2, 82, size=8.4)   # vertically centred like Beamer
c.showPage(); c.save()

subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "sample_7_preview.pdf"), str(OUT / "slide")], check=True)
from pptx import Presentation
from pptx.util import Emu
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
for png in sorted(OUT.glob("slide-*.png")):
    prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "sample_7_preview.pptx")
s2 = (HERE.parent / "end_sem_slides" / "sample_2" / "main.tex").read_text()
(OUT / "main.tex").write_text(s2[:s2.index("\\begin{document}")] + "\\begin{document}\n\n"
                              + (OUT / "differences_slide.tex").read_text() + "\n\\end{document}\n")
print("wrote", OUT / "sample_7_preview.pdf")
