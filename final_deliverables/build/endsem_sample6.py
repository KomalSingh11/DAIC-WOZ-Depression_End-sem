"""Preview of the sample_6 slide: Future Work with the extended Study A list (Study B list unchanged). Slide 23 of 24.

    python final_deliverables/build/endsem_sample6.py -> end_sem_slides/sample_6/sample_6_preview.pdf + .png + .pptx, main.tex
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "endsem_sample2.py").read_text().splitlines(keepends=True)
start_charts = next(i for i, l in enumerate(src) if l.startswith("# ------") and "charts" in l)
start_helpers = next(i for i, l in enumerate(src) if l.startswith("# ------") and "preview helpers" in l)
start_slides = next(i for i, l in enumerate(src) if l.startswith("# ------") and l.rstrip().endswith("slides"))
code = "".join(src[:start_charts]) + "".join(src[start_helpers:start_slides])
code = code.replace('"end_sem_slides" / "sample_2"', '"end_sem_slides" / "sample_6"').replace("sample_2_preview.pdf", "sample_6_preview.pdf")
code = code.replace("N_TOTAL = 18", "N_TOTAL = 24").replace("__file__", repr(str(HERE / "endsem_sample2.py")))
ns = {}
exec(compile(code, "endsem_sample2_helpers", "exec"), ns)
globals().update({k: v for k, v in ns.items() if not k.startswith("__")})
OUT = HERE.parent / "end_sem_slides" / "sample_6"
fig = OUT / "figures"
if fig.exists() and not any(fig.iterdir()):
    fig.rmdir()
for old in OUT.glob("slide-*.png"):
    old.unlink()

A = ['One pooled sample per person (no speaker shortcut)',
     'Cross-validation over all 189 speakers',
     'Test on the larger E-DAIC dataset',
     "Run Study B's best model on sine-wave speech (link to Study B)"]
B = ["Fine-tune XLS-R / WavLM instead of frozen features",
     "Combine speech with the transcript text",
     "Learn speaker-invariant features (Ravi et al.)",
     "Test on DAIC-WOZ and with more speakers"]

t = page("Future Work", n=23) + 26
wa, wb = TW * 0.53, TW * 0.43
xa, xb = M, M + TW - wb
block(xa, t, wa, "Study A", "<br/>" * 8)
bullets(A, xa + 8, t + 21, wa - 14, 7.6, 4)
block(xb, t, wb, "Study B", "<br/>" * 9)
bullets(B, xb + 8, t + 21, wb - 14, 7.6, 4)
c.showPage(); c.save()

subprocess.run(["pdftoppm", "-r", "120", "-png", str(OUT / "sample_6_preview.pdf"), str(OUT / "slide")], check=True)
from pptx import Presentation
from pptx.util import Emu
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)
for png in sorted(OUT.glob("slide-*.png")):
    prs.slides.add_slide(prs.slide_layouts[6]).shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
prs.save(OUT / "sample_6_preview.pptx")
s2 = (HERE.parent / "end_sem_slides" / "sample_2" / "main.tex").read_text()
(OUT / "main.tex").write_text(s2[:s2.index("\\begin{document}")] + "\\begin{document}\n\n"
                              + (OUT / "future_work_slide.tex").read_text() + "\n\\end{document}\n")
print("wrote", OUT / "sample_6_preview.pdf")
